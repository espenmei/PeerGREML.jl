# Progress output for long fits. Every line is timestamped and flushed, so a cluster log
# shows what a run is doing even when a single CG solve takes minutes. The `report_*`
# functions take the output stream, or `nothing` when the solver is not verbose.

timestamp() = Libc.strftime("%Y-%m-%d %H:%M:%S", time())

function progress(io::IO, message::AbstractString)
    println(io, "[", timestamp(), "] ", message)
    flush(io)
    return nothing
end

function format_duration(seconds)
    seconds < 60 && return @sprintf("%.1fs", seconds)
    total = round(Int, seconds)
    hours, rest = divrem(total, 3600)
    minutes, secs = divrem(rest, 60)
    return hours > 0 ? @sprintf("%dh %02dm %02ds", hours, minutes, secs) :
                       @sprintf("%dm %02ds", minutes, secs)
end

sci(x) = @sprintf("%.2e", x)
format_bytes(bytes) = @sprintf("%.2f GB", bytes / 1024^3)

"""Prints the start, periodic progress and outcome of every batched CG solve."""
function cg_reporter(io::IO, prefix, solver)
    reltol, maxiter = solver.cg_reltol, solver.cg_maxiter
    return function (event)
        head = "$prefix, $(event.label)"
        if event.stage === :start
            progress(io, "$head: $(event.columns) right-hand sides started" *
                         (event.warm_start ? " from previous solutions" : ""))
        elseif event.stage === :progress
            progress(io, "$head: CG iteration $(event.iterations)/$maxiter, $(event.active) of " *
                         "$(event.columns) still running, max recursive residual $(sci(event.residual)), " *
                         "$(format_duration(event.elapsed))")
        else
            outcome = event.converged ? "converged" :
                      "NOT CONVERGED ($(event.active) of $(event.columns) above target)"
            progress(io, "$head: $outcome after $(event.min_iterations)-$(event.iterations) CG " *
                         "iterations, max true residual $(sci(event.residual)) (target $(sci(reltol))), " *
                         "$(format_duration(event.elapsed))")
        end
    end
end
cg_reporter(::Nothing, prefix, solver) = nothing

"""Counts CG work and forwards each solve to the caller's `on_solve`."""
mutable struct SolveStats
    solves::Int
    iterations::Int
    max_iterations::Int
    max_residual::Float64
end

SolveStats() = SolveStats(0, 0, 0, 0.0)
cg_diagnostics(s::SolveStats) = (; s.solves, s.iterations, s.max_iterations, s.max_residual)

function reset!(stats::SolveStats)
    stats.solves, stats.iterations, stats.max_iterations, stats.max_residual = 0, 0, 0, 0.0
    return stats
end

function add!(total::SolveStats, stats::SolveStats)
    total.solves += stats.solves
    total.iterations += stats.iterations
    total.max_iterations = max(total.max_iterations, stats.max_iterations)
    total.max_residual = max(total.max_residual, stats.max_residual)
    return total
end

function counting(stats::SolveStats, on_solve)
    return function (iterations, residual)
        stats.solves += 1
        stats.iterations += iterations
        stats.max_iterations = max(stats.max_iterations, iterations)
        stats.max_residual = max(stats.max_residual, residual)
        isnothing(on_solve) || on_solve(iterations, residual)
    end
end

cg_summary(stats::SolveStats) =
    "$(stats.solves) CG solves, $(stats.iterations) CG iterations " *
    "(mean $(stats.solves > 0 ? round(Int, stats.iterations / stats.solves) : 0) per solve), " *
    "max true residual $(sci(stats.max_residual))"

function print_model(io, model::GREMLModel)
    n, p = size(model.phenotypes.X)
    absorbed = model.phenotypes.absorbed
    progress(io, "  data: n=$n observations, $p fixed-effect columns, " *
                 (isnothing(absorbed) ? "" : "absorbed fixed effects ($(describe(absorbed))), ") *
                 "$(length(model.parameters)) " *
                 "covariance parameters; Julia threads=$(Threads.nthreads()), " *
                 "BLAS threads=$(BLAS.get_num_threads())")
    for (i, b) in enumerate(model.blocks)
        progress(io, "  block $i: effects=$(join(b.effects, ", ")); kernel $(describe(b.kernel)); " *
                     "incidences " * join(describe.(b.incidences), ", "))
    end
    if BLAS.get_num_threads() < Threads.nthreads() && any(b -> multiplies_with_blas(b.kernel), model.blocks)
        progress(io, "  NOTE: BLAS has fewer threads than Julia. Dense kernel products use only the " *
                     "BLAS threads, and packed kernels do not switch to BLAS for wide batches. " *
                     "Call BLAS.set_num_threads(Threads.nthreads()) before fitting")
    end
end

"""Correlations `σ_rs / sqrt(σ_rr σ_ss)` for blocks with several effects."""
function effect_correlations(model::GREMLModel, theta)
    out = Pair{String, Float64}[]
    foreach_block(model.blocks) do b, offset
        for (r, s) in b.pairs
            r == s && continue
            σ = theta[offset + b.index[r, s]]
            scale = sqrt(theta[offset + b.index[r, r]] * theta[offset + b.index[s, s]])
            push!(out, "$(b.effects[r])-$(b.effects[s])" => σ / scale)
        end
    end
    return out
end

"""Table of estimates, with optional score and change columns."""
function print_parameters(io, model, theta; score=nothing, change=nothing)
    names = parameter_names(model)
    width = max(maximum(length, names), 9)
    header = "  " * rpad("parameter", width) * "  " * lpad("estimate", 13)
    isnothing(score) || (header *= lpad("score", 12))
    isnothing(change) || (header *= lpad("next change", 13))
    progress(io, header)
    for (j, name) in enumerate(names)
        line = "  " * rpad(name, width) * "  " * @sprintf("%13.6g", theta[j])
        isnothing(score) || (line *= @sprintf("%12.3e", score[j]))
        isnothing(change) || (line *= @sprintf("%+13.3e", change[j]))
        progress(io, line)
    end
    for (name, value) in effect_correlations(model, theta)
        progress(io, "  " * rpad("correlation $name", width) * "  " * @sprintf("%13.6g", value))
    end
end

function print_beta(io, beta)
    isempty(beta) && return nothing
    shown = beta[1:min(end, 10)]
    progress(io, "  beta = " * join((@sprintf("%.6g", b) for b in shown), ", ") *
                 (length(beta) > 10 ? ", ... ($(length(beta)) in total)" : ""))
end

report_start(::Nothing, model, solver, theta, probes) = nothing
function report_start(io::IO, model, solver, theta, probes)
    p, q = size(model.phenotypes.X, 2), length(theta)
    trace = solver.trace === :stochastic ? "stochastic ($probes probes, seed $(solver.seed))" : "exact"
    progress(io, "AI-REML started: maxiter=$(solver.maxiter), tol=$(sci(solver.tol)), trace $trace, " *
                 "step $(solver.step)$(solver.adaptive_step ? " (adaptive)" : ""), " *
                 "CG reltol=$(sci(solver.cg_reltol)), CG maxiter=$(solver.cg_maxiter), " *
                 "CG warm start=$(solver.cg_warm_start)")
    print_model(io, model)
    progress(io, "  $(p + probes + q) CG solves per iteration in 2 batches: " *
                 "y with $probes probes" * (p > 0 ? " and the $p columns of X" : "") *
                 ", then $(q - 1) AI columns (the last is derived from them)")
    progress(io, "  starting values:")
    print_parameters(io, model, theta)
end

report_iteration(::Nothing, model, solver, theta, score, update, step, stats, seconds, total_seconds) = nothing
function report_iteration(io::IO, model, solver, theta, score, update, step, stats, seconds, total_seconds)
    progress(io, "AI-REML iteration $(length(model.history))/$(solver.maxiter) finished in " *
                 "$(format_duration(seconds)) (total $(format_duration(total_seconds))): " *
                 "$(cg_summary(stats)); peak memory $(format_bytes(Sys.maxrss()))")
    print_parameters(io, model, theta; score, change=update.converged ? nothing : update.theta .- theta)
    names = parameter_names(model)
    notes = ["$(names[i]) step capped $(up ? "up" : "down")" for (i, up) in zip(update.capped, update.capped_up)]
    append!(notes, "$(names[i]) settled at zero" for i in update.settled)
    update.halvings > 0 &&
        push!(notes, "step halved $(update.halvings) time(s) to limit variance changes")
    progress(io, "  convergence criterion $(sci(update.criterion)) (tol $(sci(solver.tol))); " *
                 "step length $(@sprintf("%.3g", step)); AI step $(sci(update.se_progress)) SE" *
                 (isempty(notes) ? "" : "; " * join(notes, "; ")))
end

report_finish(::Nothing, model, total) = nothing
function report_finish(io::IO, model, total)
    duration, work = format_duration(model.elapsed), cg_summary(total)
    if model.status === :converged
        progress(io, "AI-REML converged after $(length(model.history)) iterations in $duration: $work")
    else
        progress(io, "AI-REML stopped at the iteration limit ($(model.solver.maxiter)) WITHOUT " *
                     "converging after $duration: $work")
    end
    print_parameters(io, model, model.parameters)
    print_beta(io, model.beta)
end

report_failure(::Nothing, err, seconds) = nothing
report_failure(io::IO, err, seconds) =
    progress(io, "AI-REML FAILED after $(format_duration(seconds)): " * sprint(showerror, err))
