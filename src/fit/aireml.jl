const MAX_VARIANCE_RATIO = 5.0
const MAX_LOG_STEP = log(MAX_VARIANCE_RATIO) / 2

"""
Next step length from the progress of the undamped AI step measured in standard errors
(as in PeerIGE.jl): grow by 1.5 (up to 1) when it fell by at least 10%, halve when it
rose by more than 10%. Adapts from the attempted step, not one reduced by caps.
"""
function adapt_step(step, progress, previous)
    isfinite(previous) || return step
    progress < 0.9 * previous && return min(1.0, 1.5 * step)
    progress > 1.1 * previous && return max(1e-3, 0.5 * step)
    return step
end

function initial_parameters(model::GREMLModel, start)
    start === :initial && return start_parameters(model)
    start === :current && return copy(model.parameters)
    start isa Symbol &&
        throw(ArgumentError("start must be :initial, :current or a parameter vector, got :$start"))
    return Float64[start...]
end

"""
Whether every natural variance changes by at most `MAX_VARIANCE_RATIO`. A variance held
at its cap changes by that factor exactly, but `exp(φ ± MAX_LOG_STEP)^2 / exp(φ)^2` is
a few units of rounding above or below it; the slack keeps rounding from deciding
whether such a step is halved.
"""
function variance_ratios_ok(proposal, theta, log_diagonal)
    limit = MAX_VARIANCE_RATIO * (1 + 1e-10)
    return all(i -> 1 / limit <= proposal[i] / theta[i] <= limit, log_diagonal)
end

"""
Parameters that have settled on the boundary at zero: a variance below `limit` whose
score is negative, with the covariances of its effect. The likelihood still rises
towards a zero variance, which the log-Cholesky factor approaches by at most a factor of
`MAX_VARIANCE_RATIO` per iteration without ever reaching it, so their relative changes
never become small. A positive score means the variance is to grow again; it is then
not settled.
"""
function settled_at_zero(model::GREMLModel, theta, score, limit)
    settled = falses(length(theta))
    foreach_block(model.blocks) do b, offset
        # Variances precede covariances, so those of a pair are decided before it.
        for (j, (r, s)) in enumerate(b.pairs)
            settled[offset + j] = r == s ? theta[offset + j] < limit && score[offset + j] < 0 :
                settled[offset + b.index[r, r]] || settled[offset + b.index[s, s]]
        end
    end
    return settled
end

"""
    ai_update(model, phi, theta, score, ai, step, tol)

One AI-REML update from the score and average information at the natural parameters
`theta` (working parameters `phi`). It needs no CG solves:

1. The AI step `θ + step * AI⁻¹ score` is mapped to the nearest feasible working
   parameters (exactly the target when it is positive definite and within the caps).
2. The convergence criterion is the largest proposed change in the natural parameters
   per unit step, relative to each parameter's scale, floored at 1e-8 times the total
   variance so that it is scale invariant. A variance held at its upward cap is being
   kept from leaving a boundary; its true change is hidden from the criterion, so the
   fit does not converge while one is. A variance that has settled at zero is left out
   of the criterion, with the covariances of its effect: it is below
   `min(tol, BOUNDARY_TOLERANCE)` times the largest variance (so `near_boundary`
   reports it) and its score is negative. Without this a fit on the boundary would run
   until the variance is some 1e-8 of the total, a factor of 5 per iteration.
3. Off-diagonal Cholesky entries have no cap of their own, so unless converged the move
   is halved until every natural variance changes by at most a factor of 5.

Returns `converged`, `criterion`, the next `phi` and `theta`, the `capped` parameter
indices with their directions `capped_up`, the `settled` parameter indices, the number
of `halvings`, and `se_progress`, the largest undamped AI step in standard errors.
"""
function ai_update(model::GREMLModel, phi, theta, score, ai, step, tol)
    factor = cholesky(Symmetric(ai); check=false)
    issuccess(factor) || error("average-information matrix is not positive definite at " *
        "$theta; the variance components may not be identifiable with this design " *
        "(e.g. social and group effects without relatedness within groups)")
    log_diagonal = variance_indices(model)
    natural = factor \ score
    se_progress = maximum(abs.(natural) ./ sqrt.(diag(inv(factor))))
    next_phi = similar(phi)
    held = projected_step!(next_phi, model, phi, theta .+ step .* natural, ai, log_diagonal)
    move = next_phi .- phi
    proposal = natural_parameters!(similar(theta), model, next_phi)
    floor = 1e-8 * sum(i -> theta[i], log_diagonal)
    scales = criterion_scales!(similar(theta), model, theta)
    largest = maximum(i -> theta[i], log_diagonal)
    at_zero = settled_at_zero(model, theta, score, min(tol, BOUNDARY_TOLERANCE) * largest)
    changes = abs.(proposal .- theta) ./ (step .* max.(scales, floor))
    criterion = maximum(changes[.!at_zero])  # the largest variance is never settled
    capped, settled = findall(held), findall(at_zero)
    capped_up = [move[i] > 0 for i in capped]
    converged = criterion < tol && !any(i -> held[i] && move[i] > 0, log_diagonal)
    halvings = 0
    while !converged && !variance_ratios_ok(proposal, theta, log_diagonal)
        all(isfinite, proposal) && halvings < 60 ||
            error("AI-REML could not find a finite update with bounded variance changes")
        move .*= 0.5
        halvings += 1
        natural_parameters!(proposal, model, phi .+ move)
    end
    return (; converged, criterion, phi=phi .+ move, theta=proposal, capped, capped_up, settled,
            halvings, se_progress)
end

"""Store the fit at the last evaluated point, where score, information and beta belong."""
function finish!(model::GREMLModel, status, theta, score, ai, total, started, io)
    ws = model.workspace
    copyto!(model.parameters, theta)
    copyto!(model.score, score)
    copyto!(model.information, ai)
    # The score is minus half the trace estimate, plus exact terms. Unit-vector probes
    # give the trace exactly, whatever their spread.
    model.score_covariance .= model.solver.trace === :exact ? 0.0 : ws.trace_covariance ./ 4
    copyto!(model.beta, ws.beta)
    copyto!(model.beta_covariance, ws.beta_covariance)
    model.status = status
    model.elapsed = time() - started
    model.cg_total = cg_diagnostics(total)
    report_finish(io, model, total)
    status === :converged || @warn "AI-REML did not converge" maxiter=model.solver.maxiter theta
    return model
end

"""
    fit!(model, solver=AIREMLSolver(); start=:initial, on_solve=nothing,
         on_iteration=nothing, io=stdout)

Fit in place and return `model`. `start` is `:initial` (block defaults), `:current`
(previous estimates) or a parameter vector. `on_solve(iterations, residual)` is called
after each CG solve and `on_iteration(record)` after each AI iteration. Verbose output
goes to `io`.

The fit ends at the last point where the score and average information were evaluated,
with status `:converged` or `:iteration_limit`; the estimates, fixed effects, score,
information and fixed-effect covariance of the model all refer to that point. If an
error interrupts the fit, the status is `:failed` and the previous estimates remain.
"""
function fit!(model::GREMLModel, solver::AIREMLSolver=AIREMLSolver();
              start=:initial, on_solve=nothing, on_iteration=nothing, io::IO=stdout)
    validate(solver)
    phenotypes, ws = model.phenotypes, model.workspace
    phi = cholesky_parameters(model, initial_parameters(model, start))
    theta = natural_parameters!(similar(phi), model, phi)
    solves = ProbeSolves(phenotypes, solver)
    sink = solver.verbose ? io : nothing
    stats, total = SolveStats(), SolveStats()
    step, previous_progress = solver.step, Inf
    started = time()
    report_start(sink, model, solver, theta, nprobes(solves))
    empty!(model.history)
    empty!(model.diagnostics)
    model.solver = solver
    model.status = :failed
    model.loglikelihood = nothing
    try
        for iteration in 1:solver.maxiter
            iteration_started = time()
            reset!(stats)
            cg = (; reltol=solver.cg_reltol, maxiter=solver.cg_maxiter, on_solve=counting(stats, on_solve),
                  on_cg=cg_reporter(sink, "AI-REML iteration $iteration", solver))
            result = score_ai!(ws, phenotypes, theta, solves; warm_start=solver.cg_warm_start, cg...)
            add!(total, stats)
            score, ai = copy(result.score), Matrix(result.ai)
            update = ai_update(model, phi, theta, score, ai, step, solver.tol)
            push!(model.history, (; iteration, parameters=copy(theta), score, criterion=update.criterion))
            isnothing(on_iteration) || on_iteration(model.history[end])
            push!(model.diagnostics,
                  (; iteration, elapsed=time() - started, beta=copy(ws.beta), cg=cg_diagnostics(stats),
                   step, update.halvings, update.capped,
                   next_parameters=copy(update.converged ? theta : update.theta), information=ai))
            report_iteration(sink, model, solver, theta, score, update, step, stats,
                             time() - iteration_started, time() - started)
            if update.converged || iteration == solver.maxiter
                status = update.converged ? :converged : :iteration_limit
                return finish!(model, status, theta, score, ai, total, started, sink)
            end
            phi, theta = update.phi, update.theta
            if solver.adaptive_step
                step = adapt_step(step, update.se_progress, previous_progress)
                previous_progress = update.se_progress
            end
        end
    catch err
        report_failure(sink, err, time() - started)
        rethrow()
    end
end
