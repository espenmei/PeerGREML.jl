# Compact, REPL-friendly display for the user-facing types. Each reuses the `describe`
# methods where they exist, so one-line summaries stay consistent with the progress
# output and saved results. Without these, showing a model, kernel or GRM at the REPL
# dumps genotype operators, relationship matrices and scratch buffers.

# Kernels and incidences already have one-line `describe` methods; route `show` to them
# (covers user-defined subtypes too, via the abstract-type fallbacks).
Base.show(io::IO, K::Kernel) = print(io, describe(K))
Base.show(io::IO, Z::Incidence) = print(io, describe(Z))

# Growable scratch embedded in every workspace: never dump its matrix.
Base.show(io::IO, s::Scratch{T}) where {T} =
    print(io, "Scratch{$T}($(size(s.data, 1))×$(size(s.data, 2)) capacity)")

function Base.show(io::IO, grm::GRM)
    print(io, "GRM($(size(grm.G, 1))×$(size(grm.G, 2)) $(eltype(grm.G)))")
end

function Base.show(io::IO, ::MIME"text/plain", grm::GRM)
    println(io, "GRM: $(size(grm.G, 1)) individuals, $(eltype(grm.G)) storage")
    for key in sort!(collect(keys(grm.metadata)))
        println(io, "  $key: $(grm.metadata[key])")
    end
    print(io, "  ids: ", preview_strings(grm.ids))
end

"""Show the first few of many strings, with a total count, for compact display."""
function preview_strings(ids; limit=4)
    isempty(ids) && return "(none)"
    shown = join(view(ids, 1:min(limit, length(ids))), ", ")
    return length(ids) > limit ? "$shown, … ($(length(ids)) total)" : shown
end

function Base.show(io::IO, ph::Phenotypes)
    n, p = size(ph.X)
    print(io, "Phenotypes($n obs, $p fixed)")
end

function Base.show(io::IO, ::MIME"text/plain", ph::Phenotypes)
    n, p = size(ph.X)
    print(io, "Phenotypes: $n observations, $p fixed-effect column(s)")
    isnothing(ph.absorbed) || print(io, "; absorbed design ($(describe(ph.absorbed)))")
end

function Base.show(io::IO, b::VarianceBlock)
    print(io, "VarianceBlock(", join(b.effects, ", "), ")")
end

function Base.show(io::IO, ::MIME"text/plain", b::VarianceBlock)
    println(io, "VarianceBlock: effects ", join(b.effects, ", "), " ($(nparams(b)) parameter(s))")
    println(io, "  kernel: ", describe(b.kernel))
    print(io, "  incidences: ", join(describe.(b.incidences), ", "))
end

function Base.show(io::IO, ::MIME"text/plain", s::AIREMLSolver)
    trace = s.trace === :stochastic ? "stochastic ($(s.nprobes) probes, seed $(s.seed))" : "exact"
    println(io, "AIREMLSolver:")
    println(io, "  trace: $trace")
    println(io, "  maxiter=$(s.maxiter), tol=$(s.tol), step=$(s.step)$(s.adaptive_step ? " (adaptive)" : "")")
    print(io, "  CG: reltol=$(s.cg_reltol), maxiter=$(s.cg_maxiter), warm_start=$(s.cg_warm_start); ",
          "verbose=$(s.verbose)")
end

function Base.show(io::IO, model::GREMLModel)
    print(io, "GREMLModel($(length(model.blocks)) blocks, status=$(model.status))")
end

function Base.show(io::IO, ::MIME"text/plain", model::GREMLModel)
    n, p = size(model.phenotypes.X)
    println(io, "GREMLModel (status=$(model.status))")
    print(io, "  data: $n observations, $p fixed-effect column(s)")
    absorbed = model.phenotypes.absorbed
    isnothing(absorbed) || print(io, ", absorbed design ($(describe(absorbed)))")
    println(io, "; $(length(model.parameters)) covariance parameters")
    for (i, b) in enumerate(model.blocks)
        println(io, "  block $i: ", join(b.effects, ", "), " — kernel ", describe(b.kernel),
                "; incidences ", join(describe.(b.incidences), ", "))
    end
    if model.status in (:converged, :iteration_limit)
        println(io, "  parameters at the last evaluation:")
        show_parameter_table(io, parameter_names(model), model.parameters)
        isnothing(model.loglikelihood) ||
            println(io, "  ", describe_loglikelihood(model.loglikelihood))
        status_hint = model.status === :converged ? "snapshot(model) to save for inference" :
                      "did NOT converge; inspect model.history before relying on these"
        print(io, "  ", status_hint)
    else
        print(io, "  not fitted; parameters: ", join(parameter_names(model), ", "))
    end
end

"""Aligned name/value table of parameters, as shown for a fitted model."""
function show_parameter_table(io, names, values)
    width = maximum(length, names)
    for (name, value) in zip(names, values)
        println(io, "    ", rpad(name, width), "  ", @sprintf("%13.6g", value))
    end
    return nothing
end

# Display of a saved fit.
function Base.show(io::IO, ::MIME"text/plain", r::GREMLResult)
    println(io, "GREMLResult (status=$(r.status), iterations=$(length(r.history)), n=$(r.n_obs))")
    names = vcat(r.parameter_names, r.fixed_names)
    width = max(maximum(length, names), length("fixed effect"))
    function table(label, names, values, errors)
        println(io, "  ", rpad(label, width), lpad("estimate", 14), isnothing(errors) ? "" : lpad("std. error", 14))
        for (j, name) in enumerate(names)
            println(io, "  ", rpad(name, width), @sprintf("%14.6g", values[j]),
                    isnothing(errors) ? "" : @sprintf("%14.6g", errors[j]))
        end
    end
    # Standard errors are shown for a converged fit, where their ingredients exist (not
    # all do for results of earlier versions).
    converged = r.status === :converged
    usable = converged && !isempty(r.information) && isposdef(Symmetric(r.information))
    table("parameter", r.parameter_names, r.parameters, usable ? sqrt.(diag(parameter_covariance(r))) : nothing)
    isempty(r.fixed_names) ||
        table("fixed effect", r.fixed_names, r.beta,
              converged && !isempty(r.beta_covariance) ? sqrt.(diag(r.beta_covariance)) : nothing)
    r.n_absorbed > 0 &&
        println(io, "  absorbed fixed effects of rank $(r.n_absorbed): adjusted for, no coefficients")
    converged || println(io, "  NOT CONVERGED: these are the parameters of the last evaluation, not estimates")
    isnothing(r.loglikelihood) || println(io, "  ", describe_loglikelihood(r.loglikelihood))
    if usable && size(r.score_covariance) == size(r.information) && any(!iszero, r.score_covariance)
        ratio = maximum(monte_carlo_errors(r) ./ sqrt.(diag(parameter_covariance(r))))
        probes = isnothing(r.solver) ? "the trace probes" : "$(r.solver.nprobes) trace probes"
        println(io, "  Monte Carlo error from ", probes, ": at most ", @sprintf("%.2g", ratio),
                " standard errors (monte_carlo_errors)")
    end
    for effects in near_boundary(r)
        println(io, "  ON THE BOUNDARY: the covariance of ", join(effects, ", "), " is (nearly) singular; ",
                "standard errors do not describe the uncertainty of these parameters")
    end
end

function describe_loglikelihood(l::LogLikelihood)
    probes = l.trace === :exact ? "exact" :
             @sprintf("Monte Carlo s.e. %.3g, %d probes, seed %d", l.se, l.nprobes, l.seed)
    return @sprintf("restricted log-likelihood %.4f (%s)", l.value, probes)
end
