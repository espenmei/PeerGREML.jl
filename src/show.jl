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
