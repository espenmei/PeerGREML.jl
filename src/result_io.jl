const RESULT_VERSION = 6

"""
    save_results(result, filename)

Save a `GREMLResult` to JLD2. The file holds the statistical fit only: no outcomes,
genotypes or relationship matrices.
"""
function save_results(result::GREMLResult, filename::AbstractString)
    jldsave(filename; result_version=RESULT_VERSION, result)
    return filename
end

"""
    load_results(filename)

Load a `GREMLResult` from a trusted JLD2 file. Results saved by earlier versions are
converted: none has the Monte Carlo covariance of the score, those before version 5 have
no log-likelihood, those before version 4 have no absorbed design, and those before
version 3 have no fixed-effect covariance, and an information matrix and
score only for a converged AI-REML fit.
"""
function load_results(filename::AbstractString)
    version = jldopen(filename, "r") do f
        haskey(f, "result_version") ? f["result_version"] : 1
    end
    version in 1:RESULT_VERSION ||
        throw(ArgumentError("unsupported result format version $version"))
    result = version == RESULT_VERSION ? load(filename, "result") :
             load(filename, "result"; typemap=earlier_result_typemap)
    result isa GREMLResult || throw(ArgumentError("file does not contain a GREML result"))
    return result
end

earlier_result_typemap(f, path, params) =
    path == "PeerGREML.GREMLResult" ? JLD2.Upgrade(GREMLResult) : JLD2.default_typemap(f, path, params)

# Earlier diagnostics nest the AI step in `details`; profile REML steps are dropped.
function earlier_diagnostics(old)
    out = FitDiagnostic[]
    for d in old
        details = d.details
        hasproperty(details, :information) || return FitDiagnostic[]
        push!(out, (; d.iteration, d.elapsed, d.beta, d.cg, details.step, details.halvings,
                    details.capped, details.next_parameters, details.information))
    end
    return out
end

function JLD2.rconvert(::Type{GREMLResult}, old::NamedTuple)
    field(name, default) = hasproperty(old, name) ? getproperty(old, name) : default
    # Version 5 lacks only the Monte Carlo covariance of the score; version 4 also the
    # log-likelihood; version 3 also the rank of an absorbed design, which it could not have.
    hasproperty(old, :beta_covariance) &&
        return GREMLResult(old.parameter_names, old.parameters, old.score, old.information,
                           old.fixed_names, old.beta, old.beta_covariance, old.status, old.n_obs,
                           old.n_fixed, field(:n_absorbed, 0),
                           old.blocks, old.solver, old.history, old.diagnostics,
                           old.elapsed, old.cg_total, old.backend, old.metadata,
                           field(:loglikelihood, nothing), zeros(0, 0))
    solver = old.solver isa AIREMLSolver ? old.solver : nothing
    history = convert(Vector{AIIteration}, old.history)
    diagnostics = earlier_diagnostics(field(:diagnostics, ()))
    # A converged AI-REML fit ended at its last evaluated point, where these were computed.
    at_estimates = old.status === :converged && !isnothing(solver) && !isempty(diagnostics) &&
                   last(history).parameters == old.parameters
    return GREMLResult(old.parameter_names, old.parameters,
                       at_estimates ? copy(last(history).score) : Float64[],
                       at_estimates ? copy(last(diagnostics).information) : zeros(0, 0),
                       field(:fixed_names, ["X[$i]" for i in 1:old.n_fixed]), old.beta, zeros(0, 0),
                       old.status, old.n_obs, old.n_fixed, 0, field(:blocks, BlockDescription[]),
                       solver, history, diagnostics, field(:elapsed, nothing),
                       field(:cg_total, nothing), field(:backend, nothing),
                       field(:metadata, Dict{String,String}()), nothing, zeros(0, 0))
end
