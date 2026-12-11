const BlockDescription = @NamedTuple{effects::Vector{Symbol}, kernel::String,
                                     incidences::Vector{String}}

"""
    GREMLResult

The statistical fit, detached from the data: what is needed to inspect a fit and to do
inference later, without outcomes, genotypes, relationship matrices or workspaces.
Create one with `snapshot(model)`, and keep it with `save_results` / `load_results`.

- `parameter_names`, `parameters`: the variance components (`effect_covariances(result)`
  arranges them as one covariance matrix per block)
- `score`, `information`: the REML score and the average-information matrix at
  `parameters`; `parameter_covariance(result)` is the inverse information
- `fixed_names`, `beta`, `beta_covariance`: the fixed effects and `(X'V⁻¹X)⁻¹`
- `status`, `n_obs`, `n_fixed`, `blocks` (effects, kernel and incidences of each block),
  `solver` (the settings used, including probes and seed), `backend`, `metadata`
- `n_absorbed`: the rank of a design absorbed with `Phenotypes(y, X; absorb=W)`, 0
  without one. Those fixed effects are adjusted for in every quantity here but have no
  coefficients; `beta_covariance` is then the covariance of the coefficients of `X` in
  the model that includes them, and `n_obs - n_fixed - n_absorbed` are the residual
  degrees of freedom
- `history` (parameters, score and criterion at every evaluation), `diagnostics` (per
  evaluation: fixed effects, CG work, step, capped parameters, next parameters and the
  information matrix), `elapsed`, `cg_total`

All estimates refer to the same point, the last one evaluated. With stochastic traces the
score is the one the fit solved, computed with its own probes, so it is near zero at
convergence whatever the Monte Carlo error. The inverse information is the usual
large-sample covariance of the variance components at a converged interior estimate; it
is not a valid description of the uncertainty of an estimate on the boundary (a variance
near zero, a correlation of ±1), and it does not include the Monte Carlo error of
stochastic traces. `beta_covariance` treats the variance components as known. No
likelihood value is computed, so inference is by Wald statistics; a null hypothesis that
puts a variance at zero is itself on the boundary, where estimate / standard error is
not standard normal.
"""
struct GREMLResult
    parameter_names::Vector{String}
    parameters::Vector{Float64}
    score::Vector{Float64}
    information::Matrix{Float64}
    fixed_names::Vector{String}
    beta::Vector{Float64}
    beta_covariance::Matrix{Float64}
    status::Symbol
    n_obs::Int
    n_fixed::Int
    n_absorbed::Int
    blocks::Vector{BlockDescription}
    solver::Union{Nothing, AIREMLSolver}
    history::Vector{AIIteration}
    diagnostics::Vector{FitDiagnostic}
    elapsed::Union{Nothing,Float64}
    cg_total::Union{Nothing,CGDiagnostics}
    backend::Union{Nothing,Symbol}
    metadata::Dict{String,String}
end

"""
    parameter_covariance(result)

Inverse of the average-information matrix: the large-sample covariance matrix of the
variance components, in the order of `result.parameter_names`. For a function `g` of the
parameters with gradient `J` at the estimates, the delta method gives the variance
`J * parameter_covariance(result) * J'`. Requires a converged fit; check
`near_boundary(result)` before relying on it.
"""
function parameter_covariance(r::GREMLResult)
    r.status === :converged ||
        throw(ArgumentError("the fit did not converge (status $(r.status)): its parameters are not estimates"))
    isempty(r.information) &&
        throw(ArgumentError("this result has no information matrix at its estimates"))
    factor = cholesky(Symmetric(r.information); check=false)
    issuccess(factor) || throw(ArgumentError("the information matrix is not positive definite"))
    return inv(factor)
end

"""
    standard_errors(result) -> (; parameters, beta)

Standard errors of the variance components (from `parameter_covariance`) and of the
fixed effects (from `result.beta_covariance`), for a converged fit.
"""
function standard_errors(r::GREMLResult)
    parameters = sqrt.(diag(parameter_covariance(r)))
    isempty(r.beta_covariance) && r.n_fixed > 0 &&
        throw(ArgumentError("this result has no fixed-effect covariance matrix; " *
                            "parameter_covariance(result) is available"))
    return (; parameters, beta=sqrt.(diag(r.beta_covariance)))
end

"""A block covariance counts as on the boundary below this fraction of the largest variance."""
const BOUNDARY_TOLERANCE = 1e-4

"""
    near_boundary(result)

The effects of every block whose covariance matrix is singular or nearly so: its smallest
eigenvalue is below $BOUNDARY_TOLERANCE times the largest variance in the model. This
covers a variance near zero and a correlation near ±1. For such a block the inverse
information does not describe the uncertainty of the estimates.
"""
function near_boundary(r::GREMLResult)
    covariances = effect_covariances(r)
    isempty(covariances) && return Vector{Symbol}[]
    scale = maximum(maximum(diag(Σ)) for (_, Σ) in covariances)
    return [effects for (effects, Σ) in covariances
            if eigmin(Symmetric(Σ)) < BOUNDARY_TOLERANCE * scale]
end

function effect_covariances(r::GREMLResult)
    out = Pair{Vector{Symbol}, Matrix{Float64}}[]
    offset = 0
    for block in r.blocks
        k = length(block.effects)
        push!(out, copy(block.effects) => covariance_matrix(r.parameters, k, offset))
        offset += length(parameter_pairs(k))
    end
    return out
end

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
    for effects in near_boundary(r)
        println(io, "  ON THE BOUNDARY: the covariance of ", join(effects, ", "), " is (nearly) singular; ",
                "standard errors do not describe the uncertainty of these parameters")
    end
end

function require_fitted(model::GREMLModel)
    model.status in (:converged, :iteration_limit) ||
        throw(ArgumentError("model has not completed fitting successfully"))
    return nothing
end

"""
    snapshot(model; fixed_names, metadata, solver)

Copy the statistical fit of a model into a `GREMLResult`: estimates, score, information
matrix, fixed-effect covariance, solver settings, history and diagnostics, without
retaining inputs or workspaces. Optionally label the columns of `X` and supply
string-to-string metadata (e.g. trait, units, dataset version). An explicit solver must
match the fitted one.
"""
function snapshot(model::GREMLModel; solver::Union{Nothing, AIREMLSolver}=nothing,
                  fixed_names=nothing, metadata=Dict{String,String}())
    require_fitted(model)
    isnothing(solver) || solver === model.solver ||
        throw(ArgumentError("solver settings do not match the fitted model"))
    p = length(model.beta)
    names = isnothing(fixed_names) ? ["X[$i]" for i in 1:p] : collect(String, fixed_names)
    length(names) == p && allunique(names) ||
        throw(ArgumentError("fixed_names must contain one unique name per column of X"))
    blocks = BlockDescription[(effects=copy(b.effects), kernel=describe(b.kernel),
                               incidences=collect(describe.(b.incidences))) for b in model.blocks]
    on_device = any(b -> has_device_workspace(b.workspace), model.workspace.solver.operator.blocks)
    absorbed = model.phenotypes.absorbed
    return GREMLResult(parameter_names(model), copy(model.parameters), copy(model.score),
                       copy(model.information), names, copy(model.beta), copy(model.beta_covariance),
                       model.status, nobs(model.phenotypes), p, isnothing(absorbed) ? 0 : absorbed.rank,
                       blocks, model.solver,
                       deepcopy(model.history), deepcopy(model.diagnostics), model.elapsed,
                       model.cg_total, on_device ? :gpu : :cpu, Dict{String,String}(metadata))
end

const RESULT_VERSION = 4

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
converted: none has an absorbed design, and those before version 3 have no fixed-effect
covariance, and an information matrix and score only for a converged AI-REML fit.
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
    # Version 3 lacks only the rank of an absorbed design, which it could not have.
    hasproperty(old, :beta_covariance) &&
        return GREMLResult(old.parameter_names, old.parameters, old.score, old.information,
                           old.fixed_names, old.beta, old.beta_covariance, old.status, old.n_obs,
                           old.n_fixed, 0, old.blocks, old.solver, old.history, old.diagnostics,
                           old.elapsed, old.cg_total, old.backend, old.metadata)
    field(name, default) = hasproperty(old, name) ? getproperty(old, name) : default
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
                       field(:metadata, Dict{String,String}()))
end
