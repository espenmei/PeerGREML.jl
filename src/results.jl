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
stochastic traces. `beta_covariance` treats the variance components as known. A null
hypothesis that puts a variance at zero is itself on the boundary, where estimate /
standard error is not standard normal.

- `loglikelihood`: the restricted log-likelihood with its Monte Carlo standard error and
  settings, if `loglikelihood!(model)` was called before the snapshot, otherwise
  `nothing`. A fit never computes it. `loglikelihood(result)`, `aic(result)` and
  `bic(result)` read it.
- `score_covariance`: the Monte Carlo covariance of the score from the trace probes (zero
  with exact traces, empty in results of earlier versions). `monte_carlo_errors(result)`
  turns it into the error the probes leave in the estimates.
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
    loglikelihood::Union{Nothing,LogLikelihood}
    score_covariance::Matrix{Float64}
end

function require_fitted(model::GREMLModel)
    model.status in (:converged, :iteration_limit) ||
        throw(ArgumentError("model has not completed fitting successfully"))
    return nothing
end

"""
    snapshot(model; fixed_names, metadata, solver)

Copy the statistical fit of a model into a `GREMLResult`: estimates, score, information
matrix, fixed-effect covariance, solver settings, history and diagnostics (and the
log-likelihood, if `loglikelihood!` computed one), without retaining inputs or workspaces.
The columns of `X` keep the names of the `Phenotypes` unless `fixed_names` relabels them.
Optionally supply string-to-string metadata (e.g. trait, units, dataset version). An
explicit solver must match the fitted one.
"""
function snapshot(model::GREMLModel; solver::Union{Nothing, AIREMLSolver}=nothing,
                  fixed_names=nothing, metadata=Dict{String,String}())
    require_fitted(model)
    isnothing(solver) || solver === model.solver ||
        throw(ArgumentError("solver settings do not match the fitted model"))
    p = length(model.beta)
    names = isnothing(fixed_names) ? copy(model.phenotypes.names) : collect(String, fixed_names)
    length(names) == p && allunique(names) ||
        throw(ArgumentError("fixed_names must contain one unique name per column of X"))
    blocks = BlockDescription[(effects=copy(b.effects), kernel=describe(b.kernel),
                               incidences=collect(describe.(b.incidences))) for b in model.blocks]
    on_device = any(b -> has_device_workspace(b.workspace), block_workspaces(model))
    absorbed = model.phenotypes.absorbed
    return GREMLResult(parameter_names(model), copy(model.parameters), copy(model.score),
                       copy(model.information), names, copy(model.beta), copy(model.beta_covariance),
                       model.status, nobs(model.phenotypes), p, isnothing(absorbed) ? 0 : absorbed.rank,
                       blocks, model.solver,
                       deepcopy(model.history), deepcopy(model.diagnostics), model.elapsed,
                       model.cg_total, on_device ? :gpu : :cpu, Dict{String,String}(metadata),
                       model.loglikelihood, copy(model.score_covariance))
end
