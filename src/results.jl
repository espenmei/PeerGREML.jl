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

"""
    delta_method(result, g; gradient=nothing) -> (; value, se)

Delta-method estimate and standard error of a scalar function `g` of the variance
components. `g` maps the parameter vector (in `result.parameter_names` order) to a number;
its value is `g(result.parameters)` and its standard error is `sqrt(J' C J)`, where
`C = parameter_covariance(result)` and `J = ∂g/∂θ` at the estimate. The Jacobian is formed
by central finite differences unless `gradient` (a function returning `∂g/∂θ`) is given.
Requires a converged, interior fit; see `near_boundary`.

Heritabilities, variance proportions, correlations and other derived quantities are all
`g`. For a model with parameters `[σ2_direct, σ2_social, σ_ds, σ2_residual]`:

    delta_method(result, θ -> θ[1] / (θ[1] + θ[4]))            # a variance proportion
    delta_method(result, θ -> θ[3] / sqrt(θ[1] * θ[2]))        # the direct–social correlation

`se` assumes the estimate is in the interior; it does not describe uncertainty on the
boundary, and does not include the Monte Carlo error of stochastic traces.
"""
function delta_method(r::GREMLResult, g; gradient=nothing)
    theta = r.parameters
    value = g(theta)
    value isa Real || throw(ArgumentError("g must return a real scalar, got $(typeof(value))"))
    C = parameter_covariance(r)
    J = isnothing(gradient) ? finite_difference_gradient(g, theta) : collect(Float64, gradient(theta))
    length(J) == length(theta) ||
        throw(DimensionMismatch("gradient has $(length(J)) entries for $(length(theta)) parameters"))
    return (; value=Float64(value), se=sqrt(max(dot(J, C, J), 0.0)))
end

"""Central-difference gradient of a scalar function `g` at `theta`."""
function finite_difference_gradient(g, theta)
    step = cbrt(eps(Float64))
    J = similar(theta)
    point = collect(Float64, theta)
    for i in eachindex(theta)
        h = step * max(abs(theta[i]), 1.0)
        point[i] = theta[i] + h
        plus = g(point)
        point[i] = theta[i] - h
        minus = g(point)
        point[i] = theta[i]
        J[i] = (plus - minus) / (2h)
    end
    return J
end

"""
    correlations(result) -> Vector of (effects => (; correlation, se))

The correlation `σ_rs / sqrt(σ_rr σ_ss)` of every pair of effects within a block, with its
delta-method standard error, for a converged fit. Blocks with one effect contribute
nothing. A correlation near ±1 is on the boundary, where the standard error does not
describe its uncertainty (see `near_boundary`).
"""
function correlations(r::GREMLResult)
    parameter_covariance(r)  # require a converged, positive-definite fit even with no pairs
    out = Pair{Vector{Symbol}, @NamedTuple{correlation::Float64, se::Float64}}[]
    offset = 0
    for block in r.blocks
        k = length(block.effects)
        pairs = parameter_pairs(k)
        for (position, (a, b)) in enumerate(pairs)
            a == b && continue
            ia, ib, iab = offset + a, offset + b, offset + position
            dm = delta_method(r, theta -> theta[iab] / sqrt(theta[ia] * theta[ib]))
            push!(out, [block.effects[a], block.effects[b]] => (; correlation=dm.value, se=dm.se))
        end
        offset += length(pairs)
    end
    return out
end

"""
    confint(result; level=0.95) -> (; parameters, beta)

Wald confidence intervals (`estimate ± z * se`) for the variance components and the fixed
effects of a converged fit, each as a vector of `(lower, upper)` tuples. These treat each
estimate as normal: they are not valid on the boundary (a variance near zero, a
correlation near ±1), and the variance-component intervals do not include the Monte Carlo
error of stochastic traces. For a derived quantity, use `delta_method` and the same `z`.
"""
function confint(r::GREMLResult; level::Real=0.95)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1)"))
    z = normal_quantile(0.5 + level / 2)
    se = standard_errors(r)
    interval(estimate, error) = [(estimate[j] - z * error[j], estimate[j] + z * error[j]) for j in eachindex(estimate)]
    return (; parameters=interval(r.parameters, se.parameters), beta=interval(r.beta, se.beta))
end

"""Standard-normal quantile via Acklam's rational approximation (|error| < 1.2e-9)."""
function normal_quantile(p)
    0 < p < 1 || throw(DomainError(p, "probability must be in (0, 1)"))
    a = (-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239)
    b = (-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1)
    c = (-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416)
    low, high = 0.02425, 1 - 0.02425
    if p < low
        q = sqrt(-2 * log(p))
        return (((((c[1]*q+c[2])*q+c[3])*q+c[4])*q+c[5])*q+c[6]) / ((((d[1]*q+d[2])*q+d[3])*q+d[4])*q+1)
    elseif p <= high
        q = p - 0.5
        rr = q * q
        return (((((a[1]*rr+a[2])*rr+a[3])*rr+a[4])*rr+a[5])*rr+a[6]) * q /
               (((((b[1]*rr+b[2])*rr+b[3])*rr+b[4])*rr+b[5])*rr+1)
    else
        q = sqrt(-2 * log(1 - p))
        return -(((((c[1]*q+c[2])*q+c[3])*q+c[4])*q+c[5])*q+c[6]) / ((((d[1]*q+d[2])*q+d[3])*q+d[4])*q+1)
    end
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
    isnothing(r.loglikelihood) || println(io, "  ", describe_loglikelihood(r.loglikelihood))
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
Optionally label the columns of `X` and supply string-to-string metadata (e.g. trait,
units, dataset version). An explicit solver must match the fitted one.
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
                       model.cg_total, on_device ? :gpu : :cpu, Dict{String,String}(metadata),
                       model.loglikelihood)
end

const RESULT_VERSION = 5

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
converted: none has a log-likelihood, those before version 4 have no absorbed design, and
those before version 3 have no fixed-effect covariance, and an information matrix and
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
    # Version 4 lacks only the log-likelihood; version 3 also the rank of an absorbed
    # design, which it could not have.
    hasproperty(old, :beta_covariance) &&
        return GREMLResult(old.parameter_names, old.parameters, old.score, old.information,
                           old.fixed_names, old.beta, old.beta_covariance, old.status, old.n_obs,
                           old.n_fixed, hasproperty(old, :n_absorbed) ? old.n_absorbed : 0,
                           old.blocks, old.solver, old.history, old.diagnostics,
                           old.elapsed, old.cg_total, old.backend, old.metadata, nothing)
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
                       field(:metadata, Dict{String,String}()), nothing)
end
