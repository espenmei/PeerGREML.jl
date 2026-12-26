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
    monte_carlo_errors(result) -> Vector

The standard error that the stochastic trace leaves in each variance component, in the
order of `result.parameter_names`: how far the estimates would move with another `seed`.
It is separate from `standard_errors`, which describe the sampling of the data and do not
include it. Compare the two: a Monte Carlo error that is a small fraction of the standard
error means the probes are enough (and fewer may do); a large one calls for more
`nprobes`. With exact traces it is zero.

The fit solves `score(θ) = 0` with `tr(P dV_j)` replaced by its mean over the probes, so
the estimates inherit the error of that mean. With `S` the covariance of the score from
the spread of the probes (`result.score_covariance`) and `C` the inverse information, the
covariance of the estimates is `C S C`. Like `C` itself this is a large-sample
approximation at a converged interior estimate, and with few probes `S` is itself
uncertain.
"""
function monte_carlo_errors(r::GREMLResult)
    C = parameter_covariance(r)
    size(r.score_covariance) == size(C) ||
        throw(ArgumentError("this result has no Monte Carlo covariance of the score " *
                            "(it was saved by an earlier version)"))
    return sqrt.(max.(diag(C * r.score_covariance * C), 0.0))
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

# Inference works on a fitted model as on its snapshot.
for f in (:parameter_covariance, :standard_errors, :monte_carlo_errors, :correlations, :near_boundary)
    @eval $f(model::GREMLModel) = $f(snapshot(model))
end
delta_method(model::GREMLModel, g; kwargs...) = delta_method(snapshot(model), g; kwargs...)
confint(model::GREMLModel; kwargs...) = confint(snapshot(model); kwargs...)

# The fixed effects through the generic verbs of StatsAPI, as in GLM or MixedModels.

"""
    coef(model_or_result), vcov(model_or_result), stderror(model_or_result)

The fixed-effect estimates, their covariance matrix `(X'V⁻¹X)⁻¹` (which treats the
variance components as known) and their standard errors. The variance components are
`parameters`, with `parameter_covariance` and `standard_errors`.
"""
function coef(model::GREMLModel)
    require_fitted(model)
    return copy(model.beta)
end
coef(r::GREMLResult) = copy(r.beta)

function vcov(model::GREMLModel)
    require_fitted(model)
    return copy(model.beta_covariance)
end
function vcov(r::GREMLResult)
    isempty(r.beta_covariance) && r.n_fixed > 0 &&
        throw(ArgumentError("this result has no fixed-effect covariance matrix"))
    return copy(r.beta_covariance)
end

stderror(x::Union{GREMLModel, GREMLResult}) = sqrt.(diag(vcov(x)))

nobs(model::GREMLModel) = nobs(model.phenotypes)
nobs(r::GREMLResult) = r.n_obs

"""
    dof_residual(model_or_result)

Residual degrees of freedom: observations less fixed effects, estimated and absorbed.
"""
dof_residual(x::Union{GREMLModel, GREMLResult}) = residual_dof(x)

"""
    residuals(model), fitted(model)

The BLUP of the residuals, `σ²_e P y` (the `residual` of `ranef`), and the fitted values
`y - residuals(model)`: fixed effects, absorbed or not, plus the predicted random
effects. Neither needs a CG solve.
"""
function residuals(model::GREMLModel)
    require_fitted(model)
    return last(model.parameters) .* model.workspace.Py
end
fitted(model::GREMLModel) = model.phenotypes.y .- residuals(model)
