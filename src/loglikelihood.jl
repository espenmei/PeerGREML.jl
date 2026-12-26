"""A Lanczos recursion has reached an invariant subspace when `β <= this * |α|`."""
const LANCZOS_BREAKDOWN = 1e-10

"""Steps between evaluations of the quadrature, where convergence is judged."""
const LANCZOS_CHECK = 5

"""
`z' log(A) z / (z'z)` from `k` Lanczos steps started at `z`: the Gauss quadrature
`Σ_i τ_i² log θ_i` with the eigenvalues `θ` and first eigenvector components `τ` of the
tridiagonal matrix of column `c`.
"""
function lanczos_quadrature(alpha, beta, k, c)
    k == 0 && return 0.0
    F = eigen(SymTridiagonal(alpha[1:k, c], beta[1:(k - 1), c]))
    all(>(0), F.values) ||
        error("the covariance is not positive definite (Ritz value $(minimum(F.values))), " *
              "so it has no log-determinant")
    return sum(abs2(F.vectors[1, i]) * log(F.values[i]) for i in 1:k)
end

"""
    lanczos_logdet(ws, probes; tol, maxiter)

Stochastic Lanczos quadrature for the log-determinant of the covariance at the workspace's
parameters. Every probe `z` runs its own Lanczos recursion, and all of them share one
covariance product per step, as the columns of a CG batch do. Returns the estimate of
`z' log(V) z` of every probe and the steps taken; their mean estimates `tr log V`.

With an absorbed design (projector `M`), the recursions start at `M z` and run on `M V M`,
which stay in the complement of the absorbed columns: the mean then estimates the
log-determinant of `V` restricted to that complement, `log det(A'VA)` for an orthonormal
basis `A` of it.

Stops when the mean changes by at most `tol` over $LANCZOS_CHECK steps, and fails after
`maxiter` steps. The CG scratch of the workspace holds the three `n x nprobes` matrices.
"""
function lanczos_logdet(ws::REMLWorkspace, settings; tol, maxiter)
    op, absorbed = ws.solver.operator, ws.absorbed
    n = size(op, 1)
    w = probe_count(n, settings)
    Q, Qold, AQ = columns!(ws.solver.r, w), columns!(ws.solver.p, w), columns!(ws.solver.q, w)
    fill_trace_probes!(Q, settings)
    isnothing(absorbed) || project_out!(Q, absorbed, Q)
    fill!(Qold, 0)
    alpha, beta = zeros(maxiter, w), zeros(maxiter, w)
    norms2, len, stopped = zeros(w), zeros(Int, w), zeros(Bool, w)
    foreach_column(1:w) do c
        q = view(Q, :, c)
        norms2[c] = sum(abs2, q)
        # A probe that the absorbed design removes contributes nothing.
        if norms2[c] <= ABSORBED_ZERO_TOLERANCE^2 * n
            norms2[c], stopped[c] = 0.0, true
            fill!(q, 0)
        else
            q ./= sqrt(norms2[c])
        end
    end
    values, previous = zeros(w), NaN
    for k in 1:maxiter
        mul!(AQ, op, Q)
        isnothing(absorbed) || project_out!(AQ, absorbed, AQ)
        foreach_column(1:w) do c
            stopped[c] && return
            q, qold, v = view(Q, :, c), view(Qold, :, c), view(AQ, :, c)
            a = dot(q, v)
            b_old = k == 1 ? 0.0 : beta[k - 1, c]
            @. v = v - a * q - b_old * qold
            b = norm(v)
            alpha[k, c], beta[k, c], len[c] = a, b, k
            if b <= LANCZOS_BREAKDOWN * abs(a)
                stopped[c] = true
                fill!(q, 0)
            else
                copyto!(qold, q)
                @. q = v / b
            end
        end
        if k % LANCZOS_CHECK == 0 || all(stopped)
            for c in 1:w
                values[c] = norms2[c] * lanczos_quadrature(alpha, beta, len[c], c)
            end
            current = sum(values) / w
            (all(stopped) || abs(current - previous) <= tol) && return (; values, steps=k)
            previous = current
        end
    end
    error("the Lanczos log-determinant did not converge to tol=$tol within $maxiter steps")
end

"""
    loglikelihood!(model; trace, nprobes, seed, tol=1e-4, maxiter=500) -> NamedTuple

Compute the restricted (REML) log-likelihood of a converged fit at its estimates, store
it in `model.loglikelihood` and return it: `value`, its Monte Carlo standard error `se`,
and the settings used. This is the only function that computes a likelihood. `fit!` never
does: AI-REML works from the score and the average information, and the likelihood is
needed only to compare models. `loglikelihood(model)`, `aic(model)` and `bic(model)` read
the stored value, and `snapshot` copies it into the result. The next `fit!` discards it.

    -2 logL = log det V + log det(X'V⁻¹X) + y'Py + (n - p) log 2π

`y'Py` and `X'V⁻¹X` are left by the fit, so the cost is `log det V`. It is estimated by
stochastic Lanczos quadrature: `tr log V` is the mean of `z' log(V) z` over the probes,
each from a Lanczos recursion, with one covariance product shared by all probes per step.
The work is about that of one more REML evaluation (some tens of batched covariance
products of `nprobes` columns); no CG solves.

- `trace`, `nprobes`, `seed`: the probes, by default those of the fit. `trace=:exact`
  uses unit vectors and has no Monte Carlo error; it is for small validation problems.
- `tol`: the Lanczos recursions stop when the log-determinant changes by at most `tol`
  over $LANCZOS_CHECK steps; `maxiter` steps without that is an error.

Comparing models:

- REML likelihoods are comparable only between models with the **same outcomes, fixed
  effects `X` and absorbed design**; they may differ in their variance blocks.
- A comparison uses the *difference* of two log-likelihoods, each with a Monte Carlo
  error of `se`. Use the **same `seed` and `nprobes`** for both models: the same probes
  make the errors largely cancel in the difference, whereas `se` describes each value on
  its own. `likelihood_ratio(full, reduced)` gives the difference with its own error.
  The same holds for a difference in `aic` or `bic`.
- A null hypothesis that puts a variance at zero is on the boundary: twice the difference
  in log-likelihood is then not chi-squared with the usual degrees of freedom (for one
  variance it is a 50:50 mixture of 0 and chi-squared(1)).

With an absorbed design `W` (rank `k`) the likelihood is that of the design `[X W]`, with
`W` entering through an orthonormal basis `Q` of its column space:

    -2 logL = log det V + log det(Q'V⁻¹Q) + log det(X'P_W X) + y'Py + (n - p - k) log 2π.

It differs from the likelihood written with explicit dummy columns by a constant that
depends only on the absorbed design.
"""
function loglikelihood!(model::GREMLModel; trace::Symbol=fitted_solver(model).trace,
                        nprobes::Integer=fitted_solver(model).nprobes,
                        seed::Integer=fitted_solver(model).seed, tol::Real=1e-4, maxiter::Integer=500)
    model.status === :converged ||
        throw(ArgumentError("the log-likelihood is computed at the estimates of a converged fit; " *
                            "the status is :$(model.status)"))
    tol > 0 && maxiter > 0 || throw(ArgumentError("tol and maxiter must be positive"))
    ws, ph = model.workspace, model.phenotypes
    ws.solver.operator.theta == model.parameters ||
        throw(ArgumentError("the workspace is no longer at the estimates of the model; refit it"))
    started = time()
    settings = AIREMLSolver(; trace, nprobes, seed)
    p = size(ph.X, 2)
    estimate = lanczos_logdet(ws, settings; tol, maxiter)
    w = length(estimate.values)
    logdet_v = sum(estimate.values) / w
    # Unit-vector probes give the trace exactly; otherwise the probes are a random sample.
    logdet_se = trace === :exact || w < 2 ? 0.0 :
                sqrt(sum(abs2, estimate.values .- logdet_v) / (w - 1) / w)
    logdet_fixed = p == 0 ? 0.0 : -logdet(cholesky(Symmetric(model.beta_covariance)))
    quadratic = dot(ph.y, ws.Py)
    value = -0.5 * (logdet_v + logdet_fixed + quadratic + residual_dof(model) * log(2π))
    model.loglikelihood = (; value, se=0.5 * logdet_se, logdet=logdet_v, trace, nprobes=w,
                           seed=Int(seed), tol=Float64(tol), lanczos_steps=estimate.steps,
                           elapsed=time() - started, probe_values=estimate.values)
    return model.loglikelihood
end

"""
    likelihood_ratio(full, reduced) -> (; statistic, se, paired)

Twice the difference of the stored restricted log-likelihoods of two fits (models or
results), `2 (logL(full) - logL(reduced))`, with the Monte Carlo standard error of that
difference. Both must have a log-likelihood from `loglikelihood!`; nothing is computed
here.

When both were computed with the same probes (`trace`, `nprobes` and `seed`, on the same
number of observations) the comparison is `paired`: the difference is taken probe by
probe, so the error the probes share cancels and `se` is that of the difference itself,
usually far below the errors of the two values. Otherwise the two errors are independent
and add in quadrature. Prefer paired comparisons, and treat a statistic that is not large
relative to `se` as undetermined: recompute both with more probes.

This is a statistic, not a test: the models must be nested and have the same outcomes,
fixed effects and absorbed design, and when the reduced model puts a variance at zero the
reference distribution is not chi-squared with the usual degrees of freedom (for one
variance, a 50:50 mixture of 0 and chi-squared(1)).
"""
function likelihood_ratio(full::Union{GREMLModel, GREMLResult}, reduced::Union{GREMLModel, GREMLResult})
    a, b = stored_loglikelihood(full), stored_loglikelihood(reduced)
    statistic = 2 * (a.value - b.value)
    paired = (a.trace, a.nprobes, a.seed) == (b.trace, b.nprobes, b.seed) &&
             length(a.probe_values) == length(b.probe_values)
    paired || return (; statistic, se=2 * hypot(a.se, b.se), paired)
    w = length(a.probe_values)
    (a.trace === :exact || w < 2) && return (; statistic, se=0.0, paired)
    # value = -logdet / 2 + ..., so the statistic is minus the mean probe difference.
    differences = a.probe_values .- b.probe_values
    center = sum(differences) / w
    return (; statistic, se=sqrt(sum(abs2, differences .- center) / (w - 1) / w), paired)
end

function fitted_solver(model::GREMLModel)
    require_fitted(model)
    return model.solver
end

"""Residual degrees of freedom: observations less fixed effects, estimated and absorbed."""
residual_dof(r::GREMLResult) = r.n_obs - r.n_fixed - r.n_absorbed
function residual_dof(model::GREMLModel)
    absorbed = model.phenotypes.absorbed
    return nobs(model.phenotypes) - length(model.beta) - (isnothing(absorbed) ? 0 : absorbed.rank)
end

function stored_loglikelihood(x::Union{GREMLModel, GREMLResult})
    isnothing(x.loglikelihood) &&
        throw(ArgumentError("no log-likelihood has been computed for this fit; it is never " *
                            "computed implicitly: call loglikelihood!(model) first" *
                            (x isa GREMLResult ? ", then snapshot(model)" : "")))
    return x.loglikelihood
end

"""
    loglikelihood(model_or_result) -> Float64

The restricted log-likelihood stored by `loglikelihood!(model)`. It is never computed
here: without a stored value this is an error. `x.loglikelihood` has its Monte Carlo
standard error and settings.
"""
loglikelihood(x::Union{GREMLModel, GREMLResult}) = stored_loglikelihood(x).value

"""
    aic(model_or_result) -> Float64
    bic(model_or_result) -> Float64

Information criteria from the stored restricted log-likelihood (see `loglikelihood!`,
which must have been called): `aic = -2 logL + 2q` and `bic = -2 logL + q log(n - p)`,
with `q` the number of covariance parameters and `n - p` the residual degrees of freedom
(the REML convention: fixed effects are not counted). Lower is better. Compare only models
with the same outcomes, fixed effects and absorbed design, computed with the same probes;
a parameter estimated on the boundary is still counted.
"""
aic(x::Union{GREMLModel, GREMLResult}) = -2 * loglikelihood(x) + 2 * length(x.parameters)
bic(x::Union{GREMLModel, GREMLResult}) =
    -2 * loglikelihood(x) + length(x.parameters) * log(residual_dof(x))
