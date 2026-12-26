"""
    AIREMLSolver(; kwargs...)

Average-information REML. Each block covariance is parameterized by its log-Cholesky
factor (`Σ_b = L_b L_b'`, log diagonal), so every update keeps all `Σ_b` positive
definite and estimates on the boundary (a correlation of ±1, a variance near zero)
are reached without leaving the parameter space.

- `trace`: `:stochastic` (default) uses `nprobes` Rademacher probes from `seed`, fixed for
  the whole fit; `:exact` is for small validation problems only
- `maxiter`, `tol`: stop when every proposed change in the natural parameters, divided
  by the step length, is below `tol` times the parameter's scale: `|θ_j|` for variances,
  `sqrt(σ_rr σ_ss)` for covariances (floored at 1e-8 times the total variance), and no
  variance is being held back from growing by the step cap. A variance that has settled
  at zero (below `min(tol, 1e-4)` times the largest variance, with a negative score) is
  not waited for, nor are the covariances of its effect: the fit ends there, with the
  variance small but not exactly zero, and `near_boundary` reports it
- `step`, `adaptive_step`: starting step length in (0, 1]; when adaptive, the next step
  grows by 1.5 (up to 1) when the AI step in standard errors fell by at least 10% and is
  halved when it rose by more than 10% (as in PeerIGE.jl)
- `cg_reltol`, `cg_maxiter`, `cg_warm_start`: CG settings. Every solve must reach a
  true relative residual of `cg_reltol`; the default `1e-6` is far below what the
  estimates and their standard errors can resolve, and a tighter one only costs CG
  iterations (about 40% more at `1e-9`)
- `verbose`: timestamped progress: the model and settings; every CG solve (start,
  progress every 100 CG iterations or 10 s, and outcome); after each AI iteration a
  table of estimates, scores and next changes, with timing, CG work and peak memory

Each iteration targets `θ + step * AI⁻¹ score` in the natural parameters. A positive-
definite target is taken exactly when no variance changes by more than a factor of 5
(each `log L_rr` within `log(5)/2`); otherwise the update is the feasible point nearest
the target in the AI metric. The convergence criterion uses this update; a final safety
halving bounds every variance change to a factor of 5.
"""
Base.@kwdef struct AIREMLSolver
    trace::Symbol = :stochastic
    nprobes::Int = 64
    seed::Int = 123
    maxiter::Int = 100
    tol::Float64 = 1e-4
    step::Float64 = 1.0
    adaptive_step::Bool = true
    verbose::Bool = false
    cg_reltol::Float64 = 1e-6
    cg_maxiter::Int = 2000
    cg_warm_start::Bool = false
end

function validate(solver::AIREMLSolver)
    solver.maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    isfinite(solver.tol) && solver.tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    0 < solver.step <= 1 || throw(ArgumentError("step must be in (0, 1]"))
    solver.cg_maxiter > 0 && isfinite(solver.cg_reltol) && solver.cg_reltol > 0 ||
        throw(ArgumentError("invalid CG settings"))
    return nothing
end
