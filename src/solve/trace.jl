const MAX_EXACT_TRACE_BYTES = 2 * 1024^3

function probe_count(n, solver)
    n >= 0 || throw(ArgumentError("outcome count must be nonnegative"))
    if solver.trace == :exact
        n <= isqrt(MAX_EXACT_TRACE_BYTES ÷ sizeof(Float64)) ||
            throw(ArgumentError("exact trace probes exceed the 2 GiB limit; use trace=:stochastic for large data"))
        return n
    elseif solver.trace == :stochastic
        solver.nprobes > 0 || throw(ArgumentError("nprobes must be positive"))
        return solver.nprobes
    end
    throw(ArgumentError("trace must be :exact or :stochastic"))
end

function fill_trace_probes!(probes, solver)
    if solver.trace == :exact
        fill!(probes, 0)
        for i in axes(probes, 1)
            probes[i, i] = sqrt(size(probes, 1))
        end
    else
        # Preserve the seeded bulk Bool draw; only its Float64 expansion goes into rhs.
        signs = rand(MersenneTwister(solver.seed), Bool, size(probes))
        probes .= 2 .* signs .- 1
    end
    return probes
end

"""
    trace_probes(n, solver)

Probe matrix for trace estimation. `trace=:exact` uses scaled unit vectors (exact, for
small validation problems); `trace=:stochastic` uses `nprobes` Rademacher vectors drawn
from `MersenneTwister(seed)`, fixed for the whole fit.
"""
trace_probes(n, solver) =
    fill_trace_probes!(Matrix{Float64}(undef, n, probe_count(n, solver)), solver)

"""
    ProbeSolves(phenotypes, probes; warm_start=false)
    ProbeSolves(phenotypes, solver)

The right-hand sides of the first CG batch of a REML evaluation, `[y probes X]`, with
their solutions and projections. The columns of `X` are solved together with the
outcomes and the probes, so they share every covariance product. With `warm_start` (the
solver's `cg_warm_start`) the solutions `V⁻¹ [y probes X]` (`P_W [y probes X]` with an
absorbed design) are kept across iterations as initial guesses; otherwise the outcome
and probe columns are projected in place. Memory: two `n x (1 + nprobes + p)` matrices,
three with warm starts. With a solver, the probes are generated directly in the
right-hand side.
"""
mutable struct ProbeSolves
    rhs::Matrix{Float64}
    solutions::Matrix{Float64}  # the same array as `projected` without warm starts
    projected::Matrix{Float64}  # `P [y probes]`; the columns of `X` are not projected
    nprobes::Int
    initialized::Bool
end

function ProbeSolves(rhs::Matrix{Float64}, nprobes::Int, warm_start::Bool)
    projected = zeros(size(rhs))
    return ProbeSolves(rhs, warm_start ? zeros(size(rhs)) : projected, projected, nprobes, false)
end

function ProbeSolves(phenotypes::Phenotypes, solver)
    y, X = phenotypes.y, phenotypes.X
    n = length(y)
    p = probe_count(n, solver)
    p > 0 || throw(DimensionMismatch("probes must have at least one column"))
    rhs = Matrix{Float64}(undef, n, 1 + p + size(X, 2))
    copyto!(view(rhs, :, 1), y)
    fill_trace_probes!(view(rhs, :, 2:(1 + p)), solver)
    copyto!(view(rhs, :, (2 + p):size(rhs, 2)), X)
    return ProbeSolves(rhs, p, solver.cg_warm_start)
end

function ProbeSolves(phenotypes::Phenotypes, probes::AbstractMatrix; warm_start::Bool=false)
    size(probes, 1) == nobs(phenotypes) && size(probes, 2) > 0 ||
        throw(DimensionMismatch("probes must have n rows and at least one column"))
    rhs = Matrix{Float64}(hcat(phenotypes.y, probes, phenotypes.X))
    return ProbeSolves(rhs, size(probes, 2), warm_start)
end

nprobes(s::ProbeSolves) = s.nprobes
"""Columns of the outcome and the probes, which are projected."""
outcome_columns(s::ProbeSolves) = 1:(1 + s.nprobes)
probe_columns(s::ProbeSolves) = 2:(1 + s.nprobes)
"""Columns of the fixed-effect design `X`."""
fixed_columns(s::ProbeSolves) = (2 + s.nprobes):size(s.rhs, 2)
keeps_solutions(s::ProbeSolves) = s.solutions !== s.projected
