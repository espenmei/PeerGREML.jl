const AIIteration = @NamedTuple{iteration::Int, parameters::Vector{Float64},
                               score::Vector{Float64}, criterion::Float64}
const CGDiagnostics = @NamedTuple{solves::Int, iterations::Int, max_iterations::Int,
                                  max_residual::Float64}
const FitDiagnostic = @NamedTuple{iteration::Int, elapsed::Float64, beta::Vector{Float64},
                                  cg::CGDiagnostics, step::Float64, halvings::Int,
                                  capped::Vector{Int}, next_parameters::Vector{Float64},
                                  information::Matrix{Float64}}
"""
A restricted log-likelihood computed by `loglikelihood!`: its `value` and Monte Carlo
standard error `se` (zero with exact probes), the log-determinant term `logdet` it was
estimated from, and the settings used (`trace`, `nprobes`, `seed`, Lanczos `tol` and the
`lanczos_steps` taken), with the time in seconds. `probe_values` are the estimates of
`z' log(V) z` of the individual probes, whose mean is `logdet`: two models computed with
the same probes are compared probe by probe (`likelihood_ratio`).
"""
const LogLikelihood = @NamedTuple{value::Float64, se::Float64, logdet::Float64, trace::Symbol,
                                  nprobes::Int, seed::Int, tol::Float64, lanczos_steps::Int,
                                  elapsed::Float64, probe_values::Vector{Float64}}

"""
    GREMLModel(phenotypes, blocks::VarianceBlock...)

Linear mixed model `y = X b + (random effects of each block) + e`, where a residual
block is appended automatically. Parameters are the concatenated block parameters
(see `parameter_names`). Fit with `fit!(model, AIREMLSolver())`. For example

    GREMLModel(ph, VarianceBlock(K, I; effects=(:direct,)))                # direct
    GREMLModel(ph, VarianceBlock(K, I, S; effects=(:direct, :social)))     # social

where `S[i, j]` is the exposure of observation `i` to individual `j`'s social effect.

After a fit, `parameters`, `beta`, `score`, `information` (the average-information
matrix) and `beta_covariance` (`(X'V⁻¹X)⁻¹`) all refer to the same point: the last one
evaluated. `score_covariance` is the Monte Carlo covariance of that score from the trace
probes (zero with exact traces; see `monte_carlo_errors`). `snapshot(model)` copies
them, without data, for saving and later inference.
A fit never computes the likelihood: `loglikelihood!(model)` does, on request, and keeps
it in `model.loglikelihood` until the next `fit!`.

Fixed effects absorbed with `Phenotypes(y, X; absorb=W)` are adjusted for in all of
these but have no coefficients: `beta` and `beta_covariance` belong to the columns of `X`.
"""
mutable struct GREMLModel{B<:Tuple, W}
    const phenotypes::Phenotypes
    const blocks::B
    const workspace::W
    const parameters::Vector{Float64}
    const beta::Vector{Float64}
    const score::Vector{Float64}
    const information::Matrix{Float64}
    const score_covariance::Matrix{Float64}
    const beta_covariance::Matrix{Float64}
    const history::Vector{AIIteration}
    const diagnostics::Vector{FitDiagnostic}
    solver::Union{Nothing,AIREMLSolver}
    elapsed::Union{Nothing,Float64}
    cg_total::Union{Nothing,CGDiagnostics}
    status::Symbol
    loglikelihood::Union{Nothing,LogLikelihood}
end

function GREMLModel(phenotypes::Phenotypes, blocks::VarianceBlock...)
    isempty(blocks) && throw(ArgumentError("at least one random-effect block is required"))
    n = nobs(phenotypes)
    all_blocks = (blocks..., residual_block(n))
    all(b -> nobs(b) == n, all_blocks) ||
        throw(DimensionMismatch("every incidence must have one row per outcome"))
    allunique(reduce(vcat, [b.effects for b in all_blocks])) ||
        throw(ArgumentError("effect names must be unique across blocks"))
    q, p = sum(nparams, all_blocks), size(phenotypes.X, 2)
    workspace = REMLWorkspace(phenotypes, all_blocks)
    return GREMLModel(phenotypes, all_blocks, workspace, fill(NaN, q), fill(NaN, p), fill(NaN, q),
                      fill(NaN, q, q), fill(NaN, q, q), fill(NaN, p, p), AIIteration[], FitDiagnostic[],
                      nothing, nothing, nothing, :unfitted, nothing)
end

# The `BlockWorkspace` of every block, in block order.
block_workspaces(model::GREMLModel) = model.workspace.solver.operator.blocks

parameter_names(model::GREMLModel) = reduce(vcat, [parameter_names(b) for b in model.blocks])
start_parameters(model::GREMLModel) = reduce(vcat, [b.start for b in model.blocks])

"""Indices of variance (not covariance) parameters."""
function variance_indices(model::GREMLModel)
    indices = Int[]
    foreach_block(model.blocks) do b, offset
        for (j, (r, s)) in enumerate(b.pairs)
            r == s && push!(indices, offset + j)
        end
    end
    return indices
end

"""
Scale for the relative-step convergence criterion: `|θ_j|` for variances and
`sqrt(σ_rr σ_ss)` for covariances, so a covariance near zero is judged relative to its
variances rather than to itself.
"""
function criterion_scales!(scales, model::GREMLModel, theta)
    foreach_block(model.blocks) do b, offset
        for (j, (r, s)) in enumerate(b.pairs)
            scales[offset + j] = r == s ? abs(theta[offset + j]) :
                sqrt(abs(theta[offset + b.index[r, r]] * theta[offset + b.index[s, s]]))
        end
    end
    return scales
end

"""
    effect_covariances(model)

The fitted covariance matrix `Σ` of each block, as `effects => Σ` pairs.
"""
function effect_covariances(model::GREMLModel)
    out = Pair{Vector{Symbol}, Matrix{Float64}}[]
    foreach_block(model.blocks) do b, offset
        push!(out, copy(b.effects) => block_covariance(b, model.parameters, offset))
    end
    return out
end
