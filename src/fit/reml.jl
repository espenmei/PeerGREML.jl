"""
Buffers for REML score and average-information evaluation. With `P` the REML projection
`V⁻¹ - V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹`, `score_ai!` computes

    score_j = (y'P dV_j P y - tr(P dV_j)) / 2,   AI_ij = (dV_i P y)' P (dV_j P y) / 2,

with `tr(P dV_j)` from the trace probes. Each evaluation runs three batched CG solves
with `V`: the columns of `X`, then `[y probes]`, then the AI columns `dV_j P y`. It also
leaves the GLS estimate `beta` and its covariance `(X'V⁻¹X)⁻¹` at these parameters.

With an absorbed design `W`, every solve returns `P_W B` instead of `V⁻¹B`
(`P_W = V⁻¹ - V⁻¹W(W'V⁻¹W)⁻W'V⁻¹`, see `cg_solve!`), and

    P = P_W - P_W X (X'P_W X)⁻¹ X'P_W

is the REML projection of the design `[X W]`. Everything else is unchanged: `VinvX`
holds `P_W X`, and `beta` and `(X'P_W X)⁻¹` are the GLS estimate and covariance of the
coefficients of `X` in the model that also has the columns of `W`.
"""
struct REMLWorkspace{S<:SolverWorkspace, A<:Union{Nothing, AbsorbWorkspace}}
    solver::S
    absorbed::A
    VinvX::Matrix{Float64}
    gram::Matrix{Float64}
    coef::Scratch{Float64}
    beta::Vector{Float64}
    beta_covariance::Matrix{Float64}
    Py::Vector{Float64}
    derivatives::Matrix{Float64}
    ai_solutions::Matrix{Float64}
    traces::Vector{Float64}
    score::Vector{Float64}
    ai::Matrix{Float64}
end

function REMLWorkspace(phenotypes::Phenotypes, blocks::Tuple)
    n, p = size(phenotypes.X)
    theta = reduce(vcat, [b.start for b in blocks])
    q = length(theta)
    solver = SolverWorkspace(blocks, theta)
    size(solver.operator, 1) == n || throw(DimensionMismatch("covariance and outcome dimensions"))
    return REMLWorkspace(solver, AbsorbWorkspace(phenotypes.absorbed), zeros(n, p), zeros(p, p),
                         Scratch{Float64}(p), zeros(p), zeros(p, p),
                         zeros(n), zeros(n, q), zeros(n, q), zeros(q), zeros(q), zeros(q, q))
end

"""Solve `V⁻¹X` (batched) and factorize `X'V⁻¹X`. Without columns in `X` there is nothing to solve."""
function prepare_projection!(ws, X; cg...)
    size(X, 2) == 0 || cg_solve!(ws.VinvX, X, ws.solver; label="X", cg...)
    mul!(ws.gram, X', ws.VinvX)
    return cholesky!(Symmetric(ws.gram))
end

"""
`solved = V⁻¹B` (batched CG) and `out = P B`; returns the GLS coefficients `(X'V⁻¹X)⁻¹X'V⁻¹B`
(one column per right-hand side). `out` may be `solved`.
"""
function project!(out, solved, ws, X, factor, B; cg...)
    cg_solve!(solved, B, ws.solver; cg...)
    C = columns!(ws.coef, size(B, 2))
    mul!(C, X', solved)
    ldiv!(factor, C)
    out === solved || copyto!(out, solved)
    mul!(out, ws.VinvX, C, -1.0, 1.0)
    return C
end

function score_ai!(ws::REMLWorkspace, phenotypes::Phenotypes, theta, solves::ProbeSolves;
                   warm_start=false, options...)
    X = phenotypes.X
    size(solves.rhs, 1) == size(X, 1) || throw(DimensionMismatch("probes must have n rows"))
    absorbed_design(ws.absorbed) === phenotypes.absorbed ||
        throw(ArgumentError("the workspace was created for another absorbed design"))
    cg = (; options..., absorbed=ws.absorbed)
    update_covariance!(ws.solver, theta)
    blocks = ws.solver.operator.blocks
    !warm_start || keeps_solutions(solves) ||
        throw(ArgumentError("warm starts need ProbeSolves created with warm_start=true"))
    warm = warm_start && solves.initialized
    factor = prepare_projection!(ws, X; warm_start=warm, cg...)
    copyto!(ws.beta_covariance, inv(factor))
    C = project!(solves.projected, solves.solutions, ws, X, factor, solves.rhs;
                 warm_start=warm, label="y and $(nprobes(solves)) probes", cg...)
    ws.beta .= view(C, :, 1)
    ws.Py .= view(solves.projected, :, 1)

    fill!(ws.traces, 0)
    Z, PZ = view(solves.rhs, :, probe_columns(solves)), view(solves.projected, :, probe_columns(solves))
    foreach_block((b, offset) -> block_traces!(ws.traces, b, offset, Z, PZ), blocks)
    ws.traces ./= nprobes(solves)
    foreach_block((b, offset) -> block_derivatives!(ws.derivatives, b, offset, ws.Py), blocks)
    for j in axes(ws.derivatives, 2)
        ws.score[j] = 0.5 * (dot(ws.Py, view(ws.derivatives, :, j)) - ws.traces[j])
    end
    project!(ws.ai_solutions, ws.ai_solutions, ws, X, factor, ws.derivatives;
             label="AI columns", cg...)
    mul!(ws.ai, ws.derivatives', ws.ai_solutions)
    ws.ai .*= 0.5
    for j in axes(ws.ai, 2), i in 1:(j - 1)
        ws.ai[i, j] = ws.ai[j, i] = (ws.ai[i, j] + ws.ai[j, i]) / 2
    end
    solves.initialized = true
    return (; score=ws.score, ai=Symmetric(ws.ai), traces=ws.traces)
end

score_ai!(ws::REMLWorkspace, phenotypes::Phenotypes, theta, probes::AbstractMatrix; kwargs...) =
    score_ai!(ws, phenotypes, theta, ProbeSolves(phenotypes.y, probes); kwargs...)
