"""
Buffers for REML score and average-information evaluation. With `P` the REML projection
`V⁻¹ - V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹`, `score_ai!` computes

    score_j = (y'P dV_j P y - tr(P dV_j)) / 2,   AI_ij = (dV_i P y)' P (dV_j P y) / 2,

with `tr(P dV_j)` the mean over the trace probes of `z'P dV_j z`. The covariance of that
mean, from the spread of the probes, is left in `trace_covariance`.

Each evaluation runs two batched CG solves with `V`: `[y probes X]`, then the AI columns
`dV_j P y`. The columns of `X` ride in the first batch, where one more column costs far
less than a batch of its own. It also leaves the GLS estimate `beta` and its covariance
`(X'V⁻¹X)⁻¹` at these parameters.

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
    trace_covariance::Matrix{Float64}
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
                         zeros(n), zeros(n, q), zeros(n, q), zeros(q), zeros(q, q), zeros(q), zeros(q, q))
end

"""Keep `V⁻¹X` from the solved columns of `X` and factorize `X'V⁻¹X`."""
function fixed_projection!(ws, X, solved)
    copyto!(ws.VinvX, solved)
    mul!(ws.gram, X', ws.VinvX)
    return cholesky!(Symmetric(ws.gram))
end

"""
`B = V⁻¹B` becomes `P B`, in place; returns the GLS coefficients `(X'V⁻¹X)⁻¹X'V⁻¹B` (one
column per right-hand side).
"""
function remove_fixed!(B, ws, X, factor)
    C = columns!(ws.coef, size(B, 2))
    mul!(C, X', B)
    ldiv!(factor, C)
    mul!(B, ws.VinvX, C, -1.0, 1.0)
    return C
end

"""
The trace estimates (the mean of every column of `probe_traces`, one row per probe) and
the covariance of those means: the sample covariance of the probes divided by their
number. One probe has no spread to estimate it from; the covariance is then zero.
"""
function trace_moments!(traces, covariance, probe_traces)
    w = size(probe_traces, 1)
    traces .= vec(sum(probe_traces; dims=1)) ./ w
    centred = probe_traces .- traces'
    w > 1 ? mul!(covariance, centred', centred, 1 / (w * (w - 1)), false) : fill!(covariance, 0)
    return traces
end

"""The last AI column is derived only when its parameter is at least this fraction of the largest."""
const DERIVED_COLUMN_FRACTION = 1e-3

"""
`ai_solutions = P [dV_1 Py ... dV_q Py]`. `V` is linear in the parameters, `V = Σ_j θ_j dV_j`,
and `P V P = P`, so the columns satisfy `Σ_j θ_j P dV_j Py = Py`: the last one (the
residual variance in a model) follows from the others and `Py` without a solve. A narrow
batch is costly per column, so this matters most with few parameters. All columns are
solved when the last parameter is too small to divide by.
"""
function project_derivatives!(ws, X, factor, theta; cg...)
    q = size(ws.derivatives, 2)
    derived = q > 1 && theta[q] >= DERIVED_COLUMN_FRACTION * maximum(abs, theta)
    solved = derived ? q - 1 : q
    S = view(ws.ai_solutions, :, 1:solved)
    cg_solve!(S, view(ws.derivatives, :, 1:solved), ws.solver; label="AI columns", cg...)
    remove_fixed!(S, ws, X, factor)
    if derived
        last = view(ws.ai_solutions, :, q)
        copyto!(last, ws.Py)
        for j in 1:solved
            axpy!(-theta[j], view(S, :, j), last)
        end
        last ./= theta[q]
    end
    return ws.ai_solutions
end

function score_ai!(ws::REMLWorkspace, phenotypes::Phenotypes, theta, solves::ProbeSolves;
                   warm_start=false, options...)
    X = phenotypes.X
    size(solves.rhs, 1) == size(X, 1) || throw(DimensionMismatch("probes must have n rows"))
    length(fixed_columns(solves)) == size(X, 2) ||
        throw(DimensionMismatch("the probe solves were created for another fixed-effect design"))
    absorbed_design(ws.absorbed) === phenotypes.absorbed ||
        throw(ArgumentError("the workspace was created for another absorbed design"))
    cg = (; options..., absorbed=ws.absorbed)
    update_covariance!(ws.solver, theta)
    blocks = ws.solver.operator.blocks
    !warm_start || keeps_solutions(solves) ||
        throw(ArgumentError("warm starts need ProbeSolves created with warm_start=true"))
    label = (size(X, 2) > 0 ? "X, " : "") * "y and $(nprobes(solves)) probes"
    cg_solve!(solves.solutions, solves.rhs, ws.solver;
              warm_start=warm_start && solves.initialized, label, cg...)
    factor = fixed_projection!(ws, X, view(solves.solutions, :, fixed_columns(solves)))
    copyto!(ws.beta_covariance, inv(factor))
    projected = view(solves.projected, :, outcome_columns(solves))
    keeps_solutions(solves) && copyto!(projected, view(solves.solutions, :, outcome_columns(solves)))
    C = remove_fixed!(projected, ws, X, factor)
    ws.beta .= view(C, :, 1)
    ws.Py .= view(solves.projected, :, 1)

    Z, PZ = view(solves.rhs, :, probe_columns(solves)), view(solves.projected, :, probe_columns(solves))
    probe_traces = zeros(nprobes(solves), length(ws.traces))
    foreach_block((b, offset) -> block_traces!(probe_traces, b, offset, Z, PZ), blocks)
    trace_moments!(ws.traces, ws.trace_covariance, probe_traces)
    foreach_block((b, offset) -> block_derivatives!(ws.derivatives, b, offset, ws.Py), blocks)
    for j in axes(ws.derivatives, 2)
        ws.score[j] = 0.5 * (dot(ws.Py, view(ws.derivatives, :, j)) - ws.traces[j])
    end
    project_derivatives!(ws, X, factor, theta; cg...)
    mul!(ws.ai, ws.derivatives', ws.ai_solutions)
    ws.ai .*= 0.5
    for j in axes(ws.ai, 2), i in 1:(j - 1)
        ws.ai[i, j] = ws.ai[j, i] = (ws.ai[i, j] + ws.ai[j, i]) / 2
    end
    solves.initialized = true
    return (; score=ws.score, ai=Symmetric(ws.ai), traces=ws.traces, trace_covariance=ws.trace_covariance)
end

score_ai!(ws::REMLWorkspace, phenotypes::Phenotypes, theta, probes::AbstractMatrix; kwargs...) =
    score_ai!(ws, phenotypes, theta, ProbeSolves(phenotypes, probes); kwargs...)
