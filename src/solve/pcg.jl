"""
Covariance operator, diagonal preconditioner and CG scratch for batched solves: the
residuals, search directions and covariance products of the active columns. The scratch
grows to the largest batch width used.
"""
struct SolverWorkspace{O<:CovarianceOperator}
    operator::O
    preconditioner::Diagonal{Float64, Vector{Float64}}
    inverse_diagonal::Vector{Float64}
    r::Scratch{Float64}
    p::Scratch{Float64}
    q::Scratch{Float64}
end

function SolverWorkspace(blocks::Tuple, theta)
    op = CovarianceOperator(blocks, theta)
    n = size(op, 1)
    workspace = SolverWorkspace(op, Diagonal(zeros(n)), zeros(n), (Scratch{Float64}(n) for _ in 1:3)...)
    return update_covariance!(workspace, theta)
end

"""
Set the covariance parameters and refresh the diagonal preconditioner
`sum_j theta_j * diag_j`. Parameter feasibility (positive-definite Σ per block) is the
caller's responsibility; only a finite, positive preconditioner is required here.
"""
function update_covariance!(workspace::SolverWorkspace, theta)
    op = workspace.operator
    length(theta) == length(op.theta) || throw(DimensionMismatch("covariance parameters"))
    all(isfinite, theta) || throw(ArgumentError("covariance parameters must be finite"))
    op.theta .= theta
    diagonal = workspace.preconditioner.diag
    fill!(diagonal, 0)
    foreach_block(op.blocks) do b, offset
        mul!(diagonal, b.diagonals, view(op.theta, (offset + 1):(offset + nparams(b))), true, true)
    end
    all(w -> isfinite(w) && w > 0, diagonal) ||
        throw(ArgumentError("nonpositive or nonfinite covariance diagonal"))
    workspace.inverse_diagonal .= inv.(diagonal)
    return workspace
end

"""
One preconditioned CG step of a single right-hand side, given `q = V p`:

    x += α p,   r -= α q,   p = M⁻¹ r + β p,    α = r'M⁻¹r / p'q,   β = (new r'M⁻¹r) / (old r'M⁻¹r),

in two passes over the vectors. Returns `p'q`, the new `r'M⁻¹r` and the new `r'r`.
Nothing is updated when `p'q` is not positive: `V` is then not positive definite.
"""
function cg_column!(x, r, p, q, dinv, rz, rr)
    pq = 0.0
    @inbounds @simd for k in eachindex(p, q)
        pq += p[k] * q[k]
    end
    pq > 0 || return pq, rz, rr
    alpha = rz / pq
    rz_new, rr_new = 0.0, 0.0
    @inbounds @simd for k in eachindex(x, r, p, q, dinv)
        x[k] += alpha * p[k]
        residual = r[k] - alpha * q[k]
        r[k] = residual
        rz_new += residual * residual * dinv[k]
        rr_new += residual * residual
    end
    beta = rz_new / rz
    @inbounds @simd for k in eachindex(r, p, dinv)
        p[k] = r[k] * dinv[k] + beta * p[k]
    end
    return pq, rz_new, rr_new
end

"""First direction `p = M⁻¹ r` of one right-hand side; returns `r'M⁻¹r` and `r'r`."""
function cg_start_column!(p, r, dinv)
    rz, rr = 0.0, 0.0
    @inbounds @simd for k in eachindex(p, r, dinv)
        direction = r[k] * dinv[k]
        p[k] = direction
        rz += r[k] * direction
        rr += r[k] * r[k]
    end
    return rz, rr
end

# The active columns are independent: column i updates only its own vectors and slots.
function cg_step!(X, R, P, Q, dinv, active, curvature, rz, rr)
    foreach_column(axes(Q, 2)) do i
        curvature[i], rz[i], rr[i] = cg_column!(view(X, :, active[i]), view(R, :, i), view(P, :, i),
                                                view(Q, :, i), dinv, rz[i], rr[i])
    end
    return nothing
end

"""A right-hand side counts as removed by the absorbed design below this fraction of its norm."""
const ABSORBED_ZERO_TOLERANCE = 1e-10

# CG with an absorbed design `W` solves `V x + W λ = M b, W'x = 0`, whose solution is
# `P_W b` with `P_W = V⁻¹ - V⁻¹W(W'V⁻¹W)⁻W'V⁻¹`. It is CG for `M V M` with the
# preconditioner `M D⁻¹ M` on the complement of the column space of `W`, where both are
# positive definite: `x`, `r` and `p` stay in that space, `r = M (b - V x)`.

"""
`out = M B`, applied twice. One application leaves a rounding residue of the part of `B`
in the column space of `W`, relative to `norm(b)` rather than `norm(M b)`; a right-hand
side that lies mostly in that space (a covariate or outcome with a large level) could
then not reach its tolerance. Residuals are formed from this, never from `B`.
"""
projected_rhs!(out, absorbed, B) = project_out!(project_out!(out, absorbed, B), absorbed, out)

"""`z = D⁻¹ r` for one column."""
function scaled_residual!(z, r, dinv)
    @inbounds @simd for k in eachindex(z, r, dinv)
        z[k] = r[k] * dinv[k]
    end
    return z
end

"""`r'z` and `r'r` for one column."""
function residual_products(r, z)
    rz, rr = 0.0, 0.0
    @inbounds @simd for k in eachindex(r, z)
        rz += r[k] * z[k]
        rr += r[k] * r[k]
    end
    return rz, rr
end

"""First directions `P = M D⁻¹ R` of the active columns, with their `r'z` and `r'r`."""
function absorbed_start!(P, R, dinv, rz, rr, absorbed)
    foreach_column(i -> scaled_residual!(view(P, :, i), view(R, :, i), dinv), axes(R, 2))
    project_out!(P, absorbed, P)
    foreach_column(axes(R, 2)) do i
        rz[i], rr[i] = residual_products(view(R, :, i), view(P, :, i))
    end
    return nothing
end

"""
`x += α p` and `r -= α q` of one column, given `q = M V p`; `q` is overwritten with
`D⁻¹ r`. Returns `p'q` and the new `r'r`. Nothing is updated when `p'q` is not positive.
"""
function absorbed_update!(x, r, p, q, dinv, rz, rr)
    pq = 0.0
    @inbounds @simd for k in eachindex(p, q)
        pq += p[k] * q[k]
    end
    pq > 0 || return pq, rr
    alpha = rz / pq
    rr_new = 0.0
    @inbounds @simd for k in eachindex(x, r, p, q, dinv)
        x[k] += alpha * p[k]
        residual = r[k] - alpha * q[k]
        r[k] = residual
        q[k] = residual * dinv[k]
        rr_new += residual * residual
    end
    return pq, rr_new
end

"""`p = z + β p` of one column, given `z = M D⁻¹ r`; returns the new `r'z`."""
function absorbed_direction!(p, r, z, rz)
    rz_new = 0.0
    @inbounds @simd for k in eachindex(r, z)
        rz_new += r[k] * z[k]
    end
    beta = rz_new / rz
    @inbounds @simd for k in eachindex(p, z)
        p[k] = z[k] + beta * p[k]
    end
    return rz_new
end

# One step of the active columns with an absorbed design, given `Q = V P`. `Q` is the
# only extra operand: it holds `M V P`, then `D⁻¹ R`, then `M D⁻¹ R`.
function absorbed_step!(X, R, P, Q, dinv, active, curvature, rz, rr, absorbed)
    project_out!(Q, absorbed, Q)
    foreach_column(axes(Q, 2)) do i
        curvature[i], rr[i] = absorbed_update!(view(X, :, active[i]), view(R, :, i), view(P, :, i),
                                               view(Q, :, i), dinv, rz[i], rr[i])
    end
    all(i -> curvature[i] > 0, axes(Q, 2)) || return nothing
    project_out!(Q, absorbed, Q)
    foreach_column(axes(Q, 2)) do i
        rz[i] = absorbed_direction!(view(P, :, i), view(R, :, i), view(Q, :, i), rz[i])
    end
    return nothing
end

"""
    cg_solve!(X, B, workspace; reltol=1e-9, maxiter=2000, warm_start=false, label="",
              on_solve=nothing, on_cg=nothing, absorbed=nothing)

Solve `V X = B` for every column of `B` by preconditioned CG. The columns share each
covariance product (one batched pass over the genotypes) but keep their own CG
recursions, updated on the Julia threads; a column leaves the batch once its recursive
residual is at most `reltol * norm(b)`. Every column must then also pass the
true-residual check `norm(b - V x) <= reltol * norm(b)`, otherwise an error is thrown.
A search direction with nonpositive curvature (`V` is not positive definite, e.g. with a
kernel that is not positive semidefinite) stops the solve at once with an error. With
`warm_start` the current `X` is the initial guess. `on_solve(iterations, residual)` is
called once per column after success, and `on_cg(event)` receives `:start`, `:progress`
(every 100 CG iterations or 10 seconds) and `:finished` events. Vectors are solved as one
column.

With `absorbed` (the `AbsorbWorkspace` of a design `W`, with projector `M`), the solution
is `X = P_W B`, `P_W = V⁻¹ - V⁻¹W(W'V⁻¹W)⁻W'V⁻¹`: CG runs in the complement of the
column space of `W`, on `M V M` with the preconditioner `M D⁻¹ M`, so `W'X = 0`. The
residuals are then `M (b - V x)` and are judged relative to `norm(M b)`; a right-hand
side that `M` removes has the solution zero. The cost per iteration is the covariance
product and two applications of `M`, whatever the number of columns of `W`.
"""
function cg_solve!(X::AbstractMatrix, B::AbstractMatrix, ws::SolverWorkspace;
                   reltol=1e-9, maxiter=2000, warm_start=false, label="",
                   on_solve=nothing, on_cg=nothing, absorbed=nothing)
    reltol > 0 && maxiter > 0 || throw(ArgumentError("invalid CG settings"))
    n, w = size(B)
    size(X) == (n, w) && n == size(ws.operator, 1) || throw(DimensionMismatch("CG array size"))
    Base.mightalias(X, B) && throw(ArgumentError("CG solution must not alias the right-hand side"))
    op, dinv = ws.operator, ws.inverse_diagonal
    started = time_ns()
    report(stage; kwargs...) = isnothing(on_cg) ||
        on_cg((; stage, label, columns=w, warm_start, elapsed=(time_ns() - started) / 1e9, kwargs...))
    report(:start; active=w, iterations=0, residual=NaN, converged=false)

    bnorm = [norm(view(B, :, c)) for c in 1:w]
    rhs = B
    if !isnothing(absorbed)
        rhs = projected_rhs!(columns!(ws.q, w), absorbed, B)
        for c in 1:w
            projected = norm(view(rhs, :, c))
            bnorm[c] = projected > ABSORBED_ZERO_TOLERANCE * bnorm[c] ? projected : 0.0
        end
    end
    warm_start || fill!(X, 0)
    iterations, done = zeros(Int, w), falses(w)
    active = Int[]
    for c in 1:w
        if iszero(bnorm[c])
            fill!(view(X, :, c), 0)
            done[c] = true
        else
            push!(active, c)
        end
    end
    # Residuals and directions of the active columns are kept contiguous, since they are
    # the operands of the batched products; the solutions stay in place in `X`.
    na = length(active)
    R, P = columns!(ws.r, na), columns!(ws.p, na)
    # With an absorbed design `rhs` is in `ws.q`, so it is copied before that is reused.
    for (i, c) in enumerate(active)
        copyto!(view(R, :, i), view(rhs, :, c))
    end
    if warm_start && na > 0
        isnothing(absorbed) || project_out!(X, absorbed, X)
        VX = columns!(ws.q, w)
        mul!(VX, op, X)
        for (i, c) in enumerate(active)
            view(R, :, i) .-= view(VX, :, c)
        end
        isnothing(absorbed) || project_out!(R, absorbed, R)
    end
    curvature, rz, rr = ones(na), zeros(na), zeros(na)
    if isnothing(absorbed)
        foreach_column(1:length(active)) do i
            rz[i], rr[i] = cg_start_column!(view(P, :, i), view(R, :, i), dinv)
        end
    else
        absorbed_start!(P, R, dinv, rz, rr, absorbed)
    end

    it, last_report = 0, started
    while true
        # Retire converged columns by moving the last active column into their slot.
        worst, i = 0.0, 1
        while i <= na
            relative = sqrt(rr[i]) / bnorm[active[i]]
            if relative <= reltol
                done[active[i]], iterations[active[i]] = true, it
                if i != na
                    copyto!(view(R, :, i), view(R, :, na))
                    copyto!(view(P, :, i), view(P, :, na))
                    rz[i], rr[i], active[i] = rz[na], rr[na], active[na]
                end
                na -= 1
            else
                worst = max(worst, relative)
                i += 1
            end
        end
        if !isnothing(on_cg) && it > 0
            now = time_ns()
            if it == 1 || it % 100 == 0 || now - last_report >= 10_000_000_000
                report(:progress; active=na, iterations=it, residual=worst, converged=false)
                last_report = now
            end
        end
        (na == 0 || it == maxiter) && break
        it += 1
        Q = columns!(ws.q, na)
        mul!(Q, op, view(P, :, 1:na))
        if isnothing(absorbed)
            cg_step!(X, R, P, Q, dinv, active, curvature, rz, rr)
        else
            absorbed_step!(X, R, P, Q, dinv, active, curvature, rz, rr, absorbed)
        end
        flat = findfirst(i -> !(curvature[i] > 0), 1:na)
        isnothing(flat) || error("CG stopped at iteration $it: the covariance is not positive " *
            "definite, or not finite, along a search direction (p'Vp = $(curvature[flat])). " *
            "Check that every kernel is positive semidefinite, e.g. an imported relationship matrix")
    end
    for i in 1:na
        iterations[active[i]] = it
    end

    # A recursive residual can drift from the true one; require both to pass.
    Rt = columns!(ws.q, w)
    if isnothing(absorbed)
        mul!(Rt, op, X)
        Rt .= B .- Rt
    else
        project_out!(X, absorbed, X)
        mul!(Rt, op, X)
        Rt .= projected_rhs!(columns!(ws.r, w), absorbed, B) .- Rt
        project_out!(Rt, absorbed, Rt)
    end
    residuals = [iszero(bnorm[c]) ? 0.0 : norm(view(Rt, :, c)) / bnorm[c] for c in 1:w]
    converged = done .& (residuals .<= reltol)
    report(:finished; active=count(!, converged), iterations=maximum(iterations; init=0),
           min_iterations=isempty(iterations) ? 0 : minimum(iterations),
           residual=maximum(residuals; init=0.0), converged=all(converged))
    all(converged) || error("CG did not converge within $maxiter iterations for " *
        "$(count(!, converged)) of $w right-hand sides (max true relative residual " *
        "$(maximum(residuals)))")
    if !isnothing(on_solve)
        for c in 1:w
            on_solve(iterations[c], residuals[c])
        end
    end
    return X
end

cg_solve!(x::AbstractVector, b::AbstractVector, ws::SolverWorkspace; kwargs...) =
    (cg_solve!(reshape(x, :, 1), reshape(b, :, 1), ws; kwargs...); x)

cg_solve(B::AbstractVecOrMat, workspace::SolverWorkspace; kwargs...) =
    cg_solve!(zeros(size(B)), B, workspace; kwargs...)
