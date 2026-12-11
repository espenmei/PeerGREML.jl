# Log-Cholesky parameterization used by AI-REML. Each block covariance is Σ_b = L_b L_b'
# with L_b lower triangular. The working parameters φ sit in the same positions as the
# natural parameters θ (variances first, then covariances): pair (r, r) holds log L[r, r]
# and pair (r, s), r < s, holds L[s, r]. Every finite φ gives a positive-definite Σ_b.

"""Lower-triangular Cholesky factor of one block from the working parameters."""
function cholesky_factor(b::VarianceBlock, phi, offset)
    k = neffects(b)
    L = zeros(k, k)
    for (j, (r, s)) in enumerate(b.pairs)
        if r == s
            L[r, r] = exp(phi[offset + j])
        else
            L[s, r] = phi[offset + j]
        end
    end
    return L
end

"""Natural parameters (variances and covariances) from working parameters."""
function natural_parameters!(theta, model::GREMLModel, phi)
    foreach_block(model.blocks) do b, offset
        L = cholesky_factor(b, phi, offset)
        Σ = L * L'
        for (j, (r, s)) in enumerate(b.pairs)
            theta[offset + j] = Σ[r, s]
        end
    end
    return theta
end

"""Write the working parameters of one block from its Cholesky factor `L`."""
function working_parameters!(phi, b::VarianceBlock, offset, L)
    for (j, (r, s)) in enumerate(b.pairs)
        phi[offset + j] = r == s ? log(L[r, r]) : L[s, r]
    end
    return phi
end

"""
Working parameters from natural parameters. Each block covariance must be positive
semidefinite; a singular one (e.g. a boundary estimate used as `start=:current`) has its
eigenvalues floored at 1e-8 times the largest so the factor exists.
"""
function cholesky_parameters(model::GREMLModel, theta)
    length(theta) == length(model.parameters) && all(isfinite, theta) ||
        throw(ArgumentError("invalid starting covariance parameters"))
    phi = similar(theta, Float64)
    foreach_block(model.blocks) do b, offset
        Σ = Symmetric(block_covariance(b, theta, offset))
        F = cholesky(Σ; check=false)
        if !issuccess(F)
            E = eigen(Σ)
            top = maximum(abs, E.values)
            minimum(E.values) >= -sqrt(eps()) * top ||
                throw(ArgumentError("starting covariance matrix for $(b.effects) is not positive semidefinite"))
            floor = 1e-8 * max(top, 1e-8)
            F = cholesky(Symmetric(E.vectors * Diagonal(max.(E.values, floor)) * E.vectors'))
        end
        working_parameters!(phi, b, offset, F.L)
    end
    return phi
end

"""Working parameters for positive-definite natural parameters, or `nothing`."""
function exact_cholesky_parameters(model::GREMLModel, theta)
    phi = similar(theta, Float64)
    ok = true
    foreach_block(model.blocks) do b, offset
        F = cholesky(Symmetric(block_covariance(b, theta, offset)); check=false)
        ok &= issuccess(F)
        issuccess(F) && working_parameters!(phi, b, offset, F.L)
    end
    return ok && all(isfinite, phi) ? phi : nothing
end

"""
Feasible step towards the AI target `θ + step * Δθ`, with each `log L_rr` within
`MAX_LOG_STEP` of its current value; every result gives positive-definite block
covariances. Returns the coordinates held at a bound.

- Positive-definite target: its exact Cholesky factor, with each `log L_rr` clamped to
  its bound. Within the bounds this is the plain AI step in the natural parameters;
  otherwise every capped variance moves at full speed towards the target.
- Otherwise (the step crosses the boundary): the working parameters closest to the
  target in the AI metric, `(θ(φ') - target)' AI (θ(φ') - target)`, found by a small
  projected Gauss-Newton search (`q x q`, no CG solves).
"""
function projected_step!(next, model::GREMLModel, phi, target, ai, log_diagonal; maxiter=200)
    q = length(phi)
    lower, upper = fill(-Inf, q), fill(Inf, q)
    for i in log_diagonal
        lower[i], upper[i] = phi[i] - MAX_LOG_STEP, phi[i] + MAX_LOG_STEP
    end
    exact = exact_cholesky_parameters(model, target)
    if !isnothing(exact)
        next .= clamp.(exact, lower, upper)
        return [next[i] != exact[i] for i in 1:q]
    end
    theta, residual, J = zeros(q), zeros(q), zeros(q, q)
    function objective(φ)
        natural_parameters!(theta, model, φ)
        residual .= theta .- target
        return dot(residual, ai, residual)
    end
    # Start from the better of the current point and the clamped linearized step.
    copyto!(next, phi)
    value = objective(next)
    cholesky_jacobian!(J, model, phi)
    trial = clamp.(phi .+ J \ (target .- natural_parameters!(zeros(q), model, phi)), lower, upper)
    trial_value = all(isfinite, trial) ? objective(trial) : Inf
    trial_value < value && (copyto!(next, trial); value = trial_value)
    for _ in 1:maxiter
        objective(next)
        cholesky_jacobian!(J, model, next)
        gradient = J' * (ai * residual)
        H = J' * ai * J
        held = [(next[i] <= lower[i] && gradient[i] > 0) || (next[i] >= upper[i] && gradient[i] < 0)
                for i in 1:q]
        free = findall(!, held)
        isempty(free) && break
        Hf = Symmetric(H[free, free]) + (1e-10 * maximum(diag(H)[free]) + eps()) * I
        direction = zeros(q)
        direction[free] = -(Hf \ gradient[free])
        t, improved = 1.0, false
        while t > 1e-12
            trial .= clamp.(next .+ t .* direction, lower, upper)
            trial_value = objective(trial)
            if trial_value < value
                improved = true
                break
            end
            t /= 2
        end
        improved || break
        decrease = value - trial_value
        copyto!(next, trial)
        value = trial_value
        decrease <= 1e-12 * value + 1e-300 && break
    end
    return [next[i] <= lower[i] || next[i] >= upper[i] for i in 1:q]
end

"""
`J[p, q] = dθ_p / dφ_q` (block diagonal). With `dΣ[a,c]/dL[i,j] = δ_ai L[c,j] + δ_ci L[a,j]`,
times `L[i,i]` for the log-diagonal entries.
"""
function cholesky_jacobian!(J, model::GREMLModel, phi)
    fill!(J, 0)
    foreach_block(model.blocks) do b, offset
        L = cholesky_factor(b, phi, offset)
        for (q, (j, i)) in enumerate(b.pairs), (p, (a, c)) in enumerate(b.pairs)
            d = (a == i ? L[c, j] : 0.0) + (c == i ? L[a, j] : 0.0)
            J[offset + p, offset + q] = i == j ? d * L[i, i] : d
        end
    end
    return J
end
