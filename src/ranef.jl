"""
    ranef(model) -> NamedTuple

Best linear unbiased predictions (BLUPs) of the random effects of a fitted model, at its
estimates. With `Py` the REML projection of the outcomes, the vector of effect `r` of a
block with covariance `Σ`, kernel `K` and incidences `Z_s` is

    û_r = sum_s Σ[r, s] K Z_s' P y,

the conditional expectation of `u_r` given `y`. The result has one vector per effect,
named by the effect (including `:residual`, the BLUP of the residuals `Σ_e P y`), so
`ranef(model).direct` is the direct genetic effect of every level of the kernel.

It works for any set of blocks, correlated effects, incidences and kernels, and needs no
CG solves: `P y` is left by the last evaluation of the fit, and the rest is one batched
kernel product per block. Fixed effects absorbed with `Phenotypes(y, X; absorb=W)` are
adjusted for. The model must have been fitted.
"""
function ranef(model::GREMLModel)
    require_fitted(model)
    Py = reshape(model.workspace.Py, :, 1)
    names, vectors = Symbol[], Vector{Vector{Float64}}()
    foreach_block(model.workspace.solver.operator.blocks) do b, offset
        levels = kernel_levels!(b, Py)
        for (r, effect) in enumerate(b.block.effects)
            push!(names, effect)
            push!(vectors, vec(copy(combine!(b, levels, r, model.parameters, offset, 1))))
        end
    end
    return NamedTuple{Tuple(names)}(Tuple(vectors))
end
