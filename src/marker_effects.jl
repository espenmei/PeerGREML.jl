"""
    marker_effects(model) -> NamedTuple
    marker_effects(model, markers; verify=true) -> NamedTuple

BLUPs of the SNP (marker) effects of every genomic-kernel effect of a fitted model: the
ridge-regression solution equivalent to the genetic values `ranef` returns. With the kernel
`K = W W' / m`, the genetic value of effect `r` is `û_r = K t_r`, `t_r = Σ_s Σ[r,s] Z_s' Py`,
and the marker effects are the backsolve

    â_r = (1/m) W' t_r,

so that `W â_r = û_r` on the genotyped individuals and `W_new â_r` predicts new ones
(`genomic_values`). The result has one length-`m` vector per effect, named by the effect,
like `ranef`. It reuses `P y` from the last evaluation; no CG solves.

A streamed `GenomicKernel` carries its genotypes, so `marker_effects(model)` suffices. A
`DenseGenomicKernel` was fitted from a precomputed GRM and no longer has the markers: pass
them as `markers` (the standardized genotype operator the GRM was built from, in the GRM's
individual/row order). Unless `verify=false`, `markers` is checked to reproduce the GRM
(`W W'/m ≈ G`), which rejects a wrong marker set, standardization, normalization or row
order.

These are shrunken BLUP effects on the standardized-genotype scale (divide by each marker's
standard deviation for a per-allele effect), not association (GWAS) effects. Only genotyped
individuals contribute; identity-kernel blocks (residual, group) have no marker effects and
are skipped. The model must have been fitted.
"""
function marker_effects(model::GREMLModel; verify=true)
    require_fitted(model)
    return backsolve_markers(model, nothing, verify)
end

function marker_effects(model::GREMLModel, markers::AbstractMatrix; verify=true)
    require_fitted(model)
    return backsolve_markers(model, markers, verify)
end

function backsolve_markers(model::GREMLModel, supplied, verify)
    Py = reshape(model.workspace.Py, :, 1)
    names, vectors = Symbol[], Vector{Vector{Float64}}()
    foreach_block(model.workspace.solver.operator.blocks) do b, offset
        W = block_markers(b.block.kernel, supplied, verify)
        isnothing(W) && return
        levels = incidence_levels!(b, Py)
        genotyped, m = b.block.kernel.genotyped, size(W, 2)
        for (r, effect) in enumerate(b.block.effects)
            t = vec(combine!(b, levels, r, model.parameters, offset, 1))
            push!(names, effect)
            push!(vectors, (W' * t[genotyped]) ./ m)
        end
    end
    isempty(names) &&
        throw(ArgumentError("the model has no genomic-kernel block, so there are no marker effects"))
    return NamedTuple{Tuple(names)}(Tuple(vectors))
end

# The markers to backsolve each block with, or `nothing` to skip it.
block_markers(K::GenomicKernel, supplied, verify) = K.W
block_markers(::Kernel, supplied, verify) = nothing
function block_markers(K::DenseGenomicKernel, supplied, verify)
    isnothing(supplied) && throw(ArgumentError(
        "a block was fitted with a precomputed GRM (DenseGenomicKernel), which does not keep " *
        "the markers; pass the ones it was built from: marker_effects(model, W)"))
    size(supplied, 1) == length(K.genotyped) ||
        throw(DimensionMismatch("markers must have one row per GRM individual ($(length(K.genotyped)))"))
    check_marker_standardization(supplied)
    verify && verify_markers(K, supplied)
    return supplied
end

function check_marker_standardization(W)
    W isa SnpLinAlg || return nothing
    (W.model == ADDITIVE_MODEL && W.center && W.scale && W.impute) ||
        throw(ArgumentError("SnpLinAlg markers must use the additive model with center=true, scale=true, impute=true"))
    return nothing
end

"""Check that `W W'/m` reproduces the dense kernel's GRM, on a few random probes."""
function verify_markers(K::DenseGenomicKernel, W)
    g, m = length(K.genotyped), size(W, 2)
    rng = MersenneTwister(1)
    worst = 0.0
    for _ in 1:3
        v = randn(rng, g)
        exact = K.G * v                 # the GRM the model was fitted with
        approx = (W * (W' * v)) ./ m    # W W' v / m
        worst = max(worst, norm(exact .- approx) / max(norm(exact), eps()))
    end
    worst <= 1e-5 || throw(ArgumentError(
        "the supplied markers do not reproduce the GRM the model was fitted with " *
        "(relative mismatch $worst): they must be the same markers, with the same " *
        "standardization and /m normalization, in the GRM's individual (row) order"))
    return nothing
end

"""
    genomic_values(effects, W_new) -> Vector

Predicted genetic values `W_new * effects` for individuals whose standardized genotypes are
the rows of `W_new`, from marker effects `effects` (one per column of `W_new`) returned by
`marker_effects`. `W_new` must use the **same markers and the same standardization** (the
training allele means and scales), or the prediction is not on the fitted scale.
"""
function genomic_values(effects::AbstractVector, W_new::AbstractMatrix)
    size(W_new, 2) == length(effects) ||
        throw(DimensionMismatch("W_new must have one column per marker effect ($(length(effects)))"))
    return W_new * effects
end
