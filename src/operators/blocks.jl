"""
    VarianceBlock(kernel, incidences...; effects, start=nothing)

`k` correlated random effects that share one kernel `K`:

    [u_1; ...; u_k] ~ N(0, Σ ⊗ K),    contribution to y:  Z_1 u_1 + ... + Z_k u_k,

so the block adds `sum_{r,s} Σ[r,s] * Z_r K Z_s'` to `V`. The kernel is any `Kernel`, or
`I` for independent levels (e.g. a group environment, `VarianceBlock(I, Z; effects=(:group,))`),
in which case the number of levels is taken from the incidences. Each incidence is an
`Incidence` (e.g. a `GroupExposure`), a matrix (e.g. a social exposure `S`), or `I`.

Parameters are the variances `Σ[r,r]` in effect order, followed by the covariances
`Σ[r,s]` (`r < s`) in the order (1,2), (1,3), (2,3), .... For the social model
`VarianceBlock(K, I, S; effects=(:direct, :social))` this is
`[σ2_direct, σ2_social, σ_direct_social]`. `start` is a parameter vector or a `k x k`
matrix; by default the first variance is 0.5, the others 0.25, and covariances 0.

A block is a model specification only. Every model creates its own scratch for it, so
one block may be used in several models.
"""
struct VarianceBlock{K<:Kernel, Z<:Tuple{Vararg{Incidence}}}
    kernel::K
    incidences::Z
    effects::Vector{Symbol}
    start::Vector{Float64}
    pairs::Vector{Tuple{Int,Int}}
    index::Matrix{Int}
end

function parameter_pairs(k)
    pairs = [(r, r) for r in 1:k]
    for s in 2:k, r in 1:(s - 1)
        push!(pairs, (r, s))
    end
    return pairs
end

function VarianceBlock(kernel::Kernel, incidences...; effects, start=nothing)
    k = length(incidences)
    k > 0 || throw(ArgumentError("a variance block needs at least one incidence"))
    m = kernel_size(kernel)
    incs = map(Z -> incidence(Z, m), incidences)
    names = collect(Symbol, effects)
    length(names) == k || throw(ArgumentError("one effect name per incidence is required"))
    allunique(names) || throw(ArgumentError("effect names must be unique"))
    n = nobs(first(incs))
    all(Z -> nlevels(Z) == m, incs) ||
        throw(DimensionMismatch("incidence columns must match the kernel size"))
    all(Z -> nobs(Z) == n, incs) ||
        throw(DimensionMismatch("all incidences must have the same number of rows"))
    pairs = parameter_pairs(k)
    index = zeros(Int, k, k)
    for (j, (r, s)) in enumerate(pairs)
        index[r, s] = index[s, r] = j
    end
    start_vector = if isnothing(start)
        [r == s ? (r == 1 ? 0.5 : 0.25) : 0.0 for (r, s) in pairs]
    elseif start isa AbstractMatrix
        size(start) == (k, k) || throw(DimensionMismatch("start matrix must be k x k"))
        start ≈ start' || throw(ArgumentError("start matrix must be symmetric"))
        [Float64(start[r, s]) for (r, s) in pairs]
    else
        length(start) == length(pairs) || throw(DimensionMismatch("one start value per parameter"))
        Float64[start...]
    end
    return VarianceBlock(kernel, incs, names, start_vector, pairs, index)
end

"""
    residual_block(n; effect=:residual, start=0.5)

Independent residuals: `K = I`, `Z = I`, one variance parameter. Added by `GREMLModel`.
"""
residual_block(n::Integer; effect=:residual, start=0.5) =
    VarianceBlock(IdentityKernel(n), IdentityIncidence(n); effects=(effect,), start=[start])

function VarianceBlock(kernel::UniformScaling, incidences...; kwargs...)
    isone(kernel.λ) || throw(ArgumentError("a scaled identity kernel is not supported; the scale is a variance parameter"))
    levels = [nlevels_of(Z) for Z in incidences if !(Z isa UniformScaling)]
    isempty(levels) &&
        throw(ArgumentError("with kernel I, at least one incidence must be a matrix to fix the number of levels"))
    return VarianceBlock(IdentityKernel(first(levels)), incidences...; kwargs...)
end

nlevels_of(Z::Incidence) = nlevels(Z)
nlevels_of(Z::AbstractMatrix) = size(Z, 2)

nobs(b::VarianceBlock) = nobs(first(b.incidences))
nparams(b::VarianceBlock) = length(b.pairs)
neffects(b::VarianceBlock) = length(b.effects)

parameter_names(b::VarianceBlock) =
    [r == s ? "$(b.effects[r])_variance" : "$(b.effects[r])_$(b.effects[s])_covariance"
     for (r, s) in b.pairs]

"""The `k x k` covariance matrix of `k` effects from their parameters, which start after `offset`."""
function covariance_matrix(theta, k, offset=0)
    Σ = Matrix{Float64}(undef, k, k)
    for (j, (r, s)) in enumerate(parameter_pairs(k))
        Σ[r, s] = Σ[s, r] = theta[offset + j]
    end
    return Σ
end

block_covariance(b::VarianceBlock, theta, offset) = covariance_matrix(theta, neffects(b), offset)

# Type-stable access to the r-th incidence of a heterogeneous tuple.
@inline with_incidence(f, incs::Tuple, r) =
    r == 1 ? f(first(incs)) : with_incidence(f, Base.tail(incs), r - 1)
with_incidence(f, ::Tuple{}, r) = throw(BoundsError())

incidence_mul_add!(out, incs, r, u, alpha) = with_incidence(Z -> mul_add!(out, Z, u, alpha), incs, r)
incidence_tmul!(buf, incs, r, x) = with_incidence(Z -> tmul!(buf, Z, x), incs, r)

# Diagonal preconditioner contribution of each parameter, using diag(K) in place of K:
# diag(Z_r D Z_s') = (Z_r .* Z_s) * diag(K), doubled for covariances (both orderings).
# For any positive-definite Σ the weighted sum is nonnegative.
function preconditioner_diagonals(b::VarianceBlock)
    out = zeros(nobs(b), nparams(b))
    diagonal = kernel_diagonal(b.kernel)
    for (j, (r, s)) in enumerate(b.pairs)
        column = view(out, :, j)
        pair_diagonal!(column, b.incidences[r], b.incidences[s], diagonal)
        r == s || (column .*= 2)
    end
    return out
end

"""
    BlockWorkspace(block)

One variance block in one model: the block, its preconditioner diagonals and all the
scratch its products need. A model creates one per block, so models never share buffers.
All operations take matrices whose columns are right-hand sides.
"""
struct BlockWorkspace{B<:VarianceBlock, WS}
    block::B
    diagonals::Matrix{Float64}
    workspace::WS
    kernel_levels::Scratch{Float64}  # [K Z_1' X  ...  K Z_k' X], the effects side by side
    combined::Scratch{Float64}       # sum_s Σ[r, s] K Z_s' X, or Z_r' P X for the traces
end

function BlockWorkspace(b::VarianceBlock)
    m = kernel_size(b.kernel)
    return BlockWorkspace(b, preconditioner_diagonals(b), kernel_workspace(b.kernel),
                          Scratch{Float64}(m), Scratch{Float64}(m))
end

const ResidualLikeBlock = BlockWorkspace{<:VarianceBlock{IdentityKernel, Tuple{IdentityIncidence}}}

nobs(b::BlockWorkspace) = nobs(b.block)
nparams(b::BlockWorkspace) = nparams(b.block)

"""Columns of effect `s` in a matrix that holds `width` columns for every effect."""
effect_columns(width, s) = ((s - 1) * width + 1):(s * width)

"""
`[K Z_1' X  ...  K Z_k' X]`: every effect's levels side by side, multiplied by the kernel
in place and in one batch, so the genotypes are passed once for all effects. These are
the only kernel products of a covariance product, trace or derivative.
"""
function kernel_levels!(b::BlockWorkspace, X::AbstractMatrix)
    levels = incidence_levels!(b, X)
    kernel_mul!(levels, b.block.kernel, levels, b.workspace)
    return levels
end

"""
`[Z_1' X  ...  Z_k' X]`: the incidence-transposed levels of every effect, side by side,
without the kernel multiply. Used to backsolve marker effects (`t_r = Σ_s Σ[r,s] Z_s' X`,
then `W' t_r / m`), where applying the kernel would undo the backsolve.
"""
function incidence_levels!(b::BlockWorkspace, X::AbstractMatrix)
    block, w = b.block, size(X, 2)
    levels = columns!(b.kernel_levels, neffects(block) * w)
    for s in 1:neffects(block)
        incidence_tmul!(view(levels, :, effect_columns(w, s)), block.incidences, s, X)
    end
    return levels
end

function combine!(b::BlockWorkspace, levels, r, theta, offset, w)
    block = b.block
    out = columns!(b.combined, w)
    fill!(out, 0)
    for s in 1:neffects(block)
        axpy!(theta[offset + block.index[r, s]], view(levels, :, effect_columns(w, s)), out)
    end
    return out
end

"""out += (block contribution to V) * X, with one batched kernel product."""
function block_mul_add!(out::AbstractMatrix, b::BlockWorkspace, X::AbstractMatrix, theta, offset)
    block, w = b.block, size(X, 2)
    levels = kernel_levels!(b, X)
    if neffects(block) == 1
        incidence_mul_add!(out, block.incidences, 1, levels, theta[offset + 1])
    else
        for r in 1:neffects(block)
            incidence_mul_add!(out, block.incidences, r, combine!(b, levels, r, theta, offset, w), 1.0)
        end
    end
    return out
end

function block_mul_add!(out::AbstractMatrix, ::ResidualLikeBlock, X::AbstractMatrix, theta, offset)
    out .+= theta[offset + 1] .* X
    return out
end

"""
Hutchinson terms `z_c' P dV_j z_c` of every probe column `c` of `Z`, given `PZ`, added to
`traces[c, offset + j]`. Every ordered effect pair `(r, s)` adds the column products of
`Z_r' P Z` and `K Z_s' Z` to the parameter of the pair, which gives a covariance both of
its terms. The probes are kept apart: their mean estimates `tr(P dV_j)` and their spread
its Monte Carlo error.
"""
function block_traces!(traces::AbstractMatrix, b::BlockWorkspace, offset, Z::AbstractMatrix, PZ::AbstractMatrix)
    block, w = b.block, size(Z, 2)
    levels = kernel_levels!(b, Z)
    projected = columns!(b.combined, w)
    for r in 1:neffects(block)
        incidence_tmul!(projected, block.incidences, r, PZ)
        for s in 1:neffects(block)
            add_column_dots!(view(traces, :, offset + block.index[r, s]), projected,
                             view(levels, :, effect_columns(w, s)))
        end
    end
    return traces
end

function block_traces!(traces::AbstractMatrix, ::ResidualLikeBlock, offset, Z::AbstractMatrix, PZ::AbstractMatrix)
    add_column_dots!(view(traces, :, offset + 1), PZ, Z)
    return traces
end

"""`out[c] += A[:, c]' B[:, c]` for every column."""
function add_column_dots!(out, A, B)
    for c in axes(A, 2)
        out[c] += dot(view(A, :, c), view(B, :, c))
    end
    return out
end

"""Columns `offset + j` of `D` become `dV_j * x` for this block's parameters."""
function block_derivatives!(D, b::BlockWorkspace, offset, x::AbstractVector)
    block = b.block
    levels = kernel_levels!(b, reshape(x, :, 1))
    for (j, (r, s)) in enumerate(block.pairs)
        column = view(D, :, offset + j)
        fill!(column, 0)
        incidence_mul_add!(column, block.incidences, r, view(levels, :, s), 1.0)
        r == s || incidence_mul_add!(column, block.incidences, s, view(levels, :, r), 1.0)
    end
    return D
end

function block_derivatives!(D, ::ResidualLikeBlock, offset, x::AbstractVector)
    copyto!(view(D, :, offset + 1), x)
    return D
end
