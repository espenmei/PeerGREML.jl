"""
    Kernel

Symmetric positive semidefinite relationship matrix `K` (m x m), used matrix-free.
A kernel implements

- `kernel_size(K)`: `m`
- `kernel_workspace(K)`: mutable scratch for one owner (one per variance block)
- `kernel_mul!(out, K, X, workspace)`: overwrite `out` with `K * X`, where the columns of
  the matrix `X` are right-hand sides (one CG solve each); `out` may be `X`
- `kernel_diagonal(K)`: `diag(K)`, used for the diagonal preconditioner
- optionally `describe(K)`: a one-line description for progress output and saved results

Kernels hold data only; buffers live in workspaces so models never share scratch. A fit
applies the kernel in place (`out === X`) to all effects of a variance block at once.
Vector arguments are handled as one-column matrices.
"""
abstract type Kernel end

kernel_mul!(out::AbstractVector, K::Kernel, x::AbstractVector, ws) =
    (kernel_mul!(reshape(out, :, 1), K, reshape(x, :, 1), ws); out)

describe(K::Kernel) = "$(nameof(typeof(K))) (levels=$(kernel_size(K)))"

"""
    IdentityKernel(m)

`K = I` of size `m`: independent levels, e.g. residuals or group environments.
"""
struct IdentityKernel <: Kernel
    m::Int
end

kernel_size(K::IdentityKernel) = K.m
kernel_workspace(::IdentityKernel) = nothing
kernel_mul!(out::AbstractMatrix, ::IdentityKernel, X::AbstractMatrix, _) = out === X ? out : copyto!(out, X)
kernel_diagonal(K::IdentityKernel) = ones(K.m)
describe(K::IdentityKernel) = "I (levels=$(K.m))"

has_device_workspace(::Any) = false

"""Markers unpacked at a time by the BLAS products of a packed `GenomicKernel`."""
const PANEL_MARKERS = 256

"""Default batch width from which a packed `GenomicKernel` multiplies with BLAS."""
const PANEL_COLUMNS = 16

"""
    GenomicKernel(W, genotyped, n; panel_columns=16)

Genomic relationship kernel over `n` levels (individuals),

    K = blockdiag(W W' / m, I),

where genotype row `k` of the centred and scaled genotype operator `W` (m markers)
belongs to level `genotyped[k]`. Levels without genotypes have unit variance and no
covariance. `W` is a standardized `SnpLinAlg{Float64}` or a dense `Matrix{Float64}`.
Each product streams the packed genotypes; see `DenseGenomicKernel` for the alternative
from a precomputed `GRM` when markers greatly outnumber genotyped individuals.

A packed product of fewer than `panel_columns` right-hand sides multiplies the packed
genotypes directly, on the Julia threads. A wider batch unpacks $PANEL_MARKERS markers
at a time and multiplies them with BLAS, which is faster for many columns, provided BLAS
has at least as many threads as Julia (`BLAS.set_num_threads(Threads.nthreads())`);
otherwise every batch uses the packed product. `panel_columns=typemax(Int)` always uses
the packed product and `panel_columns=1` always BLAS. Both give the same products up to
rounding.

The levels are the columns of the incidences that use the kernel. With incidence `I`
they are the observations, in outcome order. To include individuals without an
outcome (e.g. peers who exert social effects but are not analysed), let the levels
be all individuals and use an `n_obs x n` selection matrix for the direct effect
and an `n_obs x n` exposure matrix for the social effect.
"""
struct GenomicKernel{T<:AbstractMatrix{Float64}} <: Kernel
    W::T
    genotyped::Vector{Int}
    n::Int
    genomic_diagonal::Vector{Float64}
    panel_columns::Int

    function GenomicKernel(W::T, genotyped::AbstractVector{<:Integer}, n::Integer;
                           diagonal=nothing, panel_columns::Integer=PANEL_COLUMNS) where {T<:AbstractMatrix{Float64}}
        size(W, 1) == length(genotyped) || throw(DimensionMismatch("W rows must match genotyped IDs"))
        size(W, 2) > 0 || throw(ArgumentError("at least one marker is required"))
        panel_columns > 0 || throw(ArgumentError("panel_columns must be positive"))
        isempty(genotyped) &&
            throw(ArgumentError("a genomic kernel without genotyped individuals is the identity"))
        all(i -> 1 <= i <= n, genotyped) || throw(ArgumentError("genotyped IDs must be levels 1:n"))
        allunique(genotyped) || throw(ArgumentError("duplicate genotyped ID"))
        if W isa SnpLinAlg && !is_standardized(W)
            throw(ArgumentError("SnpLinAlg must use the additive model, center=true, scale=true, impute=true"))
        end
        d = isnothing(diagonal) ? genomic_diagonal(W) : Vector{Float64}(diagonal)
        length(d) == length(genotyped) || throw(DimensionMismatch("genomic diagonal length"))
        return new{T}(W, Vector{Int}(genotyped), Int(n), d, Int(panel_columns))
    end
end

# Whether packed genotypes are additive, centred, scaled and mean-imputed.
is_standardized(W::SnpLinAlg) = W.model == ADDITIVE_MODEL && W.center && W.scale && W.impute

kernel_size(K::GenomicKernel) = K.n
nmarkers(K::GenomicKernel) = size(K.W, 2)
describe(K::GenomicKernel) =
    "genomic (levels=$(K.n), genotyped=$(length(K.genotyped)), markers=$(nmarkers(K)), " *
    "genotypes=$(nameof(typeof(K.W))))"

"""
Scratch of a genomic kernel, by batch columns: selected and genetic values (genotype
rows), marker products of the packed product (markers), and one unpacked marker panel
with its products for the BLAS product.
"""
struct GenomicWorkspace{D}
    selected::Scratch{Float64}
    markers::Scratch{Float64}
    genetic::Scratch{Float64}
    panel::Scratch{Float64}
    panel_products::Scratch{Float64}
    device::D
end

genomic_device_workspace(::AbstractMatrix) = nothing
function kernel_workspace(K::GenomicKernel)
    ng, m = length(K.genotyped), nmarkers(K)
    return GenomicWorkspace(Scratch{Float64}(ng), Scratch{Float64}(m), Scratch{Float64}(ng),
                            Scratch{Float64}(ng), Scratch{Float64}(min(PANEL_MARKERS, m)),
                            genomic_device_workspace(K.W))
end
has_device_workspace(ws::GenomicWorkspace) = !isnothing(ws.device)

"""Standardized values of the packed genotype codes 0, 1 (missing: the mean), 2 and 3."""
standardized_values(μ, σinv) = (-μ * σinv, 0.0, (1 - μ) * σinv, (2 - μ) * σinv)

"""Columns `cols` of the standardized genotypes, as used by `SnpLinAlg` products."""
function standardized_block!(B, W::SnpLinAlg{Float64}, cols)
    Threads.@threads for jj in eachindex(cols)
        j = cols[jj]
        values = standardized_values(W.μ[j], W.σinv[j])
        @inbounds for i in axes(B, 1)
            B[i, jj] = values[Int(W.s[i, j]) + 1]
        end
    end
    return B
end

standardized_block!(B, W::AbstractMatrix{Float64}, cols) = copyto!(B, view(W, :, cols))

"""Return `W * (W' * X[genotyped, :])` (unscaled) in genotype-row order."""
function genomic_product!(K::GenomicKernel, X::AbstractMatrix, ws::GenomicWorkspace)
    w = size(X, 2)
    selected, genetic = columns!(ws.selected, w), columns!(ws.genetic, w)
    gather!(selected, X, K.genotyped)
    return genotype_gram!(genetic, K.W, selected, ws, K.panel_columns)
end

"""`genetic = W * (W' * selected)` for the columns of `selected`."""
function genotype_gram!(genetic, W::AbstractMatrix{Float64}, selected, ws, _)
    markers = columns!(ws.markers, size(selected, 2))
    mul!(markers, W', selected)
    return mul!(genetic, W, markers)
end

# BLAS only pays off for wide batches, and only when it is threaded like the packed product.
use_panels(width, panel_columns) =
    width >= panel_columns && BLAS.get_num_threads() >= Threads.nthreads()

function genotype_gram!(genetic, W::SnpLinAlg{Float64}, selected, ws, panel_columns)
    w = size(selected, 2)
    use_panels(w, panel_columns) && return panel_gram!(genetic, W, selected, ws)
    return packed_gram!(genetic, W, selected, ws)
end

"""Packed products on the Julia threads; the marker scratch has one column per right-hand side."""
function packed_gram!(genetic, W::SnpLinAlg{Float64}, selected, ws)
    w = size(selected, 2)
    markers = columns!(ws.markers, w)
    if w == 1
        # Single-vector kernels avoid the overhead of the batched ones.
        mul!(view(markers, :, 1), W', view(selected, :, 1))
        SnpArrays.mul_with_scratch!(view(genetic, :, 1), W, view(markers, :, 1), view(markers, :, 1))
    else
        mul!(markers, W', selected)
        mul!(genetic, W, markers)
    end
    return genetic
end

"""
BLAS products with one unpacked panel of standardized markers `B` at a time:
`genetic = sum over panels of B * (B' * selected)`. The panel is unpacked once for all
columns, so a variance block pays for it once for all its effects.
"""
function panel_gram!(genetic, W::SnpLinAlg{Float64}, selected, ws)
    m = size(W, 2)
    panel = columns!(ws.panel, min(PANEL_MARKERS, m))
    products = columns!(ws.panel_products, size(selected, 2))
    for start in 1:size(panel, 2):m
        cols = start:min(start + size(panel, 2) - 1, m)
        B, T = view(panel, :, 1:length(cols)), view(products, 1:length(cols), :)
        standardized_block!(B, W, cols)
        mul!(T, B', selected)
        mul!(genetic, B, T, 1.0, start == 1 ? 0.0 : 1.0)
    end
    return genetic
end

function kernel_mul!(out::AbstractMatrix, K::GenomicKernel, X::AbstractMatrix, ws)
    genetic = genomic_product!(K, X, ws)
    out === X || copyto!(out, X)
    return scatter!(out, genetic, K.genotyped, 1 / nmarkers(K))
end

"""
    DenseGenomicKernel(grm::GRM; level_ids)

Genomic relationship kernel over the levels `level_ids` from a precomputed `GRM`,

    K = blockdiag(G, I),

bound by ID without copying the matrix. Every individual of the GRM must be a level
(use `subset_grm` for an analysis of fewer individuals); levels that are not in the
GRM have unit variance and no covariance. The GRM is data: build it once with
`build_grm`, or read it with `load_grm`.

A product costs `genotyped²` operations instead of the `2 x genotyped x markers` of the
streaming `GenomicKernel`, and a batch of right-hand sides is one matrix-matrix product.
Worthwhile when markers greatly outnumber genotyped individuals and the matrix fits in
memory: `genotyped² x sizeof(eltype)` bytes, e.g. 28.8 GB (Float64) or 14.4 GB (Float32)
for 60,000 genotyped. Products always use Float64 arithmetic (Float32 storage only
rounds the matrix entries, about 6e-8 relative).
"""
struct DenseGenomicKernel{T<:Union{Float32, Float64}, M<:AbstractMatrix{T}} <: Kernel
    G::M
    genotyped::Vector{Int}
    n::Int
    genomic_diagonal::Vector{Float64}
end

function DenseGenomicKernel(grm::GRM; level_ids)
    levels = grm_ids(level_ids)
    rows = id_positions(grm.ids, levels)
    absent = findfirst(iszero, rows)
    isnothing(absent) ||
        throw(ArgumentError("GRM individual $(grm.ids[absent]) is missing from level_ids; " *
                            "use subset_grm to analyse fewer individuals"))
    return DenseGenomicKernel(grm.G, rows, length(levels), Float64.(diag(grm.G)))
end

kernel_size(K::DenseGenomicKernel) = K.n
describe(K::DenseGenomicKernel) =
    "dense genomic (levels=$(K.n), genotyped=$(length(K.genotyped)), " *
    "storage=$(eltype(K.G)), matrix=$(nameof(typeof(K.G))))"

function kernel_diagonal(K::Union{GenomicKernel, DenseGenomicKernel})
    d = ones(K.n)
    d[K.genotyped] .= K.genomic_diagonal
    return d
end

"""
Selected, genetic and (for Float32 storage) panel scratch. Arithmetic is always Float64:
a Float32 matrix is converted in panels of `DENSE_PANEL` columns on the fly, so Float32
storage halves memory without limiting the CG tolerance.
"""
struct DenseWorkspace{D}
    selected::Scratch{Float64}
    genetic::Scratch{Float64}
    panel::Scratch{Float64}
    device::D
end

const DENSE_PANEL = 1024

dense_device_workspace(::Matrix) = nothing
function kernel_workspace(K::DenseGenomicKernel)
    ng = length(K.genotyped)
    return DenseWorkspace(Scratch{Float64}(ng), Scratch{Float64}(ng), Scratch{Float64}(ng),
                          dense_device_workspace(K.G))
end
has_device_workspace(ws::DenseWorkspace) = !isnothing(ws.device)

"""Whether the CPU products of a kernel depend on the number of BLAS threads."""
multiplies_with_blas(::Kernel) = false
multiplies_with_blas(K::GenomicKernel{<:SnpLinAlg}) = K.panel_columns < typemax(Int)
multiplies_with_blas(::DenseGenomicKernel{<:Any, <:Matrix}) = true

dense_product!(genetic, G::Matrix{Float64}, selected, ws) = mul!(genetic, G, selected)

function dense_product!(genetic, G::Matrix{Float32}, selected, ws)
    fill!(genetic, 0)
    for first in 1:DENSE_PANEL:size(G, 2)
        cols = first:min(first + DENSE_PANEL - 1, size(G, 2))
        panel = columns!(ws.panel, length(cols))
        foreach_column(eachindex(cols)) do jj
            j = cols[jj]
            @inbounds @simd for i in axes(G, 1)
                panel[i, jj] = G[i, j]
            end
        end
        mul!(genetic, panel, view(selected, cols, :), 1.0, 1.0)
    end
    return genetic
end

function kernel_mul!(out::AbstractMatrix, K::DenseGenomicKernel, X::AbstractMatrix, ws)
    selected, genetic = columns!(ws.selected, size(X, 2)), columns!(ws.genetic, size(X, 2))
    gather!(selected, X, K.genotyped)
    dense_product!(genetic, K.G, selected, ws)
    out === X || copyto!(out, X)
    return scatter!(out, genetic, K.genotyped, 1.0)
end

"""
    relationship(K::Kernel, x)

Allocate and return `K * x`. Intended for checks and small examples.
"""
function relationship(K::Kernel, x::AbstractVecOrMat)
    size(x, 1) == kernel_size(K) || throw(DimensionMismatch("relationship vector length"))
    return kernel_mul!(zeros(size(x)), K, x, kernel_workspace(K))
end

function genomic_diagonal(W::SnpLinAlg{Float64})
    all(mu -> isfinite(mu) && 0 < mu < 2, W.μ) ||
        throw(ArgumentError("filter monomorphic or entirely missing markers before fitting"))
    n, m = size(W)
    # Each task sums its own block of markers into its own vector.
    parts = map(Iterators.partition(1:m, cld(m, Threads.nthreads()))) do cols
        Threads.@spawn marker_squares(W, cols)
    end
    diagonal = zeros(n)
    for part in parts
        diagonal .+= fetch(part)::Vector{Float64}
    end
    return diagonal ./ m
end

"""Row sums of the squared standardized genotypes of the markers `cols`."""
function marker_squares(W::SnpLinAlg{Float64}, cols)
    sums = zeros(size(W, 1))
    for j in cols
        squares = abs2.(standardized_values(W.μ[j], W.σinv[j]))
        @inbounds for i in eachindex(sums)
            sums[i] += squares[Int(W.s[i, j]) + 1]
        end
    end
    return sums
end

function genomic_diagonal(W::AbstractMatrix{Float64})
    all(isfinite, W) || throw(ArgumentError("genotypes must be finite"))
    return vec(sum(abs2, W; dims=2)) ./ size(W, 2)
end
