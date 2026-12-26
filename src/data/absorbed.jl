"""A column of `X` counts as absorbed when the design leaves less than this fraction of its norm."""
const ESTIMABLE_TOLERANCE = 1e-8

"""Dead-column tolerance of the rank-revealing factorization of the unit-diagonal `W'W`."""
const ABSORBED_RANK_TOLERANCE = 1e-10

"""The projector must be this accurate, relative to the vectors it is applied to."""
const ABSORBED_PROJECTION_TOLERANCE = 1e-9

"""
Projector for a design whose columns have disjoint rows (`W'W` is diagonal), such as the
dummy columns of one grouping factor: `M b` subtracts from every row its column's
weighted mean. The columns are scaled to unit norm; a row of zeros belongs to an extra
column with the value zero.
"""
struct DisjointProjector
    column::Vector{Int}
    value::Vector{Float64}
    columns::Int
end

function DisjointProjector(W::SparseMatrixCSC{Float64, Int})
    n, k = size(W)
    column, value = fill(k + 1, n), zeros(n)
    rows, entries = rowvals(W), nonzeros(W)
    for j in 1:k, t in nzrange(W, j)
        column[rows[t]], value[rows[t]] = j, entries[t]
    end
    return DisjointProjector(column, value, k)
end

"""
Projector for a general sparse design: `M b = b - W (W'W)⁻¹ W' b`, with `W` the
independent unit-norm columns and the sparse Cholesky factor of their `W'W`.
"""
struct SparseProjector{F}
    W::SparseMatrixCSC{Float64, Int}
    factor::F
end

coefficient_rows(p::DisjointProjector) = p.columns + 1
coefficient_rows(p::SparseProjector) = size(p.W, 2)

"""
    AbsorbedDesign(W)

Fixed effects that are adjusted for without being estimated: the columns of `W` (n x k,
usually sparse). Only the column space of `W` matters, so dependent columns (the dummy
columns of crossed factors, say) are allowed; `rank` is its dimension. A column that the
others reproduce to within 1e-9 of its norm counts as dependent; near-dependence short
of that is refused. The design is represented by the orthogonal projector
`M = I - W (W'W)⁻ W'`, which is built here once and does not depend on the variance
parameters. Zero columns are ignored.
"""
struct AbsorbedDesign{P}
    projector::P
    n::Int
    columns::Int
    rank::Int
end

nobs(a::AbsorbedDesign) = a.n
describe(a::AbsorbedDesign) = "$(a.columns) columns of rank $(a.rank)"

function AbsorbedDesign(W::AbstractMatrix{<:Real})
    S = dropzeros!(SparseMatrixCSC{Float64, Int}(sparse(W)))
    all(isfinite, nonzeros(S)) || throw(ArgumentError("the absorbed design must be finite"))
    n, k = size(S)
    norms = [norm(view(nonzeros(S), nzrange(S, j))) for j in 1:k]
    used = findall(>(0), norms)
    isempty(used) && throw(ArgumentError("the absorbed design has no nonzero column"))
    S = S[:, used] * Diagonal(inv.(norms[used]))
    per_row = zeros(Int, n)
    for i in rowvals(S)
        per_row[i] += 1
    end
    all(<=(1), per_row) && return AbsorbedDesign(DisjointProjector(S), n, k, length(used))

    # Independent columns from a rank-revealing QR of the k x k Gram matrix, which has the
    # dependencies of W; then the Cholesky factor of their own Gram matrix. Columns that
    # are nearly dependent make either step unreliable, which the final check detects.
    G = S' * S
    F = qr(G; tol=ABSORBED_RANK_TOLERANCE)
    keep = sort!(F.pcol[1:rank(F)])
    factor = cholesky(Symmetric(G[keep, keep]); check=false)
    projector = SparseProjector(S[:, keep], factor)
    issuccess(factor) && reliable_projector(projector, S, setdiff(1:size(S, 2), keep)) ||
        throw(ArgumentError("the rank of the absorbed design could not be determined reliably: " *
                            "some columns are nearly, but not exactly, linearly dependent " *
                            "(centre a continuous column that has a large level)"))
    return AbsorbedDesign(projector, n, k, length(keep))
end

"""
Whether the projector removes every dropped column of `S` (it lies in the span of the
kept ones) and is idempotent on a few random vectors (the kept columns are well enough
conditioned), both to `ABSORBED_PROJECTION_TOLERANCE`. The columns of `S` have unit norm.
"""
function reliable_projector(projector, S, dropped)
    for chunk in Iterators.partition(dropped, 64)
        columns = Matrix(S[:, chunk])
        project_out!(columns, projector, columns, zeros(coefficient_rows(projector), length(chunk)))
        all(c -> norm(view(columns, :, c)) <= ABSORBED_PROJECTION_TOLERANCE, axes(columns, 2)) || return false
    end
    B = randn(MersenneTwister(1), size(S, 1), 4)
    scratch = zeros(coefficient_rows(projector), 4)
    once = project_out!(similar(B), projector, B, scratch)
    twice = project_out!(similar(B), projector, once, scratch)
    return all(c -> norm(view(twice, :, c) .- view(once, :, c)) <= ABSORBED_PROJECTION_TOLERANCE * norm(view(B, :, c)),
               axes(B, 2))
end

"""
One model's use of an absorbed design: the design and the scratch for the coefficients
of the projection. A model creates its own, so models never share buffers.
"""
struct AbsorbWorkspace{P}
    design::AbsorbedDesign{P}
    coefficients::Scratch{Float64}
end

AbsorbWorkspace(design::AbsorbedDesign) =
    AbsorbWorkspace(design, Scratch{Float64}(coefficient_rows(design.projector)))
AbsorbWorkspace(::Nothing) = nothing

absorbed_design(ws::AbsorbWorkspace) = ws.design
absorbed_design(::Nothing) = nothing

"""`out = M B` for every column of `B`; `out` may be `B`."""
function project_out!(out::AbstractMatrix, ws::AbsorbWorkspace, B::AbstractMatrix)
    size(out) == size(B) && size(B, 1) == nobs(ws.design) ||
        throw(DimensionMismatch("absorbed design and operand sizes"))
    return project_out!(out, ws.design.projector, B, columns!(ws.coefficients, size(B, 2)))
end

# Without an absorbed design the projector is the identity.
project_out!(out::AbstractMatrix, ::Nothing, B::AbstractMatrix) = out === B ? out : copyto!(out, B)

function project_out!(out, p::DisjointProjector, B, coefficients)
    foreach_column(axes(B, 2)) do c
        disjoint_column!(view(out, :, c), view(B, :, c), view(coefficients, :, c), p.column, p.value)
    end
    return out
end

function disjoint_column!(out, b, coefficient, column, value)
    fill!(coefficient, 0)
    @inbounds for i in eachindex(b, column, value)
        coefficient[column[i]] += value[i] * b[i]
    end
    @inbounds for i in eachindex(out, b, column, value)
        out[i] = b[i] - value[i] * coefficient[column[i]]
    end
    return out
end

function project_out!(out, p::SparseProjector, B, coefficients)
    foreach_column(c -> mul!(view(coefficients, :, c), p.W', view(B, :, c)), axes(B, 2))
    solved = p.factor \ coefficients
    out === B || copyto!(out, B)
    foreach_column(c -> mul!(view(out, :, c), p.W, view(solved, :, c), -1.0, 1.0), axes(B, 2))
    return out
end

"""Whether the constant lies in the column space of the design."""
function contains_constant(design::AbsorbedDesign)
    constant = ones(nobs(design), 1)
    project_out!(constant, AbsorbWorkspace(design), constant)
    return norm(constant) <= ESTIMABLE_TOLERANCE * sqrt(nobs(design))
end

"""The `absorb` argument of `Phenotypes` as a design: a matrix is factorized, a design is reused."""
as_absorbed(::Nothing) = nothing
as_absorbed(design::AbsorbedDesign) = design
as_absorbed(W::AbstractMatrix{<:Real}) = AbsorbedDesign(W)
as_absorbed(other) =
    throw(ArgumentError("absorb must be an n x k matrix, got $(typeof(other)); " *
                        "group_incidence returns (Z, levels), so pass Z"))

"""
Every column of `X` must keep a coefficient of its own: `X` has full column rank, and
next to an absorbed design `M X` has. `X` must have fewer columns than rows.
"""
function check_estimable(X::Matrix{Float64}, design::Union{Nothing, AbsorbedDesign})
    p = size(X, 2)
    p == 0 && return nothing
    alone = isnothing(design)
    MX = alone ? copy(X) : project_out!(similar(X), AbsorbWorkspace(design), X)
    for j in 1:p
        remaining = norm(view(MX, :, j))
        remaining > ESTIMABLE_TOLERANCE * norm(view(X, :, j)) ||
            throw(ArgumentError(alone ? "column $j of X is zero; remove it from X" :
                "column $j of X lies in the column space of the absorbed design " *
                "(a constant does, when a grouping factor is absorbed), so it is already " *
                "adjusted for and has no coefficient of its own; remove it from X"))
        view(MX, :, j) ./= remaining
    end
    pivots = abs.(diag(qr!(MX, ColumnNorm()).R))
    minimum(pivots) > ESTIMABLE_TOLERANCE * maximum(pivots) ||
        throw(ArgumentError("the columns of X are linearly dependent" *
            (alone ? " (e.g. a constant together with a full set of dummy columns)" :
                     " given the absorbed design (e.g. a full set of dummy columns, whose sum " *
                     "is a constant)") * "; remove the redundant columns"))
    return nothing
end
