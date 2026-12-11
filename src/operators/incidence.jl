"""
    Incidence

Maps the `m` levels of a random effect to the `n` observations: the effect contributes
`Z * u` to the outcome. Implement `nobs(Z)`, `nlevels(Z)`, `tmul!(buf, Z, x)` (overwrite
`buf` with `Z' * x`), `mul_add!(out, Z, u, alpha)` (`out += alpha * Z * u`) and
`incidence_matrix(Z)` (used once, for preconditioner diagonals). `x` and `u` are vectors
or matrices whose columns are right-hand sides; `buf` and `out` never alias them.
"""
abstract type Incidence end

describe(Z::Incidence) = string(nameof(typeof(Z)))

"""
    IdentityIncidence(n)

One level per observation (`Z = I`), e.g. the direct genetic effect.
"""
struct IdentityIncidence <: Incidence
    n::Int
end

"""
    MatrixIncidence(Z)

General sparse or dense `n x m` incidence, e.g. a social exposure matrix `S` or a group
design. Sparse inputs are stored as `SparseMatrixCSC{Float64,Int}`; their products with
several right-hand sides run one column per Julia thread.
"""
struct MatrixIncidence{M<:AbstractMatrix{Float64}} <: Incidence
    Z::M

    function MatrixIncidence(Z::AbstractMatrix{<:Real})
        stored = Z isa AbstractSparseMatrix ? SparseMatrixCSC{Float64,Int}(Z) : Matrix{Float64}(Z)
        values = stored isa SparseMatrixCSC ? nonzeros(stored) : stored
        all(isfinite, values) || throw(ArgumentError("incidence values must be finite"))
        return new{typeof(stored)}(stored)
    end
end

const SparseIncidence = MatrixIncidence{SparseMatrixCSC{Float64,Int}}

"""
    GroupExposure(groups; weights)

Social exposure of every observation to the other members of its group, as an incidence
over the observations: `S[i, j] = weight` when `i != j` share a group, and 0 otherwise.
`weights=:sum` gives 1 (the outcome receives the sum of the peers' effects) and
`weights=:mean` gives `1 / (group size - 1)` (their mean). `groups` holds one group ID per
observation, in outcome order.

Products go through the group totals, `S u = weight * (total of the group - u)`, so they
cost one pass over the observations for each right-hand side whatever the group sizes,
and the matrix is never stored. `sparse(S)` (or `group_exposure`) returns the same
exposure as a sparse matrix, e.g. for simulating outcomes. Use a sparse matrix directly
for any other exposure, such as peers without outcomes or unequal weights within a group.
"""
struct GroupExposure <: Incidence
    members::Vector{Int}     # observations, ordered by group and increasing within a group
    offsets::Vector{Int}     # group g is members[offsets[g]:(offsets[g + 1] - 1)]
    weight::Vector{Float64}  # exposure of a member to each other member, by group
    weights::Symbol
end

incidence(Z::Incidence, n) = Z
incidence(Z::AbstractMatrix, n) = MatrixIncidence(Z)
function incidence(J::UniformScaling, n)
    isone(J.λ) || throw(ArgumentError("a scaled identity incidence is not supported; pass a matrix"))
    return IdentityIncidence(n)
end

nobs(Z::IdentityIncidence) = Z.n
nlevels(Z::IdentityIncidence) = Z.n
nobs(Z::MatrixIncidence) = size(Z.Z, 1)
nlevels(Z::MatrixIncidence) = size(Z.Z, 2)
nobs(Z::GroupExposure) = length(Z.members)
nlevels(Z::GroupExposure) = length(Z.members)

describe(::IdentityIncidence) = "I"
describe(Z::SparseIncidence) = "sparse $(size(Z.Z, 1))x$(size(Z.Z, 2)), nnz=$(nnz(Z.Z))"
describe(Z::MatrixIncidence) = "dense $(size(Z.Z, 1))x$(size(Z.Z, 2))"
describe(Z::GroupExposure) =
    "group exposure ($(length(Z.members)) observations in $(length(Z.weight)) groups, weights=$(Z.weights))"

tmul!(buf, ::IdentityIncidence, x) = copyto!(buf, x)
tmul!(buf, Z::MatrixIncidence, x) = mul!(buf, transpose(Z.Z), x)

function mul_add!(out, ::IdentityIncidence, u, alpha)
    out .+= alpha .* u
    return out
end
mul_add!(out, Z::MatrixIncidence, u, alpha) = mul!(out, Z.Z, u, alpha, true)

# Sparse products are not threaded by SparseArrays; the right-hand sides are independent.
function tmul!(buf::AbstractMatrix, Z::SparseIncidence, X::AbstractMatrix)
    foreach_column(c -> mul!(view(buf, :, c), transpose(Z.Z), view(X, :, c)), axes(X, 2))
    return buf
end

function mul_add!(out::AbstractMatrix, Z::SparseIncidence, U::AbstractMatrix, alpha)
    foreach_column(c -> mul!(view(out, :, c), Z.Z, view(U, :, c), alpha, true), axes(U, 2))
    return out
end

function mul_add!(out, Z::GroupExposure, U, alpha)
    foreach_column(axes(U, 2)) do c
        @inbounds for g in eachindex(Z.weight)
            range = Z.offsets[g]:(Z.offsets[g + 1] - 1)
            total = 0.0
            for k in range
                total += U[Z.members[k], c]
            end
            scale = alpha * Z.weight[g]
            for k in range
                i = Z.members[k]
                out[i, c] += scale * (total - U[i, c])
            end
        end
    end
    return out
end

# A group exposure is symmetric: every pair of members has the group's weight.
tmul!(buf, Z::GroupExposure, x) = mul_add!(fill!(buf, 0), Z, x, 1.0)

incidence_matrix(Z::IdentityIncidence) = sparse(1.0I, Z.n, Z.n)
incidence_matrix(Z::MatrixIncidence) = Z.Z

function incidence_matrix(Z::GroupExposure)
    n = length(Z.members)
    group = Vector{Int}(undef, n)
    for g in eachindex(Z.weight), k in Z.offsets[g]:(Z.offsets[g + 1] - 1)
        group[Z.members[k]] = g
    end
    sizes = diff(Z.offsets)
    colptr, rowval = Vector{Int}(undef, n + 1), Vector{Int}(undef, sum(s -> s * (s - 1), sizes))
    nzval = Vector{Float64}(undef, length(rowval))
    k = 1
    for j in 1:n
        colptr[j] = k
        g = group[j]
        for position in Z.offsets[g]:(Z.offsets[g + 1] - 1)
            i = Z.members[position]
            i == j && continue
            rowval[k], nzval[k] = i, Z.weight[g]
            k += 1
        end
    end
    colptr[end] = k
    return SparseMatrixCSC(n, n, colptr, rowval, nzval)
end

SparseArrays.sparse(Z::GroupExposure) = incidence_matrix(Z)

"""
`out = diag(Z_r D Z_s')` for the diagonal matrix `D = Diagonal(d)`: the contribution of
an effect pair to the diagonal preconditioner, with `diag(K)` in place of `K`.
"""
pair_diagonal!(out, Zr::Incidence, Zs::Incidence, d) =
    mul!(out, incidence_matrix(Zr) .* incidence_matrix(Zs), d)
pair_diagonal!(out, ::IdentityIncidence, ::IdentityIncidence, d) = copyto!(out, d)
# A group exposure has a zero diagonal, and its entrywise square is a group exposure.
pair_diagonal!(out, ::IdentityIncidence, ::GroupExposure, d) = fill!(out, 0)
pair_diagonal!(out, ::GroupExposure, ::IdentityIncidence, d) = fill!(out, 0)
function pair_diagonal!(out, Zr::GroupExposure, Zs::GroupExposure, d)
    Zr === Zs || return mul!(out, incidence_matrix(Zr) .* incidence_matrix(Zs), d)
    squared = GroupExposure(Zr.members, Zr.offsets, abs2.(Zr.weight), Zr.weights)
    return mul_add!(fill!(out, 0), squared, d, 1.0)
end
