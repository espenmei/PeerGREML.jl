"""
    CovarianceOperator(blocks, theta)

Matrix-free `V = sum over blocks of sum_{r,s} Σ_b[r,s] Z_r K_b Z_s'`. `theta` is the
concatenation of the block parameter vectors, in block order. `V` is never formed;
`mul!(out, op, X)` applies it to the columns of `X` in one batched pass. The operator
owns one `BlockWorkspace` per `VarianceBlock`.
"""
struct CovarianceOperator{B<:Tuple}
    blocks::B
    theta::Vector{Float64}
    n::Int
end

function CovarianceOperator(blocks::Tuple{VarianceBlock, Vararg{VarianceBlock}}, theta)
    n = nobs(first(blocks))
    all(b -> nobs(b) == n, blocks) || throw(DimensionMismatch("variance block dimensions"))
    length(theta) == sum(nparams, blocks) || throw(DimensionMismatch("one value per parameter"))
    return CovarianceOperator(map(BlockWorkspace, blocks), Float64[theta...], n)
end

Base.size(op::CovarianceOperator) = (op.n, op.n)
Base.size(op::CovarianceOperator, i::Int) = size(op)[i]
Base.eltype(::CovarianceOperator) = Float64

# Calls f(block, offset), where offset is the index before the block's first parameter.
foreach_block(f, blocks::Tuple) = foreach_block(f, blocks, 0)
foreach_block(f, ::Tuple{}, offset) = nothing
@inline function foreach_block(f, blocks::Tuple, offset)
    f(first(blocks), offset)
    return foreach_block(f, Base.tail(blocks), offset + nparams(first(blocks)))
end

function LinearAlgebra.mul!(out::AbstractMatrix, op::CovarianceOperator, X::AbstractMatrix)
    size(X) == size(out) && size(X, 1) == size(op, 1) ||
        throw(DimensionMismatch("covariance operand size"))
    out !== X && Base.mightalias(out, X) &&
        throw(ArgumentError("partially overlapping arrays are not supported"))
    input = out === X ? copy(X) : X
    fill!(out, 0)
    foreach_block((b, offset) -> block_mul_add!(out, b, input, op.theta, offset), op.blocks)
    return out
end

function LinearAlgebra.mul!(out::AbstractVector, op::CovarianceOperator, x::AbstractVector)
    length(x) == length(out) == size(op, 1) || throw(DimensionMismatch("covariance vector length"))
    out !== x && Base.mightalias(out, x) &&
        throw(ArgumentError("partially overlapping vectors are not supported"))
    mul!(reshape(out, :, 1), op, reshape(out === x ? copy(x) : x, :, 1))
    return out
end
