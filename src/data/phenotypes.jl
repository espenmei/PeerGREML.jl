"""
    Phenotypes(y, X=ones(length(y), 1); absorb=nothing, names=nothing)

Outcomes `y` and a full-column-rank fixed-effect design `X`, one row per observation.
All random-effect incidences and kernels are indexed in this row order. A zero column or
linearly dependent columns in `X` are refused. `names` labels the columns of `X` in
results and displays (by default `X[1]`, `X[2]`, ..., and `intercept` for the default
`X`).

`absorb=W` adds the columns of `W` (n x k, usually sparse) as fixed effects that are
adjusted for but not estimated: the REML score, the information matrix, the variance
components and the coefficients of `X` are those of the model with the design `[X W]`,
without solving for the columns of `W`. `group_incidence(groups)` builds `W` for a
grouping factor, and several factors go side by side, `hcat(Z1, Z2)`. Only the column
space of `W` matters, so it may have dependent columns.

`X` then holds the covariates whose coefficients are wanted, and none of them may lie in
the column space of `W`. In particular a constant does when a grouping factor is
absorbed: it is already adjusted for and must be left out of `X`. The default `X` is
therefore the constant, unless the absorbed design contains it; then `X` has no columns.
"""
struct Phenotypes
    y::Vector{Float64}
    X::Matrix{Float64}
    absorbed::Union{Nothing, AbsorbedDesign}
    names::Vector{String}

    function Phenotypes(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real}; absorb=nothing, names=nothing)
        size(X, 1) == length(y) || throw(DimensionMismatch("X must have one row per outcome"))
        all(isfinite, y) && all(isfinite, X) || throw(ArgumentError("inputs must be finite"))
        design = Matrix{Float64}(X)
        absorbed = as_absorbed(absorb)
        if isnothing(absorbed)
            size(X, 2) > 0 || throw(ArgumentError("at least one fixed-effect column is required"))
        else
            nobs(absorbed) == length(y) ||
                throw(DimensionMismatch("the absorbed design must have one row per outcome"))
        end
        size(X, 2) + (isnothing(absorbed) ? 0 : absorbed.rank) < length(y) ||
            throw(ArgumentError("the fixed effects leave no residual degrees of freedom"))
        check_estimable(design, absorbed)
        labels = isnothing(names) ? ["X[$i]" for i in axes(X, 2)] : collect(String, names)
        length(labels) == size(X, 2) && allunique(labels) ||
            throw(ArgumentError("names must contain one unique name per column of X"))
        return new(Vector{Float64}(y), design, absorbed, labels)
    end
end

function Phenotypes(y::AbstractVector{<:Real}; absorb=nothing)
    n = length(y)
    design = as_absorbed(absorb)
    isnothing(design) && return Phenotypes(y, ones(n, 1); names=["intercept"])
    contains_constant(design) && return Phenotypes(y, zeros(n, 0); absorb=design)
    return Phenotypes(y, ones(n, 1); absorb=design, names=["intercept"])
end

nobs(p::Phenotypes) = length(p.y)
