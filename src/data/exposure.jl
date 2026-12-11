function group_members(groups::AbstractVector)
    isempty(groups) && throw(ArgumentError("at least one group member is required"))
    members = Dict{eltype(groups), Vector{Int}}()
    for (i, group) in enumerate(groups)
        (ismissing(group) || isnothing(group) ||
         (group isa AbstractString && isempty(group)) ||
         (group isa AbstractFloat && !isfinite(group))) &&
            throw(ArgumentError("group IDs must not be missing or empty"))
        push!(get!(Vector{Int}, members, group), i)
    end
    return members
end

function GroupExposure(groups::AbstractVector; weights::Symbol)
    weights in (:sum, :mean) || throw(ArgumentError("weights must be :sum or :mean"))
    by_group = group_members(groups)
    members, offsets, weight = Int[], [1], Float64[]
    sizehint!(members, length(groups))
    for group in unique(groups)
        ids = by_group[group]
        append!(members, ids)
        push!(offsets, length(members) + 1)
        push!(weight, weights === :sum ? 1.0 : 1.0 / max(length(ids) - 1, 1))
    end
    return GroupExposure(members, offsets, weight, weights)
end

"""
    group_exposure(groups; weights)

Sparse social exposure `S` (n x n) in outcome order: `S[i, j]` is nonzero when `i != j`
share a group. `weights=:sum` gives 1; `weights=:mean` gives `1 / (group size - 1)`.
In a model, `GroupExposure(groups; weights)` applies the same exposure without storing it.
"""
group_exposure(groups::AbstractVector; weights::Symbol) =
    incidence_matrix(GroupExposure(groups; weights))

"""
    group_incidence(groups) -> (Z, levels)

Sparse 0/1 design `Z` (n x number of groups) for a group random effect, e.g.
`VarianceBlock(I, Z; effects=(:group,))`. Columns follow `levels`, in order of first appearance.
"""
function group_incidence(groups::AbstractVector)
    group_members(groups)
    levels = unique(groups)
    column = Dict(g => j for (j, g) in enumerate(levels))
    Z = sparse(1:length(groups), [column[g] for g in groups], 1.0, length(groups), length(levels))
    return Z, levels
end
