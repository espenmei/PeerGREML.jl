"""
    GRM(G; ids, metadata=Dict())

A genomic relationship matrix as data: `G[i, j]` relates individuals `ids[i]` and
`ids[j]`, independent of any model. Build one with `build_grm`, read one with `load_grm`,
or wrap an external symmetric Float32/Float64 matrix that is already on the relationship
(not kinship) scale. A fit uses it through `DenseGenomicKernel(grm; level_ids)`.
`G` is not copied: treat it and `ids` as read-only. No PSD factorization is performed.
"""
struct GRM{T<:Union{Float32,Float64}}
    G::Matrix{T}
    ids::Vector{String}
    metadata::Dict{String,String}

    function GRM(G::Matrix{T}; ids, metadata=Dict{String,String}()) where {T<:Union{Float32,Float64}}
        names = grm_ids(ids)
        size(G) == (length(names), length(names)) ||
            throw(DimensionMismatch("one ID per row and column of G is required"))
        symmetric_and_finite(G) && all(i -> G[i,i] >= 0, axes(G, 1)) ||
            throw(ArgumentError("G must be finite and symmetric with a nonnegative diagonal"))
        return new{T}(G, names, Dict{String,String}(metadata))
    end
end

function grm_ids(ids)
    names = map(collect(ids)) do id
        id isa Union{AbstractString,Integer} || throw(ArgumentError("expected string or integer IDs"))
        string(id)
    end
    !isempty(names) && allunique(names) && all(!isempty, names) ||
        throw(ArgumentError("expected nonempty, unique individual IDs"))
    return names
end

"""Position of each of `ids` in `among`, or 0 where it does not occur."""
function id_positions(ids, among)
    index = Dict(id => i for (i, id) in enumerate(among))
    return [get(index, id, 0) for id in ids]
end

const GRM_TILE = 256

"""
Call `f(rows, cols)` for every `GRM_TILE`-sized tile on or above the diagonal of an
`n x n` matrix. Tiles keep the transposed access `A[j, i]` in cache. Each Julia task
takes whole blocks of columns, so it may write `A[rows, cols]` and `A[cols, rows]` of
its tiles without touching an entry of another task.
"""
function foreach_upper_tile(f::F, n::Integer) where {F}
    Threads.@threads :greedy for start in 1:GRM_TILE:n
        cols = start:min(start + GRM_TILE - 1, n)
        for first_row in 1:GRM_TILE:start
            f(first_row:min(first_row + GRM_TILE - 1, n), cols)
        end
    end
    return nothing
end

"""Whether the square matrix `G` is exactly symmetric with finite entries."""
function symmetric_and_finite(G::Matrix)
    valid = Threads.Atomic{Bool}(true)
    foreach_upper_tile(size(G, 1)) do rows, cols
        valid[] || return
        ok = true
        @inbounds for j in cols, i in rows
            ok &= (G[i, j] == G[j, i]) & isfinite(G[i, j])
        end
        ok || (valid[] = false)
    end
    return valid[]
end

"""
    subset_grm(grm, ids)

The relationships among the individuals `ids`, in that order, as a new `GRM` with its
own matrix. Use it when an analysis includes only some of the individuals: a dense
kernel product costs the square of the number of individuals in the GRM.
"""
function subset_grm(grm::GRM{T}, ids) where {T}
    names = grm_ids(ids)
    rows = id_positions(names, grm.ids)
    absent = findfirst(iszero, rows)
    isnothing(absent) || throw(ArgumentError("individual $(names[absent]) is not in the GRM"))
    G = Matrix{T}(undef, length(rows), length(rows))
    Threads.@threads for c in eachindex(rows)
        @inbounds for r in eachindex(rows)
            G[r, c] = grm.G[rows[r], rows[c]]
        end
    end
    return GRM(G; ids=names, metadata=grm.metadata)
end

"""Save a GRM, its ordered IDs and provenance, without SNPs or model inputs."""
function save_grm(path::AbstractString, grm::GRM)
    jldsave(path; grm_version=1, G=grm.G, ids=grm.ids, metadata=grm.metadata)
    return path
end

"""Read a GRM from a trusted file written by `save_grm`."""
function load_grm(path::AbstractString)
    jldopen(path, "r") do f
        haskey(f, "grm_version") || throw(ArgumentError("$path does not contain a GRM"))
        f["grm_version"] == 1 || throw(ArgumentError("unsupported GRM version"))
        GRM(f["G"]; ids=f["ids"], metadata=f["metadata"])
    end
end
