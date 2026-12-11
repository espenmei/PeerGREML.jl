"""
Growable column scratch owned by one workspace. `columns!(s, w)` returns a contiguous
view of `w` columns. Storage grows to the largest width used, so batches whose width
shrinks as CG columns converge never reallocate. Contents are not preserved on growth,
and views taken before a growth refer to the old storage.
"""
mutable struct Scratch{T}
    data::Matrix{T}
end

Scratch{T}(rows::Integer) where {T} = Scratch{T}(Matrix{T}(undef, rows, 0))

function columns!(s::Scratch{T}, width::Integer) where {T}
    size(s.data, 2) < width && (s.data = zeros(T, size(s.data, 1), width))
    return view(s.data, :, 1:width)
end

"""
Call `f(c)` for every column index in `columns`, on the Julia threads when there are
several. Each call must write only to its own column (or its own slot of a vector) and
must not call BLAS, whose threads are left to the single products made between such loops.
"""
function foreach_column(f::F, columns) where {F}
    if Threads.nthreads() == 1 || length(columns) < 2
        foreach(f, columns)
    else
        Threads.@threads for c in columns
            f(c)
        end
    end
    return nothing
end

"""`dest[k, c] = X[rows[k], c]`, converting to the element type of `dest`."""
function gather!(dest, X, rows)
    foreach_column(axes(X, 2)) do c
        @inbounds for (k, id) in enumerate(rows)
            dest[k, c] = X[id, c]
        end
    end
    return dest
end

"""`out[rows[k], c] = scale * values[k, c]`."""
function scatter!(out, values, rows, scale)
    foreach_column(axes(out, 2)) do c
        @inbounds for (k, id) in enumerate(rows)
            out[id, c] = scale * values[k, c]
        end
    end
    return out
end
