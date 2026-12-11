# Building a GRM from genotypes. This is data preparation, separate from fitting: a fit
# only takes a `GRM` (built here, read with `load_grm`, or imported).

"""
Markers per panel: at most `block`, reduced to fit `memory_bytes` when that is given.
The budget covers the builder's dense arrays for `n` individuals: the Float64
accumulator, the Float32 copy when storing `T === Float32`, and the marker panel.
"""
function panel_width(n, m, T, block, memory_bytes)
    min(n, m, block) > 0 || throw(ArgumentError("positive dimensions and marker block size required"))
    width = min(m, block)
    isnothing(memory_bytes) && return width
    rowbytes = Base.checked_mul(8, n)
    fixed = Base.checked_mul(Base.checked_mul(n, n), T === Float32 ? 12 : 8)
    memory_bytes >= Base.checked_add(fixed, rowbytes) ||
        throw(ArgumentError("memory_bytes cannot fit GRM buffers ($fixed bytes) and one marker ($rowbytes bytes)"))
    return min(width, div(memory_bytes - fixed, rowbytes))
end

function check_standardized(W::SnpLinAlg)
    W.model == ADDITIVE_MODEL && W.center && W.scale && W.impute ||
        throw(ArgumentError("expected additive, centred, scaled and imputed genotypes"))
    all(mu -> isfinite(mu) && 0 < mu < 2, W.μ) ||
        throw(ArgumentError("filter monomorphic or entirely missing markers before building the GRM"))
    return nothing
end
check_standardized(::AbstractMatrix) = nothing

"""Run `f()` with `threads` BLAS threads, then restore the process-wide setting."""
function with_blas_threads(f, threads::Integer)
    previous = BLAS.get_num_threads()
    BLAS.set_num_threads(threads)
    try
        return f()
    finally
        BLAS.set_num_threads(previous)
    end
end

"""Timestamped progress of a long build: a header, then at most one line per minute."""
function build_reporter(io, n, m, width)
    progress(io, "GRM build: $n individuals, $m markers in panels of $width; " *
                 "Julia threads=$(Threads.nthreads()), BLAS threads=$(BLAS.get_num_threads())")
    started = time()
    reported = Ref(started)
    return function (done)
        now = time()
        done == m || now - reported[] >= 60 || return nothing
        reported[] = now
        elapsed = now - started
        remaining = done == m ? "" : ", about $(format_duration(elapsed * (m - done) / done)) remaining"
        progress(io, "GRM build: $done/$m markers, $(format_duration(elapsed))$remaining")
        return nothing
    end
end

"""
Accumulate the upper triangle of `W W' / m` in `G` from one reused marker panel: Julia
threads unpack its columns, then threaded BLAS SYRK adds the panel's contribution.
"""
function accumulate_upper!(G, W, width, report)
    n, m = size(W)
    panel = Matrix{Float64}(undef, n, width)
    for start in 1:width:m
        cols = start:min(start + width - 1, m)
        B = view(panel, :, 1:length(cols))
        standardized_block!(B, W, cols)
        BLAS.syrk!('U', 'N', 1 / m, B, start == 1 ? 0.0 : 1.0, G)
        report(last(cols))
    end
    return G
end

"""
Mirror the upper triangle of `G`, as left by SYRK, into all of `out` (which may be `G`),
converting to the element type of `out`.
"""
function symmetrize!(out::Matrix, G::Matrix{Float64})
    foreach_upper_tile(size(G, 1)) do rows, cols
        @inbounds for j in cols, i in first(rows):min(last(rows), j)
            value = G[i, j]
            out[i, j] = value
            out[j, i] = value
        end
    end
    return out
end

"""
    build_grm(W; ids, eltype=Float64, block=2048, memory_bytes=nothing,
              blas_threads=max(Threads.nthreads(), BLAS.get_num_threads()),
              verbose=false, metadata=Dict())

Compute the GRM `W W' / nmarkers` of the individuals `ids` (one per row of `W`) on CPU.
`W` is a packed `SnpArray` or `open_genotypes(prefix)` (additive, centred, scaled,
mean-imputed), or an already standardized Float64 matrix.

The matrix is accumulated in Float64 and stored as `eltype`. Julia threads unpack one
panel of at most `block` markers at a time and symmetrize the result; BLAS SYRK, which
is nearly all of the work, runs with `blas_threads` threads. By default that is the
number of Julia threads, unless BLAS is already set higher. The BLAS thread count is
process-wide: it is set for the duration of the build and then restored, so do not run
other BLAS work concurrently. `memory_bytes` caps the builder's major dense arrays, not
total process RSS. `verbose` prints timestamped progress.
"""
function build_grm(W::Union{SnpArray,AbstractMatrix{Float64}}; ids,
                   eltype::Type{<:Union{Float32,Float64}}=Float64, block::Int=2048,
                   memory_bytes::Union{Nothing,Int}=nothing,
                   blas_threads::Int=max(Threads.nthreads(), BLAS.get_num_threads()),
                   verbose::Bool=false, metadata=Dict{String,String}())
    names = grm_ids(ids)
    n, m = size(W)
    length(names) == n || throw(DimensionMismatch("one ID per genotype row required"))
    blas_threads > 0 || throw(ArgumentError("blas_threads must be positive"))
    width = panel_width(n, m, eltype, block, memory_bytes)
    packed = W isa Union{SnpArray,SnpLinAlg}
    op = W isa SnpArray ? SnpLinAlg{Float64}(W; center=true, scale=true, impute=true) : W
    check_standardized(op)
    G = Matrix{Float64}(undef, n, n)
    with_blas_threads(blas_threads) do
        report = verbose ? build_reporter(stdout, n, m, width) : Returns(nothing)
        accumulate_upper!(G, op, width, report)
    end
    stored = symmetrize!(eltype === Float64 ? G : Matrix{eltype}(undef, n, n), G)
    info = merge(Dict{String,String}(metadata),
                 Dict("markers" => string(m), "normalization" => "W W' / markers",
                      "standardization" => packed ? "additive, centered, scaled, mean-imputed" : "caller-supplied"))
    return GRM(stored; ids=names, metadata=info)
end
