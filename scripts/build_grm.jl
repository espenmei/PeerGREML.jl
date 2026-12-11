# Build a genomic relationship matrix once from PLINK files and save it for later fits.
# Usage: julia --threads=N --project=. scripts/build_grm.jl plink_prefix output.jld2
# Individuals are identified by their FAM IID. The N Julia threads unpack genotypes, and
# the build uses at least N BLAS threads. Settings come from environment variables: GRM_ELTYPE
# (storage, Float64 or Float32; default Float64), GRM_BLOCK (markers per panel; default
# 2048) and GRM_MEMORY_GB (optional budget for the builder's arrays).
# A later fit needs no genotypes:
#   K = DenseGenomicKernel(load_grm("output.jld2"); level_ids=model_ids)
using PeerGREML

function main(args)
    length(args) == 2 ||
        error("Usage: julia --threads=N --project=. scripts/build_grm.jl plink_prefix output.jld2")
    prefix, output = args
    ispath(output) && error("refusing to overwrite $output")
    isdir(dirname(abspath(output))) || error("output directory does not exist: $(dirname(abspath(output)))")
    storage = Dict("Float32" => Float32, "Float64" => Float64)
    precision = get(ENV, "GRM_ELTYPE", "Float64")
    haskey(storage, precision) || error("GRM_ELTYPE must be Float32 or Float64, got $precision")
    budget = haskey(ENV, "GRM_MEMORY_GB") ?
             round(Int, parse(Float64, ENV["GRM_MEMORY_GB"]) * 1024^3) : nothing
    grm = build_grm(open_genotypes(prefix); ids=fam_ids(prefix), eltype=storage[precision],
                    block=parse(Int, get(ENV, "GRM_BLOCK", "2048")), memory_bytes=budget,
                    verbose=true, metadata=Dict("genotypes" => abspath(prefix)))
    save_grm(output, grm)
    println("saved $(length(grm.ids)) individuals ($precision, " *
            "$(round(sizeof(grm.G) / 1024^3; digits=2)) GB) to $output")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
