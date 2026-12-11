# Packed product against BLAS panels for one genomic kernel product, by batch width.
# julia --threads=4 --project=. scripts/bench_genomic_product.jl [ng markers repeats mode]
# mode is both (default), packed or panels; use one of the latter in a fresh process to
# measure its peak memory. Both products are the production code of `GenomicKernel`,
# selected with `panel_columns`.
using PeerGREML, SnpArrays, LinearAlgebra, Random, Statistics, Printf
import PeerGREML as PG

function runwidth(kernels, width, repeats)
    n = first(kernels)[2].n
    X = randn(MersenneTwister(width), n, width)
    outputs = [(name, K, PG.kernel_workspace(K), similar(X)) for (name, K) in kernels]
    for (_, K, ws, out) in outputs
        PG.kernel_mul!(out, K, X, ws)
    end
    if length(outputs) == 2
        err = norm(outputs[1][4] - outputs[2][4]) / norm(outputs[1][4])
        @printf("rhs=%d relative_difference=%.3e\n", width, err)
        err <= 1e-10 || error("kernel products disagree")
    end
    times = [Float64[] for _ in outputs]
    GC.gc()
    for r in 1:repeats, i in (isodd(r) ? eachindex(outputs) : reverse(eachindex(outputs)))
        _, K, ws, out = outputs[i]
        push!(times[i], @elapsed PG.kernel_mul!(out, K, X, ws))
    end
    for ((name, _, _, _), t) in zip(outputs, times)
        @printf("rhs=%d method=%s median_s=%.4f min_s=%.4f max_s=%.4f\n",
                width, name, median(t), minimum(t), maximum(t))
    end
end

function main(args)
    length(args) <= 4 || error("expected [ng markers repeats both|packed|panels]")
    ng, m, repeats = [i <= length(args) ? parse(Int, args[i]) : v for (i, v) in enumerate((4000, 8000, 3))]
    mode = get(args, 4, "both")
    ng >= 4 && min(m, repeats) > 0 || error("invalid benchmark dimensions")
    mode in ("both", "packed", "panels") || error("unknown mode: $mode")
    BLAS.set_num_threads(Threads.nthreads())
    @show VERSION Sys.cpu_info()[1].model Threads.nthreads() BLAS.get_num_threads() BLAS.get_config()
    @show ng m repeats mode PG.PANEL_MARKERS PG.PANEL_COLUMNS
    n = 2ng
    sim = simulate(; n, ng, markers=m, seed=173)
    # Include missing calls without changing the simulation's cached column counts.
    snps = SnpArray(undef, ng, m)
    copyto!(snps.data, sim.snps.data)
    for j in 1:m, i in (1 + mod(j, 97)):97:ng
        snps[i, j] = 0x01
    end
    W = SnpLinAlg{Float64}(snps; center=true, scale=true, impute=true)
    kernels = Pair{String,Any}[]
    mode != "panels" && push!(kernels, "packed" => GenomicKernel(W, sim.genotyped, n; panel_columns=typemax(Int)))
    mode != "packed" && push!(kernels, "panels" => GenomicKernel(W, sim.genotyped, n; panel_columns=1))
    for width in (1, 9, 17, 25, 33, 65, 130)
        runwidth(kernels, width, repeats)
    end
    @printf("process_peak_MiB=%.1f\n", Sys.maxrss() / 2^20)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
