# One complete social-model score/AI evaluation in fresh CPU processes, with the packed
# kernel multiplying by packed products only, by BLAS panels only, or choosing by batch
# width (the default).
# julia --threads=4 --project=. scripts/bench_social_panels.jl [ng markers repetitions]
include("bench_genomic_product.jl")
using Serialization

const MODES = ("packed" => typemax(Int), "panels" => 1, "automatic" => PG.PANEL_COLUMNS)

function evaluate(model, solves, theta)
    iterations, residuals = Int[], Float64[]
    record(i, r) = (push!(iterations, i); push!(residuals, r))
    result = PG.score_ai!(model.workspace, model.phenotypes, theta, solves;
                          reltol=1e-9, on_solve=record)
    return (; score=copy(result.score), ai=Matrix(result.ai), iterations, residuals)
end

function worker(mode, ng, m, repeats, path)
    BLAS.set_num_threads(Threads.nthreads())
    sim = simulate(; n=2ng, ng, markers=m, seed=173)
    W = SnpLinAlg{Float64}(sim.snps; center=true, scale=true, impute=true)
    K = GenomicKernel(W, sim.genotyped, 2ng; panel_columns=Dict(MODES)[mode])
    ph = Phenotypes(sim.y)
    S = GroupExposure(cld.(1:2ng, 5); weights=:mean)
    model = GREMLModel(ph, VarianceBlock(K, I, S; effects=(:direct, :social)))
    theta = [0.5, 0.25, 0.1, 0.5]
    results = map((16, 64)) do p
        probes = PG.trace_probes(2ng, AIREMLSolver(nprobes=p, seed=19))
        solves = PG.ProbeSolves(ph.y, probes)
        result = evaluate(model, solves, theta)
        GC.gc()
        times = map(1:repeats) do _
            @elapsed evaluate(model, solves, theta)
        end
        @printf("%s probes=%d median_s=%.4f iterations=%d max_true_residual=%.3e\n",
                mode, p, median(times), sum(result.iterations), maximum(result.residuals))
        return result
    end
    @printf("%s process_peak_MiB=%.1f\n", mode, Sys.maxrss()/2^20)
    serialize(path, results)
end

function social_benchmark(args)
    length(args) <= 3 || error("expected [ng markers repetitions]")
    ng, m, repeats = [i <= length(args) ? parse(Int, args[i]) : v for (i, v) in enumerate((1200, 2401, 3))]
    ng >= 2 && min(m, repeats) > 0 || error("invalid dimensions")
    @show VERSION Sys.cpu_info()[1].model Threads.nthreads() ng m repeats
    mktempdir() do dir
        reference = nothing
        for (mode, _) in MODES
            path = joinpath(dir, mode)
            run(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) --threads=$(Threads.nthreads()) $(@__FILE__) worker $mode $ng $m $repeats $path`)
            results = deserialize(path)
            if isnothing(reference)
                reference = results
            else
                for (p, r, ref) in zip((16, 64), results, reference)
                    for field in (:score, :ai)
                        v, baseline = getproperty(r, field), getproperty(ref, field)
                        delta = norm(v - baseline) / max(norm(baseline), eps())
                        @printf("%s probes=%d %s_relative_difference=%.3e\n", mode, p, field, delta)
                        delta <= 1e-8 || error("$mode: $field differs from packed")
                    end
                    maximum(r.residuals) <= 1e-9 || error("$mode: true CG residual too large")
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if !isempty(ARGS) && first(ARGS) == "worker"
        worker(ARGS[2], parse.(Int, ARGS[3:5])..., ARGS[6])
    else
        social_benchmark(ARGS)
    end
end
