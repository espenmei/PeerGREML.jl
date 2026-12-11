include("trio_peer_simulation.jl")

"""
Benchmark-only tiled GRM build: keep standardized W and a Float32 GRM, but never a
full Float64 GRM. Each tile is computed in Float64 and mirrored after conversion.
"""
function tiled_benchmark_grm(W; tile=512, memory_bytes=10 * 1024^3)
    n, m = size(W)
    required = 4big(n)^2 + 8big(n) * m + 8big(tile)^2
    required <= memory_bytes ||
        throw(ArgumentError("tiled benchmark build needs $required bytes of major buffers"))
    B = Matrix{Float64}(undef, n, m)
    PeerGREML.standardized_block!(B, W, 1:m)
    G = Matrix{Float32}(undef, n, n)
    buffer = zeros(tile, tile)
    started = time()
    for first_col in 1:tile:n
        cols = first_col:min(first_col + tile - 1, n)
        for first_row in 1:tile:first_col
            rows = first_row:min(first_row + tile - 1, n)
            T = view(buffer, 1:length(rows), 1:length(cols))
            mul!(T, view(B, rows, :), transpose(view(B, cols, :)), 1 / m, 0.0)
            for (jj, j) in enumerate(cols), (ii, i) in enumerate(rows)
                i > j && continue
                value = Float32(T[ii, jj])
                G[i, j] = G[j, i] = value
            end
        end
        println("GRM columns $first_col:$(last(cols))/$n elapsed=$(round(time()-started; digits=1))s")
        flush(stdout)
    end
    return GRM(G; ids=1:n, metadata=Dict("builder" => "benchmark Float64 tiles",
                                       "normalization" => "W W' / markers"))
end

function benchmark_evaluation(sim, kernel, result)
    model = GREMLModel(sim.phenotypes,
                       VarianceBlock(kernel, sim.incidences...; effects=TRIO_PEER_EFFECTS))
    theta = result.parameters
    PeerGREML.update_covariance!(model.workspace.solver, theta)
    rng = MersenneTwister(29)
    operands = randn(rng, length(sim.child), 65)
    product = similar(operands)
    op = model.workspace.solver.operator
    mul!(view(product, :, 1:1), op, view(operands, :, 1:1))
    product_times = [@elapsed mul!(product, op, operands) for _ in 1:3]
    probes = PeerGREML.ProbeSolves(sim.phenotypes.y, result.solver)
    iterations, residuals = Int[], Float64[]
    record(i, r) = (push!(iterations, i); push!(residuals, r))
    GC.gc()
    evaluation = @timed PeerGREML.score_ai!(model.workspace, sim.phenotypes, theta, probes;
                                           reltol=result.solver.cg_reltol,
                                           maxiter=result.solver.cg_maxiter, on_solve=record)
    println("covariance_product_seconds=$product_times")
    println("score_ai_seconds=$(evaluation.time) CG_iterations=$(sum(iterations)) " *
            "max_true_residual=$(maximum(residuals)) process_peak_bytes=$(Sys.maxrss())")
    flush(stdout)
    return (; product_times, evaluation_seconds=evaluation.time,
            score=copy(evaluation.value.score), ai=Matrix(evaluation.value.ai),
            product=copy(product), iterations, residuals)
end

function benchmark_main(args)
    length(args) == 1 || throw(ArgumentError("pass the saved trio-peer result .jld2 path"))
    result = load_results(only(args))
    result.status === :converged || throw(ArgumentError("reference fit must have converged"))
    result.metadata["simulation"] == "trio_peer" ||
        throw(ArgumentError("reference result must be a trio-peer simulation"))
    result.solver.cg_warm_start &&
        throw(ArgumentError("this benchmark compares cold evaluations only"))
    BLAS.set_num_threads(Threads.nthreads())
    sim = simulate_trio_peer(families=parse(Int, result.metadata["families"]),
                            markers=parse(Int, result.metadata["markers"]),
                            class_size=parse(Int, result.metadata["class_size"]),
                            weights=Symbol(result.metadata["weights"]),
                            seed=parse(Int, result.metadata["seed"]))
    length(sim.child) == result.n_obs || error("regenerated sample count differs")
    sim.truth == parse.(Float64, split(result.metadata["truth"], ",")) ||
        error("regenerated truth differs")
    println("Identical simulation: children=$(length(sim.child)) genotyped=$(sim.kernel.n) " *
            "markers=$(size(sim.snps, 2)) probes=$(result.solver.nprobes)")
    println("SNP-streamed evaluation at the saved fit parameters")
    streamed = benchmark_evaluation(sim, sim.kernel, result)
    norm(streamed.score - result.score) / max(norm(result.score), 1.0) <= 1e-5 ||
        error("regenerated score differs from saved fit")
    GC.gc()
    println("Building tiled Float32 GRM with Float64 calculations")
    build = @timed tiled_benchmark_grm(sim.kernel.W)
    grm = build.value
    println("grm_build_seconds=$(build.time) grm_storage_bytes=$(sizeof(grm.G))")
    GC.gc()
    dense = benchmark_evaluation(sim, DenseGenomicKernel(grm; level_ids=1:sim.kernel.n), result)
    for field in (:product, :score, :ai)
        reference, actual = getproperty(streamed, field), getproperty(dense, field)
        difference = norm(actual - reference) / max(norm(reference), 1.0)
        println("$(field)_normalized_difference=$difference")
        tolerance = field === :product ? 1e-6 : 1e-4
        difference <= tolerance || error("$field differs beyond $tolerance")
    end
    maximum(dense.residuals) <= result.solver.cg_reltol ||
        error("dense CG true residual exceeds tolerance")
    println("dense_to_SNP_score_AI_time_ratio=$(dense.evaluation_seconds / streamed.evaluation_seconds)")
    println("total_dense_build_and_evaluation_seconds=$(build.time + dense.evaluation_seconds)")
    println("Validation passed; comparison is one fixed-parameter REML evaluation, not a full refit.")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && benchmark_main(ARGS)
