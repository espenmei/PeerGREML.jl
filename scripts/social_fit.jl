# Large synthetic social-model fit, for cluster runs. Settings come from environment
# variables: GREML_N, GREML_NG, GREML_MARKERS, GREML_SEED (data); GREML_NPROBES,
# GREML_PROBE_SEED, GREML_MAXITER, GREML_TOL, GREML_CG_RELTOL, GREML_CG_MAXITER,
# GREML_CG_WARM_START (solver). GREML_KERNEL=dense uses the relationship matrix of the
# genotyped individuals (DenseGenomicKernel) instead of streaming packed genotypes. With
# GREML_GRM=file.jld2 that matrix is read from the file if it exists, and otherwise built
# and saved there for later runs; without it, it is built in memory.
# GREML_KERNEL_ELTYPE=Float32 halves the memory of a newly built matrix.
# GREML_BACKEND=cuda moves kernel products to the GPU and requires CUDA.jl in the active
# environment. On the CPU, BLAS is given as many threads as Julia: dense kernel products
# are BLAS calls, and packed kernels multiply batches of at least GREML_PANEL_COLUMNS
# (default 16) right-hand sides with BLAS. Progress is printed with timestamps.
# Usage: julia --threads=N --project=. scripts/social_fit.jl
using PeerGREML
using LinearAlgebra, Random, SparseArrays, SnpArrays

const BACKEND = get(ENV, "GREML_BACKEND", "cpu")
BACKEND == "cuda" && @eval using CUDA

env_int(name, default) = parse(Int, get(ENV, name, string(default)))
env_float(name, default) = parse(Float64, get(ENV, name, string(default)))

function kinship_effect(W, genotyped, n, rng)
    effect = randn(rng, n)
    effect[genotyped] = (W * randn(rng, size(W, 2))) ./ sqrt(size(W, 2))
    return effect
end

"""Ring exposure (two neighbours, weight 0.5) and an outcome from the social model."""
function simulate_social(n, ng, markers, seed; truth=[0.6, 0.25, 0.1, 0.5])
    sim = simulate(; n, ng, markers, seed)
    W = SnpLinAlg{Float64}(sim.snps; center=true, scale=true, impute=true)
    rows = repeat(1:n, inner=2)
    cols = [isodd(k) ? mod1(cld(k, 2) - 1, n) : mod1(cld(k, 2) + 1, n) for k in 1:2n]
    S = sparse(rows, cols, fill(0.5, 2n), n, n)
    rng = MersenneTwister(seed + 1)
    direct_var, social_var, covariance, residual_var = truth
    direct = kinship_effect(W, sim.genotyped, n, rng)
    other = kinship_effect(W, sim.genotyped, n, rng)
    social = (covariance / sqrt(direct_var)) .* direct .+
             sqrt(social_var - covariance^2 / direct_var) .* other
    y = 1 .+ sqrt(direct_var) .* direct .+ S * social .+ sqrt(residual_var) .* randn(rng, n)
    kernel = GenomicKernel(W, sim.genotyped, n; panel_columns=env_int("GREML_PANEL_COLUMNS", 16))
    return (; phenotypes=Phenotypes(y), kernel, S, truth)
end

"""
The GRM of the simulated genotypes: read from `path` if that file exists, otherwise
built and, with a `path`, saved. A file must come from the same `simulation`.
"""
function simulated_grm(kernel, path, storage, simulation)
    if !isnothing(path) && isfile(path)
        grm = load_grm(path)
        get(grm.metadata, "simulation", "") == simulation ||
            throw(ArgumentError("$path was not built from this simulation ($simulation)"))
        return grm
    end
    grm = build_grm(kernel.W; ids=kernel.genotyped, eltype=storage, verbose=true,
                    metadata=Dict("simulation" => simulation))
    isnothing(path) || save_grm(path, grm)
    return grm
end

function main()
    n, ng, markers = env_int("GREML_N", 200_000), env_int("GREML_NG", 10_000), env_int("GREML_MARKERS", 200_000)
    seed = env_int("GREML_SEED", 420)
    kernel_kind = get(ENV, "GREML_KERNEL", "packed")
    kernel_kind in ("packed", "dense") || throw(ArgumentError("GREML_KERNEL must be packed or dense"))
    precision = get(ENV, "GREML_KERNEL_ELTYPE", "Float64")
    if kernel_kind == "dense" && !(precision in ("Float32", "Float64"))
        throw(ArgumentError("GREML_KERNEL_ELTYPE must be Float32 or Float64, got $precision"))
    end
    solver = AIREMLSolver(; trace=:stochastic, nprobes=env_int("GREML_NPROBES", 16),
                          seed=env_int("GREML_PROBE_SEED", 422), maxiter=env_int("GREML_MAXITER", 100),
                          tol=env_float("GREML_TOL", 1e-4), cg_reltol=env_float("GREML_CG_RELTOL", 1e-5),
                          cg_maxiter=env_int("GREML_CG_MAXITER", 2_000),
                          cg_warm_start=parse(Bool, get(ENV, "GREML_CG_WARM_START", "false")), verbose=true)
    BACKEND in ("cpu", "cuda") || throw(ArgumentError("GREML_BACKEND must be cpu or cuda"))
    # CPU kernel products use BLAS threads; the GPU backend leaves them alone.
    BACKEND == "cpu" && BLAS.set_num_threads(Threads.nthreads())
    println("Synthetic social AI-REML fit; backend=$BACKEND kernel=$kernel_kind n=$n genotyped=$ng " *
            "markers=$markers seed=$seed threads=$(Threads.nthreads()) BLAS threads=$(BLAS.get_num_threads())")
    data = @timed simulate_social(n, ng, markers, seed)
    (; phenotypes, kernel, S, truth) = data.value
    println("truth=$truth simulation_seconds=$(round(data.time; digits=2))")
    if kernel_kind == "dense"
        path = get(ENV, "GREML_GRM", nothing)
        source = !isnothing(path) && isfile(path) ? "loaded" : "built"
        grm = @timed simulated_grm(kernel, path, precision == "Float32" ? Float32 : Float64,
                                   "n=$n ng=$ng markers=$markers seed=$seed")
        kernel = DenseGenomicKernel(grm.value; level_ids=1:n)
        println("grm_$(source)_seconds=$(round(grm.time; digits=2)) eltype=$(eltype(kernel.G)) " *
                "memory_gb=$(round(sizeof(kernel.G) / 1024^3; digits=2))")
    end
    kernel = BACKEND == "cuda" ? cuda_kernel(kernel) : kernel
    setup = @timed GREMLModel(phenotypes, VarianceBlock(kernel, I, S; effects=(:direct, :social)))
    model = setup.value
    println("model_setup_seconds=$(round(setup.time; digits=2))")
    flush(stdout)
    fit!(model, solver)
    display(snapshot(model; solver))
    println()
    model.status === :converged || exit(1)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
