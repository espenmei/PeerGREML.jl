using PeerGREML
using LinearAlgebra, Random, SparseArrays, SnpArrays

const TRIO_PEER_COVARIANCE = [0.40 0.04 0.025 0.015;
                              0.04 0.12 0.020 0.005;
                              0.025 0.020 0.10 -0.003;
                              0.015 0.005 -0.003 0.01]
const TRIO_PEER_EFFECTS = (:offspring, :mother, :father, :peer)

"""
    simulate_trio_peer(; families=300, markers=500, class_size=20, seed=42,
                       weights=:sum, covariance=TRIO_PEER_COVARIANCE,
                       residual_var=0.7, intercept=1.0)

Simulate complete families with one to three genotyped children, unrelated genotyped
parents and child-only outcomes. Children are randomly assigned to approximately equal
classes; classmates other than the child are peers. Effects at each independent SNP
have covariance `covariance / markers`, in `TRIO_PEER_EFFECTS` order. Genotypes are
standardized jointly across parents and children, as in the fitted kernel.
"""
function simulate_trio_peer(; families=300, markers=500, class_size=20, seed=42,
                            weights=:sum, covariance=TRIO_PEER_COVARIANCE,
                            residual_var=0.7, intercept=1.0)
    families >= 2 && markers > 0 && class_size >= 2 ||
        throw(ArgumentError("require at least two families, one marker and class size >= 2"))
    weights in (:sum, :mean) || throw(ArgumentError("weights must be :sum or :mean"))
    size(covariance) == (4, 4) && all(isfinite, covariance) && issymmetric(covariance) ||
        throw(ArgumentError("genetic covariance must be a finite symmetric 4 x 4 matrix"))
    factor = cholesky(Symmetric(Matrix{Float64}(covariance)); check=false)
    issuccess(factor) || throw(ArgumentError("genetic covariance must be positive definite"))
    isfinite(residual_var) && residual_var > 0 && isfinite(intercept) ||
        throw(ArgumentError("residual variance must be positive and intercept finite"))

    rng = MersenneTwister(seed)
    family_sizes = rand(rng, 1:3, families)
    family = [f for f in 1:families for _ in 1:family_sizes[f]]
    n = length(family)
    mother = 2 .* family .- 1
    father = 2 .* family
    child = 2families .+ (1:n)
    nlevels = 2families + n

    snps = SnpArray(undef, nlevels, markers)
    fill!(snps, 0x00)
    for j in 1:markers
        p = 0.1 + 0.4 * rand(rng)
        while true
            parent_dosages = [(rand(rng) < p) + (rand(rng) < p) for _ in 1:2families]
            0 < sum(parent_dosages) < 4families || continue
            for i in 1:2families
                dosage = parent_dosages[i]
                snps[i, j] = UInt8(iszero(dosage) ? 0 : dosage + 1)
            end
            for i in 1:n
                dosage = (rand(rng) < parent_dosages[mother[i]] / 2) +
                         (rand(rng) < parent_dosages[father[i]] / 2)
                snps[child[i], j] = UInt8(iszero(dosage) ? 0 : dosage + 1)
            end
            break
        end
    end
    W = SnpLinAlg{Float64}(snps; center=true, scale=true, impute=true)
    K = GenomicKernel(W, 1:nlevels, nlevels)

    nclasses = cld(n, class_size)
    classes = mod.(0:n-1, nclasses) .+ 1
    shuffle!(rng, classes)
    S = group_exposure(classes; weights)
    Zchild = sparse(1:n, child, ones(n), n, nlevels)
    Zmother = sparse(1:n, mother, ones(n), n, nlevels)
    Zfather = sparse(1:n, father, ones(n), n, nlevels)
    Zpeer = S * Zchild

    marker_effects = randn(rng, markers, 4) * factor.L' / sqrt(markers)
    genetic_values = zeros(nlevels, 4)
    mul!(genetic_values, W, marker_effects)
    components = (genetic_values[child, 1], genetic_values[mother, 2],
                  genetic_values[father, 3], S * genetic_values[child, 4])
    residual = sqrt(residual_var) .* randn(rng, n)
    y = intercept .+ components[1] .+ components[2] .+ components[3] .+ components[4] .+ residual
    pairs = ((1, 1), (2, 2), (3, 3), (4, 4), (1, 2), (1, 3), (2, 3),
             (1, 4), (2, 4), (3, 4))
    truth = [Float64(covariance[r, s]) for (r, s) in pairs]
    push!(truth, Float64(residual_var))
    return (; phenotypes=Phenotypes(y), kernel=K, snps, family_sizes, family, mother,
            father, child, classes, S, incidences=(Zchild, Zmother, Zfather, Zpeer),
            marker_effects, components, residual, truth, covariance=Matrix{Float64}(covariance),
            weights, intercept, seed)
end

env_int(name, default) = parse(Int, get(ENV, name, string(default)))
env_float(name, default) = parse(Float64, get(ENV, name, string(default)))

function main()
    families = env_int("GREML_FAMILIES", 300)
    markers = env_int("GREML_MARKERS", 500)
    class_size = env_int("GREML_CLASS_SIZE", 20)
    seed = env_int("GREML_SEED", 42)
    weights = Symbol(get(ENV, "GREML_PEER_WEIGHTS", "sum"))
    trace = Symbol(get(ENV, "GREML_TRACE", "stochastic"))
    result_path = get(ENV, "GREML_RESULT", "")
    !isempty(result_path) && ispath(result_path) &&
        throw(ArgumentError("result already exists: $result_path"))
    solver = AIREMLSolver(; trace, nprobes=env_int("GREML_NPROBES", 32),
                          seed=env_int("GREML_PROBE_SEED", 123),
                          maxiter=env_int("GREML_MAXITER", 100),
                          tol=env_float("GREML_TOL", 1e-4),
                          cg_reltol=env_float("GREML_CG_RELTOL", 1e-7),
                          cg_maxiter=env_int("GREML_CG_MAXITER", 2000), verbose=true)
    BLAS.set_num_threads(Threads.nthreads())
    sim = simulate_trio_peer(; families, markers, class_size, seed, weights)
    n = length(sim.phenotypes.y)
    println("families=$families children=$n genotyped=$(sim.kernel.n) markers=$markers " *
            "classes=$(length(unique(sim.classes))) peer_weights=$weights seed=$seed")
    println("family sizes (1, 2, 3): ", [count(==(k), sim.family_sizes) for k in 1:3])
    println("truth is on the genetic-effect scale, not the variance of each outcome contribution")

    # Sum-weighted peers accumulate roughly one variance per classmate.
    peer_start = weights === :sum ? 0.25 / max(class_size - 1, 1) : 0.25
    initial = Matrix(Diagonal([0.25, 0.15, 0.15, peer_start]))
    block = VarianceBlock(sim.kernel, sim.incidences...; effects=TRIO_PEER_EFFECTS, start=initial)
    model = GREMLModel(sim.phenotypes, block)
    fit!(model, solver)
    println("\nParameter                               truth       estimate")
    for (name, truth, estimate) in zip(parameter_names(model), sim.truth, model.parameters)
        println(rpad(name, 37), lpad(round(truth; digits=5), 10),
                lpad(round(estimate; digits=5), 15))
    end
    result = snapshot(model; fixed_names=["intercept"],
                      metadata=Dict("simulation" => "trio_peer", "families" => string(families),
                                    "markers" => string(markers), "class_size" => string(class_size),
                                    "weights" => string(weights), "seed" => string(seed),
                                    "truth" => join(sim.truth, ",")))
    display(result)
    println()
    if !isempty(result_path)
        save_results(result, result_path)
        println("Saved result to $result_path")
    end
    model.status === :converged || exit(1)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
