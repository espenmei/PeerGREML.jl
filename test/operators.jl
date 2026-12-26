@testset "Genomic kernel" begin
    ph, K = simulated(n=30, ng=18, markers=15, seed=13)
    Kd = dense_kernel(K)
    x = randn(MersenneTwister(7), 30)
    @test relationship(K, x) ≈ Kd * x
    @test kernel_diagonal(K) ≈ diag(Kd)
    alias = copy(x)
    kernel_mul!(alias, K, alias, kernel_workspace(K))
    @test alias ≈ Kd * x
    reversed = GenomicKernel(K.W, reverse(K.genotyped), 30)
    @test relationship(reversed, x) ≈ dense_kernel(reversed) * x
    dense = GenomicKernel(References.dense_genotypes(K.W), K.genotyped, 30)
    @test relationship(dense, x) ≈ Kd * x
    @test_throws ArgumentError GenomicKernel(K.W, fill(1, 18), 30)
    @test_throws ArgumentError GenomicKernel(K.W, K.genotyped, 10)
    @test_throws DimensionMismatch GenomicKernel(K.W, K.genotyped[1:5], 30)
    @test_throws ArgumentError GenomicKernel(zeros(0, 5), Int[], 10)
end

@testset "Concurrent products on one packed kernel" begin
    _, K = simulated(n=180, ng=150, markers=1100)
    D = dense_kernel(K)
    rng = MersenneTwister(23)
    inputs = [randn(rng, 180, width) for width in (1, 3, 1, 2)]
    # A packed product must not touch the SnpLinAlg's shared multiplication scratch,
    # even on a single-threaded test runner where the race may not manifest.
    fill!(K.W.storagev2, NaN)
    fill!(K.W.storagev3, NaN)
    jobs = [Threads.@spawn relationship(K, X) for X in inputs]
    @test all(isapprox(Y, D * X) for (Y, X) in zip(fetch.(jobs), inputs))
    @test all(isnan, K.W.storagev2) && all(isnan, K.W.storagev3)
end

@testset "Missing marker calls" begin
    snps = SnpArray(undef, 5, 2)
    snps[:, 1] = UInt8[0, 1, 2, 3, 0]
    snps[:, 2] = UInt8[3, 2, 0, 1, 2]
    W = SnpLinAlg{Float64}(snps; center=true, scale=true, impute=true)
    dense_W = convert(Matrix{Float64}, snps; center=true, scale=true, impute=true)
    K = GenomicKernel(W, 1:5, 5)
    @test K.genomic_diagonal ≈ vec(sum(abs2, dense_W; dims=2)) / 2
    x = [0.5, -0.3, 0.7, 1.5, -1.0]
    @test relationship(K, x) ≈ dense_W * dense_W' * x / 2 atol=1e-12
    dominant = SnpLinAlg{Float64}(snps; model=DOMINANT_MODEL, center=true, scale=true, impute=true)
    @test_throws ArgumentError GenomicKernel(dominant, 1:5, 5)
    mono = SnpArray(undef, 5, 1)
    fill!(mono, 0x00)
    @test_throws ArgumentError GenomicKernel(SnpLinAlg{Float64}(mono; center=true, scale=true,
                                                                impute=true), 1:5, 5)
end

@testset "Covariance operator, preconditioner and score/AI against dense references" begin
    n = 36
    ph, K = simulated(n=n, ng=27, markers=20, seed=31)
    Kd = dense_kernel(K)
    S = ring_exposure(n)
    S2 = sprandn(MersenneTwister(5), n, n, 0.1)
    Zg, _ = group_incidence(repeat(1:9, inner=4))
    Id = Matrix{Float64}(I, n, n)
    social_components = [Kd, Matrix(S) * Kd * Matrix(S)', Kd * Matrix(S)' + Matrix(S) * Kd, Id]
    three = (Id, Matrix(S), Matrix(S2))
    pairs = [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]
    three_components = [[pair_component(three[r], three[s], Kd, r, s) for (r, s) in pairs];
                        [Matrix(Zg) * Matrix(Zg)', Id]]
    Dk = Diagonal(diag(Kd))
    three_preconditioner = [[diag(pair_component(three[r], three[s], Dk, r, s)) for (r, s) in pairs];
                            [diag(Matrix(Zg) * Matrix(Zg)'), ones(n)]]
    cases = [
        ("direct", dmodel(ph, K), [0.6, 0.4], [Kd, Id], [diag(Kd), ones(n)]),
        ("social", smodel(ph, K, S), [0.7, 0.3, 0.2, 0.6], social_components,
         [diag(Kd), diag(Matrix(S) * Dk * Matrix(S)'), zeros(n), ones(n)]),
        ("social, negative covariance", smodel(ph, K, S), [0.7, 0.3, -0.2, 0.6],
         social_components, [diag(Kd), diag(Matrix(S) * Dk * Matrix(S)'), zeros(n), ones(n)]),
        ("three correlated effects and a group effect",
         GREMLModel(ph, VarianceBlock(K, I, S, S2; effects=(:direct, :social, :other)),
                    VarianceBlock(I, Zg; effects=(:group,))),
         [0.6, 0.3, 0.2, 0.1, 0.05, 0.02, 0.15, 0.5], three_components, three_preconditioner),
        # Uncorrelated direct effect, two correlated social effects and a group effect: three
        # blocks use the same kernel object, each with its own scratch.
        ("several blocks sharing one kernel",
         GREMLModel(ph, VarianceBlock(K, I; effects=(:direct,)),
                    VarianceBlock(K, S, S2; effects=(:social, :other)),
                    VarianceBlock(I, Zg; effects=(:group,))),
         [0.6, 0.3, 0.2, 0.05, 0.15, 0.5],
         [Kd, pair_component(three[2], three[2], Kd, 1, 1), pair_component(three[3], three[3], Kd, 1, 1),
          pair_component(three[2], three[3], Kd, 1, 2), Matrix(Zg) * Matrix(Zg)', Id],
         [diag(Kd), diag(pair_component(three[2], three[2], Dk, 1, 1)),
          diag(pair_component(three[3], three[3], Dk, 1, 1)), diag(pair_component(three[2], three[3], Dk, 1, 2)),
          diag(Matrix(Zg) * Matrix(Zg)'), ones(n)]),
    ]
    x = randn(MersenneTwister(32), n)
    for (name, model, theta, components, preconditioner) in cases
        @testset "$name" begin
            V = sum(theta .* components)
            @test natural_parameters!(similar(theta), model, cholesky_parameters(model, theta)) ≈ theta
            op = model.workspace.solver.operator
            update_covariance!(model.workspace.solver, theta)
            @test mul!(similar(x), op, x) ≈ V * x atol=1e-10
            Xb = randn(MersenneTwister(33), n, 3)
            @test mul!(similar(Xb), op, Xb) ≈ V * Xb atol=1e-10
            alias = copy(x)
            @test mul!(alias, op, alias) ≈ V * x atol=1e-10
            @test model.workspace.solver.preconditioner.diag ≈ sum(theta .* preconditioner)
            stats = score_ai!(model.workspace, ph, theta, exact_probes(n); reltol=1e-11)
            score, ai = References.score_ai(V, ph.X, ph.y, components)
            @test stats.score ≈ score rtol=1e-8 atol=1e-8
            @test stats.ai ≈ ai rtol=1e-8 atol=1e-8
        end
    end
    direct, social, _, extended = [case[2] for case in cases]
    # For Z = I the preconditioner is the exact diagonal of V.
    @test direct.workspace.solver.preconditioner.diag ≈ diag(0.6 * Kd + 0.4 * I)
    @test parameter_names(social) ==
          ["direct_variance", "social_variance", "direct_social_covariance", "residual_variance"]
    @test parameter_names(extended) ==
          ["direct_variance", "social_variance", "other_variance", "direct_social_covariance",
           "direct_other_covariance", "social_other_covariance", "group_variance", "residual_variance"]
    # Starting values must give positive-semidefinite block covariances.
    @test_throws ArgumentError cholesky_parameters(social, [0.7, 0.3, 0.5, 0.6])
    @test_throws ArgumentError cholesky_parameters(social, [0.7, 0.3, 0.2, -0.1])
    @test_throws ArgumentError cholesky_parameters(extended, [0.6, 0.3, 0.2, 0.5, 0.05, 0.02, 0.15, 0.5])
    # A singular (boundary) start is floored to a nearby positive-definite one.
    boundary = [0.4, 0.1, 0.2, 0.6]
    @test natural_parameters!(zeros(4), social, cholesky_parameters(social, boundary)) ≈ boundary atol=1e-7

    # Jacobian dθ/dφ against central differences, including k = 3 and a negative entry.
    phi = cholesky_parameters(extended, [0.6, 0.3, 0.2, 0.1, -0.05, 0.02, 0.15, 0.5])
    J = cholesky_jacobian!(zeros(8, 8), extended, phi)
    h = 1e-6
    numeric = hcat((let up = copy(phi), down = copy(phi)
                        up[q] += h
                        down[q] -= h
                        (natural_parameters!(zeros(8), extended, up) -
                         natural_parameters!(zeros(8), extended, down)) / 2h
                    end for q in 1:8)...)
    @test J ≈ numeric rtol=1e-7 atol=1e-9
    overlap = zeros(n + 1)
    @test_throws ArgumentError mul!(view(overlap, 1:n), social.workspace.solver.operator,
                                    view(overlap, 2:(n + 1)))
end

@testset "Peers without outcomes: more kernel levels than observations" begin
    # 40 individuals, 30 with outcomes; all 40 can exert social effects.
    m, n = 40, 30
    _, K = simulated(n=m, ng=30, markers=20, seed=17)
    Kd = dense_kernel(K)
    observed = sort(randperm(MersenneTwister(3), m)[1:n])
    Zd = sparse(1:n, observed, 1.0, n, m)
    S = sprand(MersenneTwister(4), n, m, 0.1)
    ph = Phenotypes(randn(MersenneTwister(5), n))
    model = GREMLModel(ph, VarianceBlock(K, Zd, S; effects=(:direct, :social)))
    theta = [0.6, 0.3, 0.1, 0.5]
    Zdd, Sd = Matrix(Zd), Matrix(S)
    components = [Zdd * Kd * Zdd', Sd * Kd * Sd', Zdd * Kd * Sd' + Sd * Kd * Zdd', Matrix(1.0I, n, n)]
    V = sum(theta .* components)
    update_covariance!(model.workspace.solver, theta)
    x = randn(MersenneTwister(6), n)
    @test mul!(similar(x), model.workspace.solver.operator, x) ≈ V * x
    stats = score_ai!(model.workspace, ph, theta, exact_probes(n); reltol=1e-11)
    score, ai = References.score_ai(V, ph.X, ph.y, components)
    @test stats.score ≈ score rtol=1e-8 atol=1e-8
    @test stats.ai ≈ ai rtol=1e-8 atol=1e-8
end

@testset "Operator allocations and model construction checks" begin
    n = 36
    ph, K = simulated(n=n, ng=27, markers=20, seed=31)
    dense = GenomicKernel(References.dense_genotypes(K.W), K.genotyped, n)
    S = ring_exposure(n)
    Zg, _ = group_incidence(repeat(1:9, inner=4))
    X, out = randn(n, 4), zeros(n, 4)
    packed_dense = grm_kernel(dense)
    for model in (dmodel(ph, dense), smodel(ph, dense, S), smodel(ph, packed_dense, S),
                  GREMLModel(ph, VarianceBlock(dense, I, S; effects=(:d, :s)), VarianceBlock(I, Zg; effects=(:g,))))
        op = model.workspace.solver.operator
        mul!(out, op, X)
        # The batched product used by CG reuses owned scratch. With several Julia threads
        # only the tasks of its column loops allocate, whatever the problem size.
        allocated = @allocated mul!(out, op, X)
        @test Threads.nthreads() == 1 ? allocated == 0 : allocated < 2^16
    end
    # A block is a specification: models built from the same block own separate scratch.
    block = VarianceBlock(dense, I, S; effects=(:d, :s))
    first_model, second_model = GREMLModel(ph, block), GREMLModel(ph, block)
    @test first(first_model.blocks) === first(second_model.blocks)
    scratch(model) = first(model.workspace.solver.operator.blocks)
    @test scratch(first_model).kernel_levels !== scratch(second_model).kernel_levels
    @test scratch(first_model).workspace !== scratch(second_model).workspace
    @test_throws DimensionMismatch smodel(ph, K, zeros(n - 1, n))
    @test_throws ArgumentError smodel(ph, K, fill(NaN, n, n))
    @test_throws ArgumentError VarianceBlock(K, I, S; effects=(:direct,))
    @test_throws ArgumentError VarianceBlock(K, I, S; effects=(:a, :a))
    @test_throws "symmetric" VarianceBlock(K, I, S; effects=(:a, :b), start=[1.0 0.9; 0.1 1.0])
    @test_throws ArgumentError GREMLModel(ph, VarianceBlock(K, I; effects=(:residual,)))
    @test_throws ArgumentError GREMLModel(ph)
    @test VarianceBlock(I, Zg; effects=(:g,)).kernel == PeerGREML.IdentityKernel(9)
    @test_throws ArgumentError VarianceBlock(I, I; effects=(:g,))
    @test_throws ArgumentError VarianceBlock(2I, Zg; effects=(:g,))
    @test_throws ArgumentError VarianceBlock(K, 2I; effects=(:g,))
    @test_throws DimensionMismatch dmodel(Phenotypes(randn(n + 1)), K)
end

mutable struct ChangingKernel <: PeerGREML.Kernel
    calls::Int
end
PeerGREML.kernel_size(::ChangingKernel) = 2
PeerGREML.kernel_workspace(::ChangingKernel) = nothing
PeerGREML.kernel_diagonal(::ChangingKernel) = ones(2)
function PeerGREML.kernel_mul!(out, kernel::ChangingKernel, x, _)
    kernel.calls += 1
    out .= (kernel.calls == 1 ? 1.0 : 2.0) .* x
    return out
end

struct NegativeKernel <: PeerGREML.Kernel end
PeerGREML.kernel_size(::NegativeKernel) = 2
PeerGREML.kernel_workspace(::NegativeKernel) = nothing
PeerGREML.kernel_diagonal(::NegativeKernel) = ones(2)
PeerGREML.kernel_mul!(out, ::NegativeKernel, x, _) = (out .= .-x)

@testset "Preconditioned CG" begin
    ph, K = simulated(n=30, ng=18, markers=15, seed=13)
    n = 30
    V = 0.6 * dense_kernel(K) + 0.4 * I
    workspace = dmodel(ph, K).workspace.solver
    update_covariance!(workspace, [0.6, 0.4])
    x = randn(MersenneTwister(7), n)
    for rhs in (x, zeros(n), ph.y, -x)
        @test cg_solve(rhs, workspace; reltol=1e-11) ≈ V \ rhs rtol=1e-9 atol=1e-10
    end
    @test_throws ErrorException cg_solve(x, workspace; maxiter=1, reltol=1e-14)
    stats = Tuple{Int, Float64}[]
    cg_solve(ph.y, workspace; reltol=1e-11, on_solve=(i, r) -> push!(stats, (i, r)))
    reference_x, history = cg!(zeros(n), workspace.operator, ph.y; Pl=workspace.preconditioner,
                               reltol=1e-11, maxiter=2000, log=true, initially_zero=true)
    @test only(stats)[1] == niters(history) && only(stats)[2] <= 1e-11
    @test cg_solve(ph.y, workspace; reltol=1e-11, maxiter=niters(history)) ≈ reference_x rtol=1e-12
    zero_stats = Tuple{Int, Float64}[]
    @test iszero(cg_solve(zeros(n), workspace; on_solve=(i, r) -> push!(zero_stats, (i, r))))
    @test zero_stats == [(0, 0.0)]
    warm = V \ ph.y .+ 1e-7 .* x
    warm_stats = Tuple{Int, Float64}[]
    cg_solve!(warm, ph.y, workspace; reltol=1e-5, warm_start=true,
              on_solve=(i, r) -> push!(warm_stats, (i, r)))
    @test only(warm_stats)[1] == 0
    @test_throws ErrorException cg_solve!(zeros(n), ph.y, workspace; reltol=1e-14, maxiter=1, warm_start=true)
    events = []
    @test_throws ErrorException cg_solve(ph.y, workspace; reltol=1e-14, maxiter=1,
                                         on_cg=event -> push!(events, event))
    @test [e.stage for e in events] == [:start, :progress, :finished]
    @test !last(events).converged && last(events).iterations == 1

    # The recursive residual converges but the true residual does not.
    changing() = PeerGREML.SolverWorkspace(
        (VarianceBlock(ChangingKernel(0), I; effects=(:a,), start=[1.0]),), [1.0])
    calls = Tuple{Int, Float64}[]
    @test_throws ErrorException cg_solve([1.0, -1.0], changing(); reltol=1e-10,
                                         on_solve=(i, r) -> push!(calls, (i, r)))
    @test isempty(calls)
    @test_throws ErrorException cg_solve!([1.0, -1.0], [1.0, -1.0], changing(); reltol=1e-10,
                                          warm_start=true)

    # A covariance that is not positive definite stops at the first step, not at maxiter.
    indefinite = PeerGREML.SolverWorkspace(
        (VarianceBlock(NegativeKernel(), I; effects=(:a,), start=[1.0]),), [1.0])
    events = []
    @test_throws "not positive definite" cg_solve([1.0, -1.0], indefinite; on_cg=e -> push!(events, e))
    @test all(e -> e.iterations <= 1, events)
end

@testset "BLAS panel product of the packed kernel" begin
    # Missing calls, a last partial panel, and more columns than one panel has markers.
    snps = SnpArray(undef, 40, 2 * PeerGREML.PANEL_MARKERS + 37)
    rng = MersenneTwister(41)
    for j in axes(snps, 2), i in axes(snps, 1)
        snps[i, j] = i == mod1(j, 40) ? 0x00 : i == mod1(j + 1, 40) ? 0x03 : rand(rng, (0x00, 0x01, 0x02, 0x03))
    end
    W = SnpLinAlg{Float64}(snps; center=true, scale=true, impute=true)
    dense_W = convert(Matrix{Float64}, snps; center=true, scale=true, impute=true)
    selected = randn(rng, 40, 30)
    K = GenomicKernel(W, 1:40, 40)
    ws = kernel_workspace(K)
    packed, panels = zeros(40, 30), zeros(40, 30)
    PeerGREML.packed_gram!(packed, W, selected, ws)
    PeerGREML.panel_gram!(panels, W, selected, ws)
    @test packed ≈ dense_W * (dense_W' * selected) rtol=1e-12
    @test panels ≈ packed rtol=1e-12
    # The kernel chooses by batch width; both settings give the same product.
    always, never = GenomicKernel(W, 1:40, 40; panel_columns=1), GenomicKernel(W, 1:40, 40; panel_columns=typemax(Int))
    for X in (selected, selected[:, 1])
        @test relationship(always, X) ≈ relationship(never, X) rtol=1e-12
    end
    @test PeerGREML.use_panels(24, 24) == (BLAS.get_num_threads() >= Threads.nthreads())
    @test !PeerGREML.use_panels(23, 24)
    @test_throws ArgumentError GenomicKernel(W, 1:40, 40; panel_columns=0)
end

@testset "Batched CG matches separate solves" begin
    n = 36
    ph, K = simulated(n=n, ng=27, markers=20, seed=31)
    S = ring_exposure(n)
    workspace = smodel(ph, K, S).workspace.solver
    update_covariance!(workspace, [0.7, 0.3, 0.2, 0.6])
    Kd, Sd = dense_kernel(K), Matrix(S)
    V = 0.7 * Kd + 0.3 * Sd * Kd * Sd' + 0.2 * (Kd * Sd' + Sd * Kd) + 0.6 * I
    # Columns of different difficulty converge at different iterations; one is zero.
    B = hcat(ph.y, randn(MersenneTwister(1), n, 3), zeros(n), 1e-3 .* randn(MersenneTwister(2), n))
    batch_stats = Tuple{Int, Float64}[]
    events = []
    Xb = cg_solve(B, workspace; reltol=1e-10, on_solve=(i, r) -> push!(batch_stats, (i, r)),
                  on_cg=e -> push!(events, e))
    @test Xb ≈ V \ B rtol=1e-8 atol=1e-10
    for c in axes(B, 2)
        single = Tuple{Int, Float64}[]
        x = cg_solve(B[:, c], workspace; reltol=1e-10, on_solve=(i, r) -> push!(single, (i, r)))
        @test view(Xb, :, c) ≈ x rtol=1e-12 atol=1e-14
        @test batch_stats[c][1] == only(single)[1]
    end
    @test batch_stats[5] == (0, 0.0)
    @test length(unique(first.(batch_stats[1:4]))) > 1
    @test first(events).stage === :start && last(events).stage === :finished
    @test last(events).columns == 6 && last(events).converged
    @test last(events).iterations == maximum(first.(batch_stats))
    # Warm starts from the solution need no iterations; a too-tight cap fails the batch.
    warm_stats = Tuple{Int, Float64}[]
    cg_solve!(copy(Xb), B, workspace; reltol=1e-6, warm_start=true,
              on_solve=(i, r) -> push!(warm_stats, (i, r)))
    @test all(s -> s[1] == 0, warm_stats)
    @test_throws ErrorException cg_solve(B, workspace; reltol=1e-14, maxiter=2)
end

@testset "Dense genomic kernel" begin
    n = 36
    ph, K = simulated(n=n, ng=27, markers=20, seed=31)
    reordered = GenomicKernel(K.W, reverse(K.genotyped), n)
    for (kernel, name) in ((K, "packed"), (reordered, "reordered"),
                           (GenomicKernel(References.dense_genotypes(K.W), K.genotyped, n), "dense W"))
        @testset "$name" begin
            D = grm_kernel(kernel; block=7)  # several marker blocks, last one partial
            @test issymmetric(D.G) && D.G ≈ dense_kernel(kernel)[kernel.genotyped, kernel.genotyped]
            @test PeerGREML.kernel_diagonal(D) ≈ kernel_diagonal(kernel)
            X = randn(MersenneTwister(4), n, 3)
            @test relationship(D, X) ≈ relationship(kernel, X) rtol=1e-12
        end
    end
    # Missing calls are mean-imputed exactly as in the packed products.
    snps = SnpArray(undef, 5, 2)
    snps[:, 1] = UInt8[0, 1, 2, 3, 0]
    snps[:, 2] = UInt8[3, 2, 0, 1, 2]
    missing_K = GenomicKernel(SnpLinAlg{Float64}(snps; center=true, scale=true, impute=true), 1:5, 5)
    x5 = [0.5, -0.3, 0.7, 1.5, -1.0]
    @test relationship(grm_kernel(missing_K), x5) ≈ relationship(missing_K, x5) atol=1e-12

    @testset "Reusable GRM" begin
        ids = ["A","B","C","D","E"]
        W = References.dense_genotypes(missing_K.W)
        expected = W * W' / size(W, 2)
        for T in (Float32, Float64)
            # Budget permits exactly one marker per panel.
            budget = 25 * (T === Float32 ? 12 : 8) + 5 * 8
            grm = build_grm(snps; ids, eltype=T, memory_bytes=budget, metadata=Dict("QC" => "v1"))
            @test grm.G ≈ T.(expected)
            @test_throws ArgumentError build_grm(snps; ids, eltype=T, memory_bytes=budget-1)
            mktempdir() do dir
                restored = load_grm(save_grm(joinpath(dir, "grm.jld2"), grm))
                @test restored.ids == ids && restored.metadata["QC"] == "v1"
                K2 = DenseGenomicKernel(restored; level_ids=["B","D","F","A","E","C"])
                @test K2.G === restored.G
                rows = [4,1,6,2,5]
                full = Matrix{Float64}(I, 6, 6)
                full[rows, rows] = Float64.(grm.G)
                @test relationship(K2, Matrix{Float64}(I, 6, 6)) ≈ full
                @test kernel_diagonal(K2) == diag(full)
            end
        end
        imported = GRM(expected; ids)
        @test imported.G === expected
        @test_throws ArgumentError DenseGenomicKernel(imported; level_ids=ids[1:4])
        @test_throws ArgumentError DenseGenomicKernel(imported; level_ids=vcat(ids, ids[1]))
        @test_throws DimensionMismatch build_grm(W; ids=ids[1:4])
        @test_throws ArgumentError build_grm(W; ids, block=0)
        @test_throws ArgumentError GRM([1.0 0.5; 0.0 1.0]; ids=1:2)

        # The builder raises the process-wide BLAS thread count only while it runs.
        @test build_grm(snps; ids, blas_threads=2).G ≈ expected
        @test BLAS.get_num_threads() == 1

        part = subset_grm(imported, ["D", "A", "C"])
        @test part.G == expected[[4, 1, 3], [4, 1, 3]] && part.ids == ["D", "A", "C"]
        @test_throws ArgumentError subset_grm(imported, ["A", "F"])

        # Validation covers tiles away from the diagonal of a larger matrix.
        large = Matrix{Float64}(I, 600, 600)
        @test GRM(large; ids=1:600).G === large
        large[2, 590] = 0.5
        @test_throws ArgumentError GRM(large; ids=1:600)
        large[590, 2] = 0.5
        @test GRM(large; ids=1:600).G === large
        large[3, 580] = large[580, 3] = Inf
        @test_throws ArgumentError GRM(large; ids=1:600)
    end

    single = grm_kernel(K; eltype=Float32)
    @test eltype(single.G) == Float32
    X = randn(MersenneTwister(5), n, 2)
    @test relationship(single, X) ≈ relationship(K, X) rtol=1e-6
    # Float64 arithmetic on Float32 storage: fits with the default CG tolerance (1e-6).
    # 1,100 genotyped exceeds one panel of columns, so the panel loop is exercised.
    ph_big, K_big = simulated(n=1200, ng=1100, markers=300, seed=12)
    D64, D32 = grm_kernel(K_big), grm_kernel(K_big; eltype=Float32)
    # 1,100 individuals span several tiles of the threaded symmetrization.
    @test issymmetric(D64.G) && D64.G ≈ dense_kernel(K_big)[K_big.genotyped, K_big.genotyped]
    @test D32.G == Float32.(D64.G)
    @test size(D32.G, 2) > PeerGREML.DENSE_PANEL
    X_big = randn(MersenneTwister(13), 1200, 3)
    @test relationship(D32, X_big) ≈ relationship(D64, X_big) rtol=1e-6
    solver32 = AIREMLSolver(nprobes=8, seed=1)
    fit32 = fit!(dmodel(ph_big, D32), solver32)
    fit64 = fit!(dmodel(ph_big, D64), solver32)
    @test fit32.status === :converged
    @test fit32.parameters ≈ fit64.parameters rtol=1e-5

    # Same scores, AI and fit as the packed kernel; the probes are identical.
    S = ring_exposure(n)
    D = grm_kernel(K)
    probes = Float64.(2 .* rand(MersenneTwister(6), Bool, n, 8) .- 1)
    theta = [0.7, 0.3, 0.2, 0.6]
    packed = score_ai!(smodel(ph, K, S).workspace, ph, theta, probes; reltol=1e-11)
    dense = score_ai!(smodel(ph, D, S).workspace, ph, theta, probes; reltol=1e-11)
    @test dense.score ≈ packed.score rtol=1e-9
    @test dense.ai ≈ packed.ai rtol=1e-9
    solver = AIREMLSolver(nprobes=16, seed=2, cg_reltol=1e-10)
    @test fit!(smodel(ph, D, S), solver).parameters ≈ fit!(smodel(ph, K, S), solver).parameters rtol=1e-6

    mktempdir() do dir
        result = save_results(snapshot(fit!(dmodel(ph, K), AIREMLSolver(nprobes=4, maxiter=50))),
                              joinpath(dir, "result.jld2"))
        @test_throws ArgumentError load_grm(result)
    end
end

@testset "Trace probes" begin
    expected = sqrt(3) .* Matrix{Float64}(I, 3, 3)
    y = [0.2, 1.0, -0.5]
    # The right-hand sides are [y probes X]: the columns of X share the first CG batch.
    X = [1.0 0.3; 1.0 -0.2; 1.0 0.9]
    ph = Phenotypes(y, X)
    @test PeerGREML.ProbeSolves(ph, AIREMLSolver(trace=:exact)).rhs == hcat(y, expected, X)
    solver = AIREMLSolver(seed=73, nprobes=17)
    legacy = Float64.(2 .* rand(MersenneTwister(73), Bool, length(y), 17) .- 1)
    solves = PeerGREML.ProbeSolves(ph, solver)
    @test solves.rhs == hcat(y, legacy, X) == PeerGREML.ProbeSolves(ph, legacy).rhs
    @test PeerGREML.nprobes(solves) == 17 && PeerGREML.probe_columns(solves) == 2:18
    @test PeerGREML.fixed_columns(solves) == 19:20
    # Solutions are kept apart from the projections only for warm starts.
    @test !PeerGREML.keeps_solutions(solves)
    @test PeerGREML.keeps_solutions(PeerGREML.ProbeSolves(ph, AIREMLSolver(cg_warm_start=true)))
    @test trace_probes(3, AIREMLSolver(trace=:exact)) == expected
    for n in (16_385, typemax(Int))
        @test_throws ArgumentError trace_probes(n, AIREMLSolver(trace=:exact))
    end
    @test_throws ArgumentError trace_probes(-1, AIREMLSolver())
    @test_throws ArgumentError trace_probes(3, AIREMLSolver(trace=:unknown))
    probes = trace_probes(16_385, AIREMLSolver(trace=:stochastic, nprobes=1))
    @test size(probes) == (16_385, 1) && all(x -> x == -1 || x == 1, probes)
    small_ph, small_K = simulated(n=3, ng=2, markers=4, seed=3)
    signs = Float64[isodd(k >> (i - 1)) ? 1 : -1 for i in 1:3, k in 0:7]
    model = dmodel(small_ph, small_K)
    by_sign = copy(score_ai!(model.workspace, small_ph, [0.6, 0.4], signs).score)
    by_basis = score_ai!(model.workspace, small_ph, [0.6, 0.4], exact_probes(3)).score
    @test by_sign ≈ by_basis atol=1e-8
end
