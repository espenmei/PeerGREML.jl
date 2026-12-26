@testset "Direct model against GREMLModels.jl" begin
    for (ng, seed) in ((90, 42), (120, 21))
        ph, K = simulated(n=120, ng=ng, markers=60, seed=seed)
        model = fit!(dmodel(ph, K), AIREMLSolver(trace=:exact, tol=1e-6, cg_reltol=1e-10))
        @test model.status === :converged
        reference = References.gremlmodels_fit(ph, K)
        @test model.parameters ≈ reference.δ rtol=1e-4 atol=1e-5
        @test model.beta ≈ reference.β rtol=1e-5 atol=1e-6
        @test abs(References.gremlmodels_objective(ph, K, model.parameters) -
                  References.gremlmodels_objective(ph, K, reference.δ)) < 1e-7
    end
end

@testset "Regression against the prototype implementation" begin
    # Prototype estimates (natural-scale half AI steps, tol=1e-4) on identical data lie
    # within the tolerance of the optimum; compare with a tightly converged fit.
    ph, K = simulated(n=200, ng=150, markers=100, seed=42)
    model = fit!(dmodel(ph, K), AIREMLSolver(trace=:exact, tol=1e-8))
    @test model.status === :converged
    @test model.parameters ≈ [0.5441677000706102, 0.43122129932615394] rtol=1e-4

    n = 36
    _, K = simulated(n=n, ng=27, markers=20, seed=31)
    S = ring_exposure(n)
    Kd, Sd = dense_kernel(K), Matrix(S)
    V = 0.7 * Kd + 0.3 * Sd * Kd * Sd' + 0.2 * (Kd * Sd' + Sd * Kd) + 0.6 * I
    ph = Phenotypes(draw_outcome(V, 33))
    model = fit!(smodel(ph, K, S), AIREMLSolver(trace=:exact, tol=1e-8, cg_reltol=1e-11))
    @test model.status === :converged
    @test model.parameters ≈ [0.8238874655002134, 0.14775072481925758,
                              0.2872591838420517, 0.5395397569344655] rtol=1e-4
end

@testset "Boundary starts and scale invariance" begin
    ph, K = simulated(n=200, ng=150, markers=100, seed=42)
    reference = fit!(dmodel(ph, K), AIREMLSolver(trace=:exact))
    # A zero starting variance is floored just inside. With the residual variance at its
    # optimum given that zero, only the capped upward step on the direct variance moves,
    # and it must not be mistaken for convergence.
    y0 = ph.y .- sum(ph.y) / length(ph.y)
    from_zero = fit!(dmodel(ph, K), AIREMLSolver(trace=:exact); start=[0.0, sum(abs2, y0) / (length(y0) - 1)])
    @test from_zero.status === :converged
    @test from_zero.parameters ≈ reference.parameters rtol=1e-3
    # Rescaling y by c scales the variances by c² with an identical path.
    c = 1e-5
    scaled = fit!(GREMLModel(Phenotypes(c .* ph.y, ph.X), VarianceBlock(K, I; effects=(:direct,))),
                  AIREMLSolver(trace=:exact); start=c^2 .* [0.5, 0.5])
    @test scaled.parameters ≈ c^2 .* reference.parameters rtol=1e-6
    @test length(scaled.history) == length(reference.history)
    # With single-effect blocks only the caps on log L bound a variance change, at exactly
    # a factor of 5: rounding at the cap must not halve the step.
    far = fit!(dmodel(ph, K), AIREMLSolver(trace=:exact); start=[1e-6, 1e4])
    @test far.status === :converged && any(d -> !isempty(d.capped), far.diagnostics)
    @test all(d -> d.halvings == 0, far.diagnostics)
    @test far.parameters ≈ reference.parameters rtol=1e-3

    n = 36
    _, K = simulated(n=n, ng=27, markers=20, seed=31)
    S = ring_exposure(n)
    Kd, Sd = dense_kernel(K), Matrix(S)
    V = 0.7 * Kd + 0.3 * Sd * Kd * Sd' + 0.2 * (Kd * Sd' + Sd * Kd) + 0.6 * I
    ph = Phenotypes(draw_outcome(V, 33))
    solver = AIREMLSolver(trace=:exact, cg_reltol=1e-11)
    interior = fit!(smodel(ph, K, S), solver)
    from_boundary = fit!(smodel(ph, K, S), solver; start=[0.7, 0.3, sqrt(0.21), 0.6])
    @test from_boundary.status === :converged
    @test from_boundary.parameters ≈ interior.parameters rtol=1e-3
end

@testset "Model lifecycle, callbacks and warm starts" begin
    ph, K = simulated(n=120, ng=90, markers=60, seed=42)
    # Estimates are compared to 1e-8 below, tighter than the default CG tolerance resolves.
    solver = AIREMLSolver(trace=:stochastic, nprobes=32, seed=1, cg_reltol=1e-9)
    model = dmodel(ph, K)
    workspace = model.workspace
    @test_throws ArgumentError fit!(model, AIREMLSolver(tol=Inf))
    @test_throws ArgumentError snapshot(model)
    @test fit!(model, solver) === model
    @test model.status === :converged
    estimate, beta, history = copy(model.parameters), copy(model.beta), copy(model.history)
    V = model.parameters[1] * dense_kernel(K) + model.parameters[2] * I
    @test beta ≈ (ph.X' * (V \ ph.X)) \ (ph.X' * (V \ ph.y)) rtol=1e-8
    failed_log = IOBuffer()
    @test_throws ErrorException fit!(model, AIREMLSolver(cg_maxiter=1, verbose=true); io=failed_log)
    failed_output = String(take!(failed_log))
    @test occursin("NOT CONVERGED", failed_output) && occursin("AI-REML FAILED", failed_output)
    @test model.status === :failed && model.parameters == estimate && model.beta == beta
    fit!(model, solver)
    @test model.workspace === workspace && model.parameters == estimate && model.history == history
    fit!(model, solver; start=:current)
    @test model.status === :converged && length(model.history) == 1
    @test_throws ArgumentError fit!(model, solver; start=[0.5, -0.1])
    @test_throws "start must be" fit!(model, solver; start=:inital)

    solves = Tuple{Int, Float64}[]
    records = PeerGREML.AIIteration[]
    logbuf = IOBuffer()
    fit!(model, AIREMLSolver(trace=:stochastic, nprobes=32, seed=1, cg_reltol=1e-9, verbose=true); start=:current,
         on_solve=(i, r) -> push!(solves, (i, r)), on_iteration=r -> push!(records, r), io=logbuf)
    output = String(take!(logbuf))
    lines = filter(!isempty, split(output, '\n'))
    @test all(line -> occursin(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] ", line), lines)
    starts = filter(line -> occursin("right-hand sides started", line), lines)
    finished = filter(line -> occursin(r": converged after \d+-\d+ CG iterations", line), lines)
    # Two batches per AI iteration: y with 32 probes and X (p = 1), then one AI column (q = 2, the last is derived).
    @test length(starts) == length(finished) == 2 && length(solves) == 35
    @test occursin("AI-REML iteration 1, X, y and 32 probes: 34 right-hand sides started", starts[1])
    @test occursin("AI-REML iteration 1, AI columns: 1 right-hand sides started", starts[2])
    @test occursin("35 CG solves per iteration in 2 batches", output)
    first_batch = first.(solves[1:34])
    @test occursin("after $(minimum(first_batch))-$(maximum(first_batch)) CG iterations", finished[1])
    for text in ("AI-REML started", "block 1: effects=direct; kernel genomic", "AI-REML iteration 1/100 finished",
                 "peak memory", "direct_variance", "convergence criterion", "AI-REML converged after 1 iterations")
        @test occursin(text, output)
    end
    @test records == model.history

    warmed = fit!(dmodel(ph, K), AIREMLSolver(trace=:stochastic, nprobes=32, seed=1, cg_reltol=1e-9, cg_warm_start=true))
    @test warmed.status === :converged
    @test warmed.parameters ≈ estimate rtol=1e-7 atol=1e-8
    @test warmed.beta ≈ beta rtol=1e-7
end

@testset "Social model fitting" begin
    n = 36
    _, K = simulated(n=n, ng=27, markers=20, seed=31)
    S = ring_exposure(n)
    Kd, Sd = dense_kernel(K), Matrix(S)
    V = 0.7 * Kd + 0.3 * Sd * Kd * Sd' + 0.2 * (Kd * Sd' + Sd * Kd) + 0.6 * I
    ph = Phenotypes(draw_outcome(V, 33))
    model = smodel(ph, K, S)
    @test_throws ArgumentError fit!(model, AIREMLSolver(); start=[0.7, 0.3, 0.5, 0.6])
    fit!(model, AIREMLSolver(trace=:exact, cg_reltol=1e-11))
    @test model.status === :converged
    Σ = Dict(effect_covariances(model))
    @test isposdef(Σ[[:direct, :social]]) && Σ[[:residual]][1] > 0
    @test Σ[[:direct, :social]][1, 2] == model.parameters[3]
    warm = fit!(smodel(ph, K, S), AIREMLSolver(trace=:exact, cg_reltol=1e-11, cg_warm_start=true))
    @test warm.parameters ≈ model.parameters rtol=1e-7
    @test warm.beta ≈ model.beta rtol=1e-7

    two_fixed = Phenotypes(ph.y, hcat(ph.X, randn(MersenneTwister(45), n)))
    for (data, probes) in ((ph, exact_probes(n)),
                           (two_fixed, Float64.(2 .* rand(MersenneTwister(44), Bool, n, 8) .- 1)))
        cold, hot = smodel(data, K, S), smodel(data, K, S)
        solves = PeerGREML.ProbeSolves(data, probes; warm_start=true)
        @test_throws ArgumentError score_ai!(hot.workspace, data, [0.7, 0.3, 0.2, 0.6],
                                             PeerGREML.ProbeSolves(data, probes); warm_start=true)
        for theta in ([0.7, 0.3, 0.2, 0.6], [0.7, 0.3, -0.2, 0.6], [0.7, 0.3, 0.2, 0.6])
            c = score_ai!(cold.workspace, data, theta, probes; reltol=1e-10)
            h = score_ai!(hot.workspace, data, theta, solves; reltol=1e-10, warm_start=true)
            @test h.score ≈ c.score atol=1e-8 rtol=1e-8
            @test h.ai ≈ c.ai atol=1e-8 rtol=1e-8
            @test hot.workspace.beta ≈ cold.workspace.beta atol=1e-9 rtol=1e-8
        end
    end

    tracked = smodel(ph, K, S)
    logger = Test.TestLogger()
    logbuf = IOBuffer()
    with_logger(logger) do
        fit!(tracked, AIREMLSolver(trace=:exact, maxiter=1, cg_reltol=1e-11, verbose=true); io=logbuf)
    end
    output = String(take!(logbuf))
    starts = filter(line -> occursin("right-hand sides started", line), split(output, '\n'))
    # Two batches in the one AI iteration; the fit ends at the point it evaluated.
    @test length(starts) == 2
    @test occursin("correlation direct-social", output) && occursin("WITHOUT converging", output)
    @test tracked.status === :iteration_limit
    @test tracked.parameters == only(tracked.history).parameters
    @test tracked.score == only(tracked.history).score
    @test only(tracked.diagnostics).next_parameters != tracked.parameters
    @test count(log -> log.message == "AI-REML did not converge", logger.logs) == 1

    # Covariance steps are judged relative to sqrt(σ_d σ_s); scaling by |σ_ds| itself
    # (the prototype rule) needs 23 fixed half steps here for the same estimates.
    _, K60 = simulated(n=60, ng=50, markers=40, seed=31)
    K60d, S60 = dense_kernel(K60), Matrix(ring_exposure(60))
    V60 = 0.7 * K60d + 0.3 * S60 * K60d * S60' + 0.6 * I
    zero_cov = fit!(smodel(Phenotypes(draw_outcome(V60, 27)), K60, ring_exposure(60)),
                    AIREMLSolver(trace=:exact, cg_reltol=1e-11, step=0.5, adaptive_step=false))
    @test zero_cov.status === :converged && length(zero_cov.history) == 20
    @test zero_cov.parameters[3] ≈ 0.174 atol=1e-3
    adaptive = fit!(smodel(Phenotypes(draw_outcome(V60, 27)), K60, ring_exposure(60)),
                    AIREMLSolver(trace=:exact, cg_reltol=1e-11))
    @test adaptive.status === :converged && length(adaptive.history) < 20
    @test adaptive.parameters ≈ zero_cov.parameters rtol=1e-3

    # REML optima on the boundary (direct-social correlation ±1), where the prototype's
    # natural-scale steps failed to find a positive-definite update. Seed 15 heads towards
    # σ_direct -> 0, which needs consistent off-diagonal Cholesky steps.
    for (seed, expected) in ((2, [0.7965, 0.1482, 0.3436, 0.5917]), (15, [0.04437, 0.9406, 0.2043, 0.9896]))
        boundary = fit!(smodel(Phenotypes(draw_outcome(V60, seed)), K60, ring_exposure(60)),
                        AIREMLSolver(trace=:exact, cg_reltol=1e-11))
        θ = boundary.parameters
        @test boundary.status === :converged
        @test abs(θ[3]) / sqrt(θ[1] * θ[2]) ≈ 1 atol=1e-4
        @test θ ≈ expected rtol=2e-3
        # Converged, but not an interior estimate: the saved fit says so.
        result = snapshot(boundary)
        @test near_boundary(result) == [[:direct, :social]]
        @test occursin("ON THE BOUNDARY", sprint(show, MIME("text/plain"), result))
    end

    # A start far from the optimum (previously diverged when only the log-diagonal steps
    # were capped) must reach the same estimates.
    far = fit!(smodel(Phenotypes(draw_outcome(V60, 2)), K60, ring_exposure(60)),
               AIREMLSolver(trace=:exact, cg_reltol=1e-11); start=[50.0, 50.0, -40.0, 50.0])
    @test far.status === :converged
    @test far.parameters ≈ [0.7965, 0.1482, 0.3436, 0.5917] rtol=2e-3
end

@testset "Extended model: genomic effect plus group environment" begin
    n = 120
    _, K = simulated(n=n, ng=100, markers=60, seed=8)
    groups = repeat(1:30, inner=4)
    Zg, levels = group_incidence(groups)
    @test levels == 1:30
    V = 0.5 * dense_kernel(K) + 0.4 * Matrix(Zg) * Matrix(Zg)' + 0.5 * I
    ph = Phenotypes(draw_outcome(V, 9))
    model = GREMLModel(ph, VarianceBlock(K, I; effects=(:direct,)), VarianceBlock(I, Zg; effects=(:group,)))
    fit!(model, AIREMLSolver(trace=:exact, cg_reltol=1e-10))
    @test model.status === :converged
    @test parameter_names(model) == ["direct_variance", "group_variance", "residual_variance"]
    @test all(>(0), model.parameters)
    @test maximum(abs, last(model.history).score) < 1e-2
    duplicated = GREMLModel(ph, VarianceBlock(I, Zg; effects=(:a,)), VarianceBlock(I, Zg; effects=(:b,)))
    @test_throws "not be identifiable" fit!(duplicated, AIREMLSolver(trace=:exact))
    @test duplicated.status === :failed
end

@testset "ranef: BLUPs of general models" begin
    n = 60
    _, K = simulated(n=n, ng=50, markers=40, seed=8)
    Kd, S = dense_kernel(K), Matrix(ring_exposure(n))
    Zg, _ = group_incidence(repeat(1:15, inner=4))
    Zd = Matrix(Zg)
    ph = Phenotypes(draw_outcome(0.5 * Kd + 0.3 * S * Kd * S' + 0.1 * (Kd * S' + S * Kd) +
                                 0.4 * Zd * Zd' + 0.5 * I, 5))
    model = GREMLModel(ph, VarianceBlock(K, I, S; effects=(:direct, :social)),
                       VarianceBlock(I, Zg; effects=(:group,)))
    @test_throws ArgumentError ranef(model)
    fit!(model, AIREMLSolver(trace=:exact, cg_reltol=1e-12))
    u = ranef(model)
    @test keys(u) == (:direct, :social, :group, :residual)
    d, s, σ2g, σ2e = model.parameters[[1, 2, 4, 5]]
    cds = model.parameters[3]
    V = d * Kd + s * S * Kd * S' + cds * (Kd * S' + S * Kd) + σ2g * Zd * Zd' + σ2e * I
    r = V \ (ph.y - ph.X * model.beta)
    @test u.direct ≈ d * Kd * r + cds * Kd * S' * r rtol=1e-6
    @test u.social ≈ cds * Kd * r + s * Kd * S' * r rtol=1e-6
    @test u.group ≈ σ2g * Zd' * r rtol=1e-6
    @test u.residual ≈ σ2e * r rtol=1e-6
end

@testset "marker_effects: SNP backsolve and genomic values" begin
    n = 60
    _, K = simulated(n=n, ng=50, markers=40, seed=12)
    Kd, S = dense_kernel(K), ring_exposure(n)
    Sd = Matrix(S)
    ph = Phenotypes(draw_outcome(0.6 * Kd + 0.2 * Sd * Kd * Sd' +
                                 0.1 * (Kd * Sd' + Sd * Kd) + 0.5 * I, 7))
    solver = AIREMLSolver(trace=:exact, cg_reltol=1e-11)

    @test_throws ArgumentError marker_effects(smodel(ph, K, S))  # must be fitted first
    model = fit!(smodel(ph, K, S), solver)
    W, u, me = References.dense_genotypes(K.W), ranef(model), marker_effects(model)

    # Streamed genomic kernel: one length-m vector per genomic effect, and W â reproduces
    # the ranef genetic values on the genotyped individuals (Strandén & Garrick backsolve).
    @test keys(me) == (:direct, :social)
    @test length(me.direct) == size(W, 2) == 40
    @test W * me.direct ≈ u.direct[K.genotyped] rtol=1e-6
    @test W * me.social ≈ u.social[K.genotyped] rtol=1e-6

    # genomic_values reproduces in-sample values and checks its dimensions.
    @test genomic_values(me.direct, W) ≈ u.direct[K.genotyped] rtol=1e-6
    @test_throws DimensionMismatch genomic_values(me.direct, W[:, 1:(end - 1)])

    # Dense GRM fit: markers must be re-supplied, verified, and give the same effects.
    Kg = grm_kernel(K)
    model_d = fit!(smodel(ph, Kg, S), solver)
    me_d = marker_effects(model_d, K.W)
    u_d = ranef(model_d)
    @test W * me_d.direct ≈ u_d.direct[Kg.genotyped] rtol=1e-6
    @test me_d.direct ≈ me.direct rtol=1e-5
    @test me_d.social ≈ me.social rtol=1e-5
    @test_throws ArgumentError marker_effects(model_d)                       # needs markers
    @test_throws ArgumentError marker_effects(model_d, randn(MersenneTwister(2), size(K.W)...))
    @test_throws DimensionMismatch marker_effects(model_d, W[1:(end - 1), :])

    # A model with no genomic block has no marker effects.
    Zg, _ = group_incidence(repeat(1:15, inner=4))
    group_model = fit!(GREMLModel(ph, VarianceBlock(I, Zg; effects=(:group,))), solver)
    @test_throws ArgumentError marker_effects(group_model)
end

@testset "Group exposure applied through group totals" begin
    n = 60
    _, K = simulated(n=n, ng=50, markers=40, seed=31)
    Kd = dense_kernel(K)
    # Unequal group sizes in arbitrary order, with one singleton.
    groups = shuffle(MersenneTwister(8), vcat(fill("a", 7), fill("b", 2), fill("c", 30), fill("d", 20), ["e"]))
    X, U = randn(MersenneTwister(9), n, 5), randn(MersenneTwister(10), n, 5)
    for weights in (:sum, :mean)
        exposure, S = GroupExposure(groups; weights), group_exposure(groups; weights)
        @test sparse(exposure) == S && issymmetric(S)
        @test PeerGREML.tmul!(zeros(n, 5), exposure, X) ≈ S' * X
        @test PeerGREML.mul_add!(copy(X), exposure, U, 0.3) ≈ X + 0.3 * S * U
        @test PeerGREML.mul_add!(X[:, 1], exposure, U[:, 2], -2.0) ≈ X[:, 1] - 2 * S * U[:, 2]
        V = 0.7 * Kd + 0.3 * S * Kd * S' + 0.2 * (Kd * S' + S * Kd) + 0.6 * I
        ph = Phenotypes(draw_outcome(Matrix(V), 12))
        structured, stored = smodel(ph, K, exposure), smodel(ph, K, S)
        @test structured.workspace.solver.preconditioner.diag ≈ stored.workspace.solver.preconditioner.diag
        theta = [0.7, 0.3, 0.2, 0.6]
        a = score_ai!(structured.workspace, ph, theta, exact_probes(n); reltol=1e-11)
        components = [Kd, Matrix(S * Kd * S'), Matrix(Kd * S' + S * Kd), Matrix{Float64}(I, n, n)]
        score, ai = References.score_ai(Matrix(V), ph.X, ph.y, components)
        @test a.score ≈ score rtol=1e-8 atol=1e-8
        @test a.ai ≈ ai rtol=1e-8 atol=1e-8
        solver = AIREMLSolver(trace=:exact, cg_reltol=1e-11)
        @test fit!(structured, solver).parameters ≈ fit!(stored, solver).parameters rtol=1e-6
        @test occursin("weights=$weights", snapshot(structured).blocks[1].incidences[2])
    end
    @test_throws ArgumentError GroupExposure(groups; weights=:unknown)
    @test_throws DimensionMismatch smodel(Phenotypes(randn(n)), K, GroupExposure(groups[1:(n - 1)]; weights=:sum))
end

@testset "Direct model against the spectral REML reference" begin
    ph0, K = simulated(n=120, ng=90, markers=60, seed=42)
    ph = Phenotypes(ph0.y, hcat(ph0.X, randn(MersenneTwister(9), 120)))
    exact = References.spectral_fit(References.spectral_data(ph, K))
    model = fit!(dmodel(ph, K), AIREMLSolver(trace=:exact, tol=1e-8, cg_reltol=1e-11))
    @test model.status === :converged
    @test model.parameters ≈ exact.parameters rtol=1e-5
    @test model.beta ≈ exact.beta rtol=1e-5
end

@testset "A variance settled at zero ends the fit" begin
    # No genetic variance in the outcome, and an estimate on the boundary. The log-Cholesky
    # factor only approaches zero, a factor of 5 per iteration; the fit ends once the
    # variance is negligible and its score still points to zero (it took 20 iterations
    # to reach 1e-11 before).
    ph, K = simulated(n=120, ng=120, markers=60, genetic_var=0.0, residual_var=1.0, seed=4)
    model = fit!(dmodel(ph, K), AIREMLSolver(trace=:exact, cg_reltol=1e-11))
    @test model.status === :converged && length(model.history) <= 8
    @test 0 < model.parameters[1] < 1e-4 * model.parameters[2] && model.score[1] < 0
    @test near_boundary(snapshot(model)) == [[:direct]]
    # The other parameters are at the estimates of the model without the effect.
    @test model.parameters[2] ≈ sum(abs2, ph.y .- sum(ph.y) / 120) / 119 rtol=1e-3
    @test abs(model.score[2]) < 1e-2

    # Settled: a variance below the limit with a negative score, and its covariances.
    social = smodel(ph, K, ring_exposure(120))
    settled(theta, score) = PeerGREML.settled_at_zero(social, theta, score, 1e-4)
    @test settled([0.5, 1e-5, 1e-3, 0.5], [0.1, -2.0, 0.3, 0.0]) == [false, true, true, false]
    @test !any(settled([0.5, 1e-5, 1e-3, 0.5], [0.1, 2.0, 0.3, 0.0]))    # it is to grow again
    @test !any(settled([0.5, 1e-3, 1e-3, 0.5], [0.1, -2.0, 0.3, 0.0]))   # not yet negligible
end
