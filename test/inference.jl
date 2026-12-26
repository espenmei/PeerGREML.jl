@testset "Monte Carlo error of the estimates" begin
    n = 150
    ph, K = simulated(n=n, ng=n, markers=80, seed=7)
    Kd = dense_kernel(K)
    components = [Kd, Matrix{Float64}(I, n, n)]

    # The trace is the mean over the probes of z'P dV_j z, and its covariance their
    # sample covariance divided by their number.
    theta = [0.6, 0.4]
    V = sum(theta .* components)
    Vinv = inv(Symmetric(V))
    P = Vinv - Vinv * ph.X * ((ph.X' * Vinv * ph.X) \ (ph.X' * Vinv))
    Z = Float64.(2 .* rand(MersenneTwister(3), Bool, n, 8) .- 1)
    terms = [dot(Z[:, c], P * components[j] * Z[:, c]) for c in 1:8, j in 1:2]
    centre = sum(terms; dims=1) ./ 8
    stats = score_ai!(dmodel(ph, K).workspace, ph, theta, Z; reltol=1e-11)
    @test stats.traces ≈ vec(centre) rtol=1e-8
    @test stats.trace_covariance ≈ (terms .- centre)' * (terms .- centre) ./ (8 * 7) rtol=1e-7
    one_probe = score_ai!(dmodel(ph, K).workspace, ph, theta, Z[:, 1:1]; reltol=1e-11)
    @test iszero(one_probe.trace_covariance)

    # Predicted from one fit, against the spread of the estimates over seeds.
    fits = [fit!(dmodel(ph, K), AIREMLSolver(nprobes=12, seed=seed, tol=1e-8, cg_reltol=1e-10))
            for seed in 1:40]
    @test all(model -> model.status === :converged, fits)
    estimates = reduce(hcat, [model.parameters for model in fits])
    centre = sum(estimates; dims=2) ./ 40
    spread = sqrt.(vec(sum(abs2, estimates .- centre; dims=2)) ./ 39)
    predicted = sum(monte_carlo_errors(model) for model in fits) ./ 40
    @test all(x -> 0.7 < x < 1.4, predicted ./ spread)
    result = snapshot(first(fits))
    @test result.score_covariance == first(fits).score_covariance
    @test monte_carlo_errors(result) == monte_carlo_errors(first(fits))
    @test all(monte_carlo_errors(result) .< standard_errors(result).parameters)
    shown = sprint(show, MIME("text/plain"), result)
    @test occursin("Monte Carlo error from 12 trace probes: at most", shown)
    mktempdir() do dir
        restored = load_results(save_results(result, joinpath(dir, "result.jld2")))
        @test restored.score_covariance == result.score_covariance
    end

    # Unit-vector probes give the trace exactly.
    exact = fit!(dmodel(ph, K), AIREMLSolver(trace=:exact))
    @test iszero(exact.score_covariance) && iszero(monte_carlo_errors(exact))
    @test !occursin("Monte Carlo", sprint(show, MIME("text/plain"), snapshot(exact)))
    unfitted = dmodel(ph, K)
    @test all(isnan, unfitted.score_covariance)
    @test_throws ArgumentError monte_carlo_errors(unfitted)
end

@testset "Results saved before the Monte Carlo covariance" begin
    v5 = load_results(joinpath(@__DIR__, "reference", "result_v5.jld2"))
    @test v5.status === :converged && v5.fixed_names == ["intercept"]
    @test v5.solver == AIREMLSolver(nprobes=16, seed=5)
    @test loglikelihood(v5) ≈ -78.2741199669872 && v5.loglikelihood.nprobes == 16
    @test v5.metadata == Dict("trait" => "simulated")
    @test isempty(v5.score_covariance) && all(>(0), standard_errors(v5).parameters)
    @test_throws ArgumentError monte_carlo_errors(v5)
    @test !occursin("Monte Carlo error from", sprint(show, MIME("text/plain"), v5))
end

@testset "Inference on a model, and the generic verbs for fixed effects" begin
    n = 60
    _, K = simulated(n=n, ng=50, markers=40, seed=31)
    S = ring_exposure(n)
    Kd, Sd = dense_kernel(K), Matrix(S)
    V = 0.7 * Kd + 0.3 * Sd * Kd * Sd' + 0.2 * (Kd * Sd' + Sd * Kd) + 0.6 * I
    X = hcat(ones(n), randn(MersenneTwister(2), n))
    y = draw_outcome(V, 27) .+ 0.5 .* X[:, 2]
    ph = Phenotypes(y, X; names=["intercept", "x"])
    model = smodel(ph, K, S)
    @test_throws ArgumentError standard_errors(model)
    @test_throws ArgumentError coef(model)
    fit!(model, AIREMLSolver(nprobes=16, seed=1))
    result = snapshot(model)

    # What works on a result works on the fitted model.
    @test parameter_covariance(model) == parameter_covariance(result)
    @test standard_errors(model) == standard_errors(result)
    @test monte_carlo_errors(model) == monte_carlo_errors(result)
    @test correlations(model) == correlations(result)
    @test near_boundary(model) == near_boundary(result)
    @test confint(model; level=0.9) == confint(result; level=0.9)
    g(θ) = θ[1] / (θ[1] + θ[4])
    @test delta_method(model, g) == delta_method(result, g)

    for x in (model, result)
        @test coef(x) == model.beta && vcov(x) == model.beta_covariance
        @test stderror(x) == standard_errors(result).beta
        @test nobs(x) == n && dof_residual(x) == n - 2
    end
    @test coef(model) !== model.beta && vcov(model) !== model.beta_covariance
    @test residuals(model) ≈ ranef(model).residual
    @test fitted(model) + residuals(model) ≈ y
    # Fitted values are the fixed effects plus the predicted random effects.
    u = ranef(model)
    @test fitted(model) ≈ X * coef(model) + u.direct + S * u.social rtol=1e-6
    StatsAPI = Base.loaded_modules[Base.PkgId(Base.UUID("82ae8749-77ed-4fe6-ae5f-f523153014b0"), "StatsAPI")]
    for name in (:coef, :vcov, :stderror, :nobs, :dof_residual, :residuals, :fitted)
        @test getfield(PeerGREML, name) === getfield(StatsAPI, name)
    end

    # The columns of X are named with the phenotypes; a snapshot may relabel them.
    @test result.fixed_names == ["intercept", "x"]
    @test snapshot(model; fixed_names=["a", "b"]).fixed_names == ["a", "b"]
    @test Phenotypes(y).names == ["intercept"] && Phenotypes(y, X).names == ["X[1]", "X[2]"]
    @test isempty(Phenotypes(y; absorb=first(group_incidence(repeat(1:6, 10)))).names)
    @test_throws ArgumentError Phenotypes(y, X; names=["x"])
    @test_throws ArgumentError Phenotypes(y, X; names=["x", "x"])
end

@testset "The last AI column is derived from the others" begin
    n = 60
    ph, K = simulated(n=n, ng=50, markers=40, seed=31)
    Kd = dense_kernel(K)
    components = [Kd, Matrix{Float64}(I, n, n)]
    model = dmodel(ph, K)
    # A residual variance too small to divide by: every column is solved.
    for (theta, columns) in (([0.7, 0.4], 1), ([0.7, 5e-4], 2))
        solved = Ref(0)
        stats = score_ai!(model.workspace, ph, theta, exact_probes(n); reltol=1e-9,
                          on_solve=(_, _) -> solved[] += 1)
        @test solved[] == 1 + n + 1 + columns
        score, ai = References.score_ai(sum(theta .* components), ph.X, ph.y, components)
        @test stats.score ≈ score rtol=1e-5 atol=1e-6
        @test stats.ai ≈ ai rtol=1e-5
    end
end
