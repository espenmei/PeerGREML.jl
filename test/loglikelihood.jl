"""Dense restricted log-likelihood of `y` with covariance `V` and design `X`."""
function dense_loglikelihood(V, X, y)
    n, p = size(X)
    Vi = inv(Symmetric(V))
    G = Symmetric(X' * Vi * X)
    P = Vi - Vi * X * (G \ (X' * Vi))
    return -0.5 * (logdet(Symmetric(V)) + logdet(G) + dot(y, P * y) + (n - p) * log(2π))
end

"""The same with the columns of `W` absorbed, through an orthonormal basis of their complement."""
function dense_loglikelihood(V, X, y, W)
    p = size(X, 2)
    A = nullspace(Matrix(W)')
    T = Symmetric(A' * V * A)
    PW = A * (T \ A')
    G = Symmetric(X' * PW * X)
    P = PW - PW * X * (G \ (X' * PW))
    return -0.5 * (logdet(T) + logdet(G) + dot(y, P * y) + (size(A, 2) - p) * log(2π))
end

@testset "Restricted log-likelihood against a dense reference" begin
    n = 60
    ph0, K = simulated(n=n, ng=50, markers=40, seed=17)
    Kd, S = dense_kernel(K), ring_exposure(n)
    Sd = Matrix(S)
    components = [Kd, Sd * Kd * Sd', Kd * Sd' + Sd * Kd, Matrix{Float64}(I, n, n)]
    X = hcat(ones(n), randn(MersenneTwister(3), n))
    ph = Phenotypes(draw_outcome(sum([0.6, 0.3, 0.1, 0.5] .* components), 9) .+ 0.4 .* X[:, 2], X)
    solver = AIREMLSolver(trace=:exact, tol=1e-8, cg_reltol=1e-11)
    social = smodel(ph, K, S)

    # Never computed implicitly: not by a fit, and not by the functions that read it.
    @test_throws ArgumentError loglikelihood!(social)
    fit!(social, solver)
    @test social.status === :converged && isnothing(social.loglikelihood)
    @test_throws "loglikelihood!(model)" loglikelihood(social)
    @test_throws ArgumentError aic(social)
    @test_throws ArgumentError bic(social)
    @test isnothing(snapshot(social).loglikelihood)
    @test_throws "loglikelihood!(model)" loglikelihood(snapshot(social))
    @test !occursin("log-likelihood", sprint(show, MIME("text/plain"), social))

    reference = dense_loglikelihood(sum(social.parameters .* components), X, ph.y)
    exact = loglikelihood!(social; tol=1e-10)
    @test exact === social.loglikelihood
    @test exact.value ≈ reference rtol=1e-8
    @test exact.se == 0 && (exact.trace, exact.nprobes) == (:exact, n) && exact.lanczos_steps > 0
    @test loglikelihood(social) == exact.value
    @test aic(social) ≈ -2 * reference + 2 * 4 rtol=1e-8
    @test bic(social) ≈ -2 * reference + 4 * log(n - 2) rtol=1e-8
    @test occursin("restricted log-likelihood", sprint(show, MIME("text/plain"), social))

    # Stochastic probes: within the reported Monte Carlo error, and reproducible by seed.
    stochastic = loglikelihood!(social; trace=:stochastic, nprobes=64, seed=5)
    @test stochastic.se > 0 && (stochastic.nprobes, stochastic.seed) == (64, 5)
    @test abs(stochastic.value - reference) < 4 * stochastic.se
    @test loglikelihood!(social; trace=:stochastic, nprobes=64, seed=5).value == stochastic.value
    @test loglikelihood!(social; trace=:stochastic, nprobes=64, seed=6).value != stochastic.value
    @test_throws ArgumentError loglikelihood!(social; tol=0)
    @test_throws "did not converge" loglikelihood!(social; tol=1e-12, maxiter=5)

    # The result carries the stored value, and it survives saving.
    stochastic = loglikelihood!(social; trace=:stochastic, nprobes=64, seed=5)
    result = snapshot(social)
    @test result.loglikelihood == stochastic && loglikelihood(result) == stochastic.value
    @test aic(result) == aic(social) && bic(result) == bic(social)
    @test occursin("Monte Carlo s.e.", sprint(show, MIME("text/plain"), result))
    mktempdir() do dir
        restored = load_results(save_results(result, joinpath(dir, "result.jld2")))
        @test restored.loglikelihood == stochastic && aic(restored) == aic(result)
    end

    # The nested direct model, with the same probes: its likelihood cannot be higher.
    direct = fit!(dmodel(ph, K), solver)
    loglikelihood!(direct; tol=1e-10)
    loglikelihood!(social; tol=1e-10)
    @test loglikelihood(direct) ≈ dense_loglikelihood(sum(direct.parameters .* components[[1, 4]]), X, ph.y) rtol=1e-8
    @test loglikelihood(social) >= loglikelihood(direct) - 1e-6
    @test aic(direct) == -2 * loglikelihood(direct) + 2 * 2
    lr = likelihood_ratio(social, direct)
    @test lr.statistic == 2 * (loglikelihood(social) - loglikelihood(direct)) && lr.se == 0 && lr.paired
    @test_throws ArgumentError likelihood_ratio(social, dmodel(ph, K))

    # Shared stochastic probes: the error of the difference is that of the probe-wise
    # differences, below the independent errors, and it covers the exact statistic.
    a = loglikelihood!(social; trace=:stochastic, nprobes=64, seed=5)
    b = loglikelihood!(direct; trace=:stochastic, nprobes=64, seed=5)
    paired = likelihood_ratio(snapshot(social), direct)
    @test paired.paired && 0 < paired.se < 2 * hypot(a.se, b.se)
    d = a.probe_values .- b.probe_values
    @test paired.se ≈ sqrt(sum(abs2, d .- sum(d) / 64) / 63 / 64)
    @test abs(paired.statistic - lr.statistic) < 4 * paired.se
    loglikelihood!(direct; trace=:stochastic, nprobes=64, seed=6)
    unpaired = likelihood_ratio(social, direct)
    @test !unpaired.paired && unpaired.se ≈ 2 * hypot(a.se, direct.loglikelihood.se)

    # A new fit discards the stored value; a fit that did not converge has none.
    fit!(social, solver)
    @test isnothing(social.loglikelihood)
    @test_logs (:warn, "AI-REML did not converge") fit!(social, AIREMLSolver(trace=:exact, maxiter=1))
    @test_throws ArgumentError loglikelihood!(social)
end

@testset "Restricted log-likelihood with an absorbed design" begin
    n = 60
    _, K = simulated(n=n, ng=50, markers=40, seed=31)
    Kd = dense_kernel(K)
    rng = MersenneTwister(5)
    school, cohort = rand(rng, 1:6, n), rand(rng, 1:4, n)
    X = randn(rng, n, 2)
    y = draw_outcome(0.7 * Kd + 0.6 * I, 12) .+ 0.5 .* X[:, 1] .+ 0.3 .* school
    Zs, Zc = first(group_incidence(school)), first(group_incidence(cohort))
    solver = AIREMLSolver(trace=:exact, tol=1e-8, cg_reltol=1e-11)
    # One factor (disjoint columns) and two crossed factors (dependent columns).
    for W in (Zs, hcat(Zs, Zc))
        model = fit!(dmodel(Phenotypes(y, X; absorb=W), K), solver)
        V = model.parameters[1] * Kd + model.parameters[2] * I
        reference = dense_loglikelihood(V, X, y, W)
        @test loglikelihood!(model; tol=1e-10).value ≈ reference rtol=1e-8
        k = rank(Matrix(W))
        @test bic(model) ≈ -2 * reference + 2 * log(n - 2 - k) rtol=1e-8
        stochastic = loglikelihood!(model; trace=:stochastic, nprobes=64, seed=2)
        @test abs(stochastic.value - reference) < 4 * stochastic.se
    end
end

@testset "Generic verbs are those of StatsAPI" begin
    StatsAPI = Base.loaded_modules[Base.PkgId(Base.UUID("82ae8749-77ed-4fe6-ae5f-f523153014b0"), "StatsAPI")]
    for name in (:fit!, :confint, :loglikelihood, :aic, :bic)
        @test getfield(PeerGREML, name) === getfield(StatsAPI, name)
    end
end

@testset "Results saved before the log-likelihood" begin
    v4 = load_results(joinpath(@__DIR__, "reference", "result_v4.jld2"))
    @test v4.status === :converged && v4.fixed_names == ["x"]
    @test (v4.n_obs, v4.n_fixed, v4.n_absorbed) == (60, 1, 6)
    @test isnothing(v4.loglikelihood) && v4.metadata == Dict("trait" => "simulated")
    @test_throws ArgumentError aic(v4)
    @test all(>(0), standard_errors(v4).parameters)
end
