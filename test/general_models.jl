# These tests back the README's claim that the same engine fits models beyond direct and
# social genetic effects. Each builds a model from the generic VarianceBlock/incidence API
# and checks its matrix-free score and average information against an independent dense
# reference at fixed parameters, then confirms a fit runs end to end.

@testset "GxE as correlated environment-specific effects" begin
    n = 60
    _, K = simulated(n=n, ng=50, markers=40, seed=71)
    Kd = dense_kernel(K)
    # One of three environments per observation; the genetic effect of environment e acts
    # only on the observations made in e (a character-state GxE model).
    env = shuffle(MersenneTwister(5), repeat(1:3, inner=cld(n, 3))[1:n])
    Ze(e) = sparse(1:n, 1:n, Float64.(env .== e), n, n)
    Z1, Z2, Z3 = Ze(1), Ze(2), Ze(3)
    Z1d, Z2d, Z3d = Matrix(Z1), Matrix(Z2), Matrix(Z3)

    # 3x3 across-environment genetic covariance (correlations < 1 are GxE), residual last.
    # Parameters follow VarianceBlock order: variances, then covariances (1,2),(1,3),(2,3).
    theta = [1.0, 1.2, 0.9, 0.6, 0.3, 0.5, 0.4]
    components = [pair_component(Z1d, Z1d, Kd, 1, 1), pair_component(Z2d, Z2d, Kd, 2, 2),
                 pair_component(Z3d, Z3d, Kd, 3, 3), pair_component(Z1d, Z2d, Kd, 1, 2),
                 pair_component(Z1d, Z3d, Kd, 1, 3), pair_component(Z2d, Z3d, Kd, 2, 3),
                 Matrix{Float64}(I, n, n)]
    V = sum(theta[j] * components[j] for j in eachindex(components))
    ph = Phenotypes(draw_outcome(V, 24))

    block = VarianceBlock(K, Z1, Z2, Z3; effects=(:env1, :env2, :env3))
    model = GREMLModel(ph, block)
    @test parameter_names(model) ==
        ["env1_variance", "env2_variance", "env3_variance", "env1_env2_covariance",
         "env1_env3_covariance", "env2_env3_covariance", "residual_variance"]

    a = score_ai!(model.workspace, ph, theta, exact_probes(n); reltol=1e-11)
    score, ai = References.score_ai(V, ph.X, ph.y, components)
    @test a.score ≈ score rtol=1e-8 atol=1e-8
    @test a.ai ≈ ai rtol=1e-8 atol=1e-8

    fit!(model, AIREMLSolver(trace=:exact, maxiter=60, cg_reltol=1e-10))
    @test model.status in (:converged, :iteration_limit)
end

@testset "Random regression (reaction norm) coefficients" begin
    ni, T = 20, 3
    n = ni * T
    _, K = simulated(n=ni, ng=ni, markers=30, seed=73)
    Kd = dense_kernel(K)
    # Repeated measures: observation o belongs to individual ind[o] at standardized time t[o].
    ind = repeat(1:ni, inner=T)
    t = repeat(collect(range(-1.0, 1.0; length=T)), outer=ni)
    # Random-regression incidences carry the reaction-norm basis φ0(t)=1, φ1(t)=t.
    Z0 = sparse(1:n, ind, 1.0, n, ni)
    Z1 = sparse(1:n, ind, t, n, ni)
    Z0d, Z1d = Matrix(Z0), Matrix(Z1)

    # 2x2 covariance of the random intercept and slope, residual last.
    theta = [1.0, 0.5, 0.2, 0.4]
    components = [pair_component(Z0d, Z0d, Kd, 1, 1), pair_component(Z1d, Z1d, Kd, 2, 2),
                 pair_component(Z0d, Z1d, Kd, 1, 2), Matrix{Float64}(I, n, n)]
    V = sum(theta[j] * components[j] for j in eachindex(components))
    ph = Phenotypes(draw_outcome(V, 26))

    block = VarianceBlock(K, Z0, Z1; effects=(:intercept, :slope))
    model = GREMLModel(ph, block)
    @test parameter_names(model) ==
        ["intercept_variance", "slope_variance", "intercept_slope_covariance", "residual_variance"]

    a = score_ai!(model.workspace, ph, theta, exact_probes(n); reltol=1e-11)
    score, ai = References.score_ai(V, ph.X, ph.y, components)
    @test a.score ≈ score rtol=1e-8 atol=1e-8
    @test a.ai ≈ ai rtol=1e-8 atol=1e-8

    fit!(model, AIREMLSolver(trace=:exact, maxiter=60, cg_reltol=1e-10))
    @test model.status in (:converged, :iteration_limit)
end
