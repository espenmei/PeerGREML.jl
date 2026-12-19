@testset "Saved results: the statistical fit" begin
    ph, K = simulated(n=30, ng=18, markers=15, seed=13)
    S = group_exposure(repeat(1:10, inner=3); weights=:sum)
    solver = AIREMLSolver(maxiter=1)
    mktempdir() do dir
        for (model, names) in ((dmodel(ph, K), ["direct_variance", "residual_variance"]),
                               (smodel(ph, K, S), ["direct_variance", "social_variance",
                                "direct_social_covariance", "residual_variance"]))
            @test_throws ArgumentError snapshot(model)
            @test_logs (:warn, "AI-REML did not converge") fit!(model, solver)
            result = snapshot(model; fixed_names=["intercept"], metadata=Dict("trait" => "simulated"))
            @test result.parameter_names == names
            @test result.parameters == model.parameters && result.beta == model.beta
            @test result.status === :iteration_limit && result.history == model.history
            @test (result.n_obs, result.n_fixed, result.solver) == (30, 1, solver)
            @test_throws ArgumentError snapshot(model; solver=AIREMLSolver(maxiter=3))
            @test_throws ArgumentError snapshot(model; fixed_names=["a", "b"])
            # Estimates, score and information all belong to the one evaluated point.
            diag = only(result.diagnostics)
            @test result.parameters == only(result.history).parameters
            @test result.score == only(result.history).score && result.information == diag.information
            @test result.beta == diag.beta && diag.next_parameters != result.parameters
            @test diag.cg.solves > 0 && result.cg_total.solves == diag.cg.solves
            @test result.elapsed >= diag.elapsed >= 0
            @test effect_covariances(result) == effect_covariances(model)
            shown = sprint(show, MIME("text/plain"), result)
            @test occursin("direct_variance", shown) && occursin("NOT CONVERGED", shown)
            # Standard errors are for estimates: not for a fit that stopped at its limit.
            @test !occursin("std. error", shown)
            @test_throws ArgumentError parameter_covariance(result)
            @test_throws ArgumentError standard_errors(result)
            @test_throws ArgumentError delta_method(result, θ -> θ[1])
            @test_throws ArgumentError confint(result)
            @test_throws ArgumentError correlations(result)
            # The result owns copies.
            model.history[1].parameters[1] += 1
            @test result.history[1].parameters[1] != model.history[1].parameters[1]
            model.history[1].parameters[1] -= 1
            @test diag.information !== only(model.diagnostics).information
            @test result.information !== model.information

            path = joinpath(dir, "result.jld2")
            @test save_results(result, path) == path
            restored = load_results(path)
            for field in fieldnames(GREMLResult)
                @test getfield(restored, field) == getfield(result, field)
            end
            @test restored.solver === solver && restored.backend === :cpu
            # A rebuilt model restarts from the saved estimates.
            restarted = GREMLModel(ph, model.blocks[1:end-1]...)
            @test parameter_names(restarted) == restored.parameter_names
            @test_logs (:warn, "AI-REML did not converge") fit!(restarted, solver; start=restored.parameters)
            @test first(restarted.history).parameters ≈ restored.parameters
            # Continuing from the last update does not repeat the last evaluation.
            @test_logs (:warn, "AI-REML did not converge") fit!(restarted, solver; start=diag.next_parameters)
            @test first(restarted.history).parameters ≈ diag.next_parameters
        end
        @test_throws Exception load_results(joinpath(dir, "missing.jld2"))
    end
end

@testset "Results saved by the previous version" begin
    # A converged social fit written before results stored the score, the information
    # matrix and the fixed-effect covariance; its diagnostics nest the AI step.
    old = load_results(joinpath(@__DIR__, "reference", "result_v2.jld2"))
    @test old.status === :converged && old.solver isa AIREMLSolver
    @test old.parameter_names[3] == "direct_social_covariance" && old.fixed_names == ["intercept", "x"]
    @test old.parameters == last(old.history).parameters
    @test old.score == last(old.history).score && old.information == last(old.diagnostics).information
    @test size(parameter_covariance(old)) == (4, 4)
    @test isempty(old.beta_covariance)
    @test_throws ArgumentError standard_errors(old)

    # Version 3, written before absorbed fixed effects, has everything but their rank.
    v3 = load_results(joinpath(@__DIR__, "reference", "result_v3.jld2"))
    @test v3.status === :converged && v3.fixed_names == ["intercept", "x"]
    @test (v3.n_obs, v3.n_fixed, v3.n_absorbed) == (60, 2, 0)
    @test v3.metadata == Dict("trait" => "simulated") && v3.backend === :cpu
    @test v3.information == last(v3.diagnostics).information && maximum(abs, v3.score) < 1e-5
    @test all(>(0), standard_errors(v3).beta) && size(parameter_covariance(v3)) == (4, 4)
end

@testset "Ingredients for inference against a dense reference" begin
    n = 60
    _, K = simulated(n=n, ng=50, markers=40, seed=31)
    S = ring_exposure(n)
    Kd, Sd = dense_kernel(K), Matrix(S)
    components = [Kd, Sd * Kd * Sd', Kd * Sd' + Sd * Kd, Matrix{Float64}(I, n, n)]
    X = hcat(ones(n), randn(MersenneTwister(2), n))
    y = draw_outcome(sum([0.7, 0.3, 0.2, 0.6] .* components), 27) .+ 0.5 .* X[:, 2]
    ph = Phenotypes(y, X)
    model = fit!(smodel(ph, K, S), AIREMLSolver(trace=:exact, tol=1e-8, cg_reltol=1e-11))
    @test model.status === :converged
    result = snapshot(model; fixed_names=["intercept", "x"])
    # An interior estimate: the score vanishes and no block covariance is singular.
    @test maximum(abs, result.score) < 1e-5 && isempty(near_boundary(result))
    shown = sprint(show, MIME("text/plain"), result)
    @test occursin("std. error", shown) && !occursin("BOUNDARY", shown) && !occursin("NOT CONVERGED", shown)
    V = sum(result.parameters .* components)
    score, ai = References.score_ai(V, X, y, components)
    @test result.information ≈ ai rtol=1e-7
    @test result.score ≈ score atol=1e-7
    @test result.beta_covariance ≈ inv(X' * (V \ X)) rtol=1e-8
    @test result.beta ≈ (X' * (V \ X)) \ (X' * (V \ y)) rtol=1e-8
    @test parameter_covariance(result) ≈ inv(ai) rtol=1e-6
    errors = standard_errors(result)
    @test errors.parameters ≈ sqrt.(diag(inv(ai))) rtol=1e-6
    @test errors.beta ≈ sqrt.(diag(inv(X' * (V \ X)))) rtol=1e-8
    Σ = Dict(effect_covariances(result))
    @test Σ[[:direct, :social]] == [result.parameters[1] result.parameters[3]; result.parameters[3] result.parameters[2]]
    @test Σ[[:residual]] == fill(result.parameters[4], 1, 1)

    C = parameter_covariance(result)
    θ = result.parameters
    # A linear function: finite differences are exact, so the SE matches sqrt(J'CJ).
    linear = delta_method(result, p -> p[1] + 2p[2] + 3p[4])
    Jlin = [1.0, 2.0, 0.0, 3.0]
    @test linear.value ≈ θ[1] + 2θ[2] + 3θ[4]
    @test linear.se ≈ sqrt(dot(Jlin, C, Jlin)) rtol=1e-6
    # A nonlinear function (the direct–social correlation): finite differences match an
    # analytic gradient, and a supplied gradient gives the same answer.
    ρ(p) = p[3] / sqrt(p[1] * p[2])
    gρ(p) = [-0.5 * ρ(p) / p[1], -0.5 * ρ(p) / p[2], 1 / sqrt(p[1] * p[2]), 0.0]
    fd, analytic = delta_method(result, ρ), delta_method(result, ρ; gradient=gρ)
    @test fd.value ≈ analytic.value ≈ ρ(θ)
    @test fd.se ≈ analytic.se rtol=1e-5
    @test analytic.se ≈ sqrt(dot(gρ(θ), C, gρ(θ))) rtol=1e-8
    # correlations wraps delta_method for every multi-effect block (residual is skipped).
    cors = correlations(result)
    @test length(cors) == 1
    effects, stat = cors[1]
    @test effects == [:direct, :social]
    @test stat.correlation ≈ ρ(θ)
    @test stat.se ≈ analytic.se rtol=1e-5
    # Wald intervals are estimate ± z·se, with z the standard-normal quantile.
    ci = confint(result; level=0.95)
    errors = standard_errors(result)
    @test length(ci.parameters) == 4 && length(ci.beta) == 2
    @test (ci.parameters[1][2] - ci.parameters[1][1]) / 2 ≈ 1.959963984540054 * errors.parameters[1] rtol=1e-6
    @test ci.beta[2][1] ≈ result.beta[2] - 1.959963984540054 * errors.beta[2] rtol=1e-7
    @test PeerGREML.normal_quantile(0.975) ≈ 1.959963984540054 rtol=1e-7
end

@testset "Phenotypes" begin
    @test Phenotypes([1, 2, 3]).X == ones(3, 1)
    @test_throws DimensionMismatch Phenotypes(zeros(3), ones(2, 1))
    @test_throws ArgumentError Phenotypes(zeros(3), ones(3, 0))
    @test_throws ArgumentError Phenotypes([1.0, NaN, 2.0])
    # X must have full column rank, with or without an absorbed design.
    y = [1.0, 2.0, 4.0, 3.0]
    @test_throws "column 2 of X is zero" Phenotypes(y, hcat(ones(4), zeros(4)))
    @test_throws "linearly dependent" Phenotypes(y, hcat(ones(4), y, 2 .* y .+ 1))
    @test_throws "residual degrees of freedom" Phenotypes(y, hcat(ones(4), y, y .^ 2, y .^ 3))
    @test_throws "pass Z" Phenotypes(y; absorb=group_incidence([1, 1, 2, 2]))
end

@testset "Group exposure and incidence" begin
    groups = ["a", "b", "a", "c", "a", "b"]
    expected = Float64[groups[i] == groups[j] && i != j for i in 1:6, j in 1:6]
    @test group_exposure(groups; weights=:sum) isa SparseMatrixCSC
    @test Matrix(group_exposure(groups; weights=:sum)) == expected
    @test Matrix(group_exposure(groups; weights=:mean)) == expected ./ [2, 1, 2, 1, 2, 1]
    @test nnz(group_exposure(["singleton"]; weights=:mean)) == 0
    @test_throws ArgumentError group_exposure(groups; weights=:unknown)
    @test_throws ArgumentError group_exposure(String[]; weights=:sum)
    @test_throws ArgumentError group_exposure(["a", missing]; weights=:sum)
    @test_throws ArgumentError group_exposure([1.0, NaN]; weights=:sum)
    Z, levels = group_incidence(groups)
    @test levels == ["a", "b", "c"]
    @test Matrix(Z) == Float64[g == l for g in groups, l in levels]
    @test Matrix(Z * Z') - I == expected
    @test_throws ArgumentError group_incidence(["a", ""])
end

function check_plink(directory)
    simulation = simulate(n=30, ng=18, markers=15, seed=13)
    save_simulation(directory, simulation)
    @test_throws ArgumentError save_simulation(directory, simulation)
    opened = open_genotypes(joinpath(directory, "genotypes"))
    @test size(opened) == size(simulation.snps)
    @test [opened.s[i, j] for i in 1:18, j in 1:15] == [simulation.snps[i, j] for i in 1:18, j in 1:15]
    @test_throws ArgumentError open_genotypes(joinpath(directory, "not-present"))
    loaded = load_data(directory)
    _, K = simulated(n=30, ng=18, markers=15, seed=13)
    x = randn(MersenneTwister(14), 30)
    @test loaded.phenotypes.y == simulation.y
    @test loaded.kernel.genotyped == simulation.genotyped
    @test relationship(loaded.kernel, x) ≈ relationship(K, x)
    # Building from the PLINK files gives the same kernel, bound by FAM IID.
    prefix = joinpath(directory, "genotypes")
    @test fam_ids(prefix) == ["id_$i" for i in simulation.genotyped]
    grm = build_grm(opened; ids=fam_ids(prefix))
    @test relationship(DenseGenomicKernel(grm; level_ids=["id_$i" for i in 1:30]), x) ≈ relationship(K, x)
    CSV.write(joinpath(directory, "outcomes.csv"),
              [(; id="id_$i", y=simulation.y[i]) for i in reverse(eachindex(simulation.y))])
    reordered = load_data(directory)
    @test reordered.kernel.genotyped == 31 .- simulation.genotyped
    @test reordered.phenotypes.y == reverse(simulation.y)
    open(io -> println(io, "1\textra\t0\t100\tA\tG"), prefix * ".bim", "a")
    @test_throws DimensionMismatch open_genotypes(prefix)
    @test_throws DimensionMismatch load_data(directory)
    return nothing
end

@testset "Saved PLINK and outcome data" begin
    mktempdir() do directory
        check_plink(directory)
        # Release memory-mapped BED files so Windows can remove the directory.
        GC.gc()
    end
end
