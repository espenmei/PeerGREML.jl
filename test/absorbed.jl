"""Orthonormal basis of the column space of a dense matrix."""
function column_basis(A)
    F = qr(A, ColumnNorm())
    r = count(>(1e-10 * abs(F.R[1, 1])), abs.(diag(F.R)))
    return Matrix(F.Q)[:, 1:r]
end

@testset "Absorbed design: projector and CG" begin
    n = 40
    rng = MersenneTwister(3)
    a, b = rand(rng, 1:5, n), rand(rng, 1:3, n)
    Za, Zb = sparse(1:n, a, 1.0, n, 6), sparse(1:n, b, 1.0, n, 3)   # column 6 of Za is empty
    weighted = Za * Diagonal([1.0, -2.0, 0.5, 3.0, 1.0, 1.0])
    weighted[findfirst(==(1), a), 1] = 0.0                           # a row without an entry
    B = randn(rng, n, 4)
    for (W, disjoint) in ((Za, true), (weighted, true), (hcat(Za, Zb), false),
                          (hcat(Za, 2.0 .* Zb, Za[:, 1:2]), false), (Matrix(hcat(Za, Zb)), false))
        design = PeerGREML.AbsorbedDesign(W)
        @test (design.projector isa PeerGREML.DisjointProjector) == disjoint
        @test (design.columns, design.rank) == (size(W, 2), rank(Matrix(W)))
        basis = column_basis(Matrix(W))
        ws = PeerGREML.AbsorbWorkspace(design)
        @test PeerGREML.project_out!(similar(B), ws, B) ≈ B - basis * (basis' * B) atol=1e-12
        @test PeerGREML.project_out!(copy(B), ws, copy(B)) ≈ B - basis * (basis' * B) atol=1e-12
    end
    @test_throws ArgumentError PeerGREML.AbsorbedDesign(spzeros(n, 2))
    @test_throws ArgumentError PeerGREML.AbsorbedDesign(hcat(Za, fill(NaN, n)))
    # Nearly dependent columns have no reliable rank; dependence to rounding error is exact.
    @test_throws "could not be determined reliably" PeerGREML.AbsorbedDesign(
        hcat(Za, Zb, Matrix(Zb)[:, 1] .+ 1e-6 .* randn(rng, n)))
    @test PeerGREML.AbsorbedDesign(hcat(Za, Zb, Matrix(Zb)[:, 1] .+ 1e-14 .* randn(rng, n))).rank ==
          rank(Matrix(hcat(Za, Zb)))

    # P_W B = N (N'VN)⁻¹ N' B for a basis N of the complement of the column space of W.
    ph, K = simulated(n=n, ng=30, markers=25, seed=4)
    model = smodel(ph, K, ring_exposure(n))
    solver = model.workspace.solver
    update_covariance!(solver, [0.7, 0.3, 0.2, 0.6])
    V = mul!(zeros(n, n), solver.operator, Matrix{Float64}(I, n, n))
    for W in (Za, hcat(Za, Zb))
        ws = PeerGREML.AbsorbWorkspace(PeerGREML.AbsorbedDesign(W))
        N = nullspace(Matrix(W'))
        expected = N * ((N' * V * N) \ (N' * B))
        solved = cg_solve(B, solver; reltol=1e-12, absorbed=ws)
        @test solved ≈ expected rtol=1e-9
        @test maximum(abs, W' * solved) < 1e-12
        warm = expected .+ 0.1 .* randn(MersenneTwister(6), n, 4)
        @test cg_solve!(warm, B, solver; reltol=1e-12, warm_start=true, absorbed=ws) ≈ expected rtol=1e-9
        # A right-hand side in the column space of W is removed entirely.
        inside = hcat(Matrix(W)[:, 1], B[:, 1])
        @test cg_solve(inside, solver; reltol=1e-12, absorbed=ws) ≈ hcat(zeros(n), expected[:, 1]) rtol=1e-9
        # One that lies mostly in that space (a large level) still reaches its tolerance.
        level = B[:, 1:1] .+ 1e7
        @test cg_solve(level, solver; absorbed=ws) ≈ expected[:, 1:1] rtol=1e-6
        @test cg_solve!(expected[:, 1:1] .+ 0.1, level, solver; warm_start=true, absorbed=ws) ≈
              expected[:, 1:1] rtol=1e-6
    end
end

@testset "Absorbed fixed effects against explicit dummy columns" begin
    n = 60
    _, K = simulated(n=n, ng=50, markers=40, seed=31)
    Kd = dense_kernel(K)
    rng = MersenneTwister(5)
    classes = shuffle(rng, vcat(fill(1, 7), fill(2, 2), fill(3, 21), fill(4, 20), fill(5, 10)))
    school, cohort = rand(rng, 1:6, n), rand(rng, 1:4, n)
    exposure, S = GroupExposure(classes; weights=:mean), group_exposure(classes; weights=:mean)
    components = [Kd, Matrix(S * Kd * S'), Matrix(Kd * S' + S * Kd), Matrix{Float64}(I, n, n)]
    theta = [0.7, 0.3, 0.2, 0.6]
    V = sum(theta .* components)
    X = randn(rng, n, 2)
    y = draw_outcome(V, 12) .+ 0.5 .* X[:, 1] .+ 0.3 .* school
    Zs, Zc = first(group_incidence(school)), first(group_incidence(cohort))
    Zsc = first(group_incidence(tuple.(school, cohort)))
    solver = AIREMLSolver(trace=:exact, tol=1e-8, cg_reltol=1e-11)

    # One factor, two crossed factors (whose dummy columns are dependent), their interaction.
    for (W, fits) in ((Zs, true), (hcat(Zs, Zc), true), (Zsc, false))
        ph = Phenotypes(y, X; absorb=W)
        @test ph.absorbed.rank == rank(Matrix(W))
        model = smodel(ph, K, exposure)
        full = hcat(X, column_basis(Matrix(W)))
        covariance = inv(Symmetric(full' * (V \ full)))
        score, ai = References.score_ai(V, full, y, components)
        cold = score_ai!(model.workspace, ph, theta, exact_probes(n); reltol=1e-11)
        @test cold.score ≈ score rtol=1e-7 atol=1e-8
        @test cold.ai ≈ ai rtol=1e-7
        @test model.workspace.beta ≈ (covariance * (full' * (V \ y)))[1:2] rtol=1e-7
        @test model.workspace.beta_covariance ≈ covariance[1:2, 1:2] rtol=1e-7
        # Warm starts continue from the previous projected solutions.
        hot = smodel(ph, K, exposure)
        solves = PeerGREML.ProbeSolves(ph, exact_probes(n); warm_start=true)
        score_ai!(hot.workspace, ph, [0.5, 0.4, -0.1, 0.8], solves; reltol=1e-11, warm_start=true)
        warm = score_ai!(hot.workspace, ph, theta, solves; reltol=1e-11, warm_start=true)
        @test warm.score ≈ score rtol=1e-7 atol=1e-8
        @test warm.ai ≈ ai rtol=1e-7
        fits || continue
        explicit = fit!(smodel(Phenotypes(y, full), K, exposure), solver)
        fit!(model, solver)
        @test model.status === explicit.status === :converged
        @test model.parameters ≈ explicit.parameters rtol=1e-6
        @test model.beta ≈ explicit.beta[1:2] rtol=1e-6
        @test model.beta_covariance ≈ explicit.beta_covariance[1:2, 1:2] rtol=1e-6
        @test length(model.history) == length(explicit.history)
    end

    # Stochastic traces see the same projection: identical probes give the same fit.
    stochastic = AIREMLSolver(nprobes=32, seed=3, cg_reltol=1e-11)
    absorbed = fit!(smodel(Phenotypes(y, X; absorb=Zs), K, exposure), stochastic)
    explicit = fit!(smodel(Phenotypes(y, hcat(X, Matrix(Zs))), K, exposure), stochastic)
    @test absorbed.parameters ≈ explicit.parameters rtol=1e-6
    @test absorbed.beta ≈ explicit.beta[1:2] rtol=1e-6

    # A workspace belongs to the design it was created with.
    @test_throws ArgumentError score_ai!(absorbed.workspace, Phenotypes(y, X), theta, exact_probes(n))

    # Columns of X that the absorbed design already contains are refused, not dropped.
    @test_throws "column 1 of X" Phenotypes(y, hcat(ones(n), X); absorb=Zs)
    @test_throws "column 3 of X" Phenotypes(y, hcat(X, Matrix(Zs)[:, 2]); absorb=hcat(Zs, Zc))
    @test_throws "linearly dependent given" Phenotypes(y, hcat(X, Matrix(Zc)); absorb=Zs)
    @test_throws DimensionMismatch Phenotypes(y, X; absorb=Zs[1:(n - 1), :])
    @test_throws "residual degrees of freedom" Phenotypes(y; absorb=sparse(1.0I, n, n))
    # A design that does not contain the constant leaves it to X, also by default.
    @test size(Phenotypes(y, hcat(ones(n), X); absorb=Zs[:, 2:end]).X, 2) == 3
    @test Phenotypes(y; absorb=Zs[:, 2:end]).X == ones(n, 1)
    # A covariate with a large level is nearly, but not, in the column space of the design.
    shifted = Phenotypes(y, hcat(X[:, 1], 1e7 .+ X[:, 1] .+ 0.05 .* X[:, 2]); absorb=Zs)
    centred = Phenotypes(y, hcat(X[:, 1], X[:, 1] .+ 0.05 .* X[:, 2]); absorb=Zs)
    a = score_ai!(smodel(shifted, K, exposure).workspace, shifted, theta, exact_probes(n))
    b = score_ai!(smodel(centred, K, exposure).workspace, centred, theta, exact_probes(n))
    @test a.score ≈ b.score rtol=1e-5
    @test a.ai ≈ b.ai rtol=1e-5
end

@testset "Absorbed fixed effects without other covariates" begin
    n = 60
    _, K = simulated(n=n, ng=50, markers=40, seed=31)
    school = rand(MersenneTwister(7), 1:6, n)
    y = draw_outcome(0.6 * dense_kernel(K) + 0.4 * I, 15) .+ 0.4 .* school
    Z = first(group_incidence(school))
    ph = Phenotypes(y; absorb=Z)
    @test size(ph.X) == (n, 0)
    solver = AIREMLSolver(trace=:exact, tol=1e-8, cg_reltol=1e-11, verbose=true)
    log = IOBuffer()
    model = fit!(dmodel(ph, K), solver; io=log)
    explicit = fit!(dmodel(Phenotypes(y, Matrix(Z)), K), AIREMLSolver(trace=:exact, tol=1e-8, cg_reltol=1e-11))
    @test model.status === :converged && isempty(model.beta)
    @test model.parameters ≈ explicit.parameters rtol=1e-6
    @test model.information ≈ explicit.information rtol=1e-5
    printed = String(take!(log))
    @test occursin("absorbed fixed effects (6 columns of rank 6)", printed)
    @test occursin("CG solves per iteration in 2 batches", printed)

    result = snapshot(model)
    @test (result.n_fixed, result.n_absorbed) == (0, 6) && isempty(result.fixed_names)
    shown = sprint(show, MIME("text/plain"), result)
    @test occursin("absorbed fixed effects of rank 6", shown) && !occursin("fixed effect ", shown)
    @test isempty(standard_errors(result).beta)
    mktempdir() do dir
        restored = load_results(save_results(result, joinpath(dir, "absorbed.jld2")))
        @test restored.n_absorbed == 6 && restored.parameters == result.parameters
    end
end
