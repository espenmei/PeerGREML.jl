using Test, LinearAlgebra, Random, SparseArrays
using PeerGREML

include(joinpath(@__DIR__, "..", "scripts", "bench_trio_kernels.jl"))

@testset "Tiled benchmark GRM" begin
    W = randn(MersenneTwister(9), 11, 13)
    grm = tiled_benchmark_grm(W; tile=4)
    @test eltype(grm.G) == Float32
    @test issymmetric(grm.G)
    @test grm.G ≈ W * W' / size(W, 2) rtol=1e-7
    @test_throws ArgumentError tiled_benchmark_grm(W; tile=4, memory_bytes=1)
end

@testset "Trio and peer simulation" begin
    sim = simulate_trio_peer(families=12, markers=30, class_size=5, seed=18)
    again = simulate_trio_peer(families=12, markers=30, class_size=5, seed=18)
    n = length(sim.child)
    levels = size(sim.snps, 1)
    @test sim.family_sizes == again.family_sizes
    @test sim.classes == again.classes
    @test sim.phenotypes.y == again.phenotypes.y
    @test all(k -> 1 <= k <= 3, sim.family_sizes)
    @test all(k -> k in sim.family_sizes, 1:3)
    @test n == sum(sim.family_sizes)
    @test levels == 2length(sim.family_sizes) + n
    @test size(sim.phenotypes.X) == (n, 1)

    dosage(i, j) = sim.snps[i, j] == 0 ? 0 : Int(sim.snps[i, j]) - 1
    alleles(d) = d == 0 ? (0,) : d == 2 ? (1,) : (0, 1)
    for i in 1:n, j in axes(sim.snps, 2)
        m, f, c = dosage(sim.mother[i], j), dosage(sim.father[i], j), dosage(sim.child[i], j)
        @test c in (a + b for a in alleles(m) for b in alleles(f))
    end
    for f in eachindex(sim.family_sizes)
        children = findall(==(f), sim.family)
        @test length(children) == sim.family_sizes[f]
        @test all(i -> sim.mother[i] == 2f - 1 && sim.father[i] == 2f, children)
    end

    Zc, Zm, Zf, Zp = sim.incidences
    @test Zp == sim.S * Zc
    @test all(iszero, Zp[:, 1:2length(sim.family_sizes)])
    @test all(iszero, diag(sim.S))
    @test all(sim.S[i, j] == (i != j && sim.classes[i] == sim.classes[j] ? 1 : 0)
              for i in 1:n, j in 1:n)
    @test sim.phenotypes.y ≈ sim.intercept .+ sum(sim.components) .+ sim.residual
    effects = sim.kernel.W * sim.marker_effects
    @test sim.components[1] ≈ Zc * effects[:, 1]
    @test sim.components[2] ≈ Zm * effects[:, 2]
    @test sim.components[3] ≈ Zf * effects[:, 3]
    @test sim.components[4] ≈ Zp * effects[:, 4]

    many_markers = simulate_trio_peer(families=6, markers=6000, class_size=5, seed=19)
    estimated_covariance = many_markers.marker_effects' * many_markers.marker_effects
    scale = sqrt.(diag(many_markers.covariance))
    @test maximum(abs, (estimated_covariance - many_markers.covariance) ./ (scale * scale')) < 0.08

    mean_sim = simulate_trio_peer(families=12, markers=30, class_size=5, seed=18, weights=:mean)
    @test mean_sim.S == group_exposure(mean_sim.classes; weights=:mean)
    @test mean_sim.incidences[4] == mean_sim.S * mean_sim.incidences[1]
    @test_throws ArgumentError simulate_trio_peer(families=1)
    @test_throws ArgumentError simulate_trio_peer(families=2, class_size=1)
    @test_throws ArgumentError simulate_trio_peer(families=2, weights=:bad)
    @test_throws ArgumentError simulate_trio_peer(families=2, covariance=zeros(4, 4))

    # Check the covariance and REML score/AI for this actual four-incidence design.
    W = Matrix(sim.kernel.W)
    H = [Z * W / sqrt(size(W, 2)) for Z in (Zc, Zm, Zf, Zp)]
    pairs = ((1, 1), (2, 2), (3, 3), (4, 4), (1, 2), (1, 3), (2, 3),
             (1, 4), (2, 4), (3, 4))
    D = [r == s ? H[r] * H[s]' : H[r] * H[s]' + H[s] * H[r]' for (r, s) in pairs]
    push!(D, Matrix{Float64}(I, n, n))
    V = sum(sim.truth .* D)
    model = GREMLModel(sim.phenotypes,
                       VarianceBlock(sim.kernel, sim.incidences...; effects=TRIO_PEER_EFFECTS))
    @test length(parameter_names(model)) == 11
    PeerGREML.update_covariance!(model.workspace.solver, sim.truth)
    x = randn(MersenneTwister(4), n)
    @test mul!(similar(x), model.workspace.solver.operator, x) ≈ V * x atol=1e-10
    probes = sqrt(n) .* Matrix{Float64}(I, n, n)
    stats = PeerGREML.score_ai!(model.workspace, sim.phenotypes, sim.truth, probes; reltol=1e-11)
    Vi = inv(V)
    X, y = sim.phenotypes.X, sim.phenotypes.y
    P = Vi - Vi * X * ((X' * Vi * X) \ (X' * Vi))
    Py = P * y
    score = [0.5 * (dot(Py, d * Py) - tr(P * d)) for d in D]
    ai = [0.5 * dot(D[i] * Py, P * (D[j] * Py)) for i in eachindex(D), j in eachindex(D)]
    @test stats.score ≈ score atol=1e-9
    @test stats.ai ≈ ai atol=1e-9
end
