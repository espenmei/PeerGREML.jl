# Hybrid CPU/GPU checks; run on a GPU node with the gpu environment:
#   julia --project=gpu test/gpu.jl
using Test
using CUDA
using LinearAlgebra
using Random
using SparseArrays
using SnpArrays
using PeerGREML
using PeerGREML: score_ai!, update_covariance!
include(joinpath(@__DIR__, "..", "scripts", "social_fit.jl"))  # simulate_social

CUDA.functional() || error("CUDA device is not functional")
CUDA.allowscalar(false)
BLAS.set_num_threads(1)

social(ph, K, S) = GREMLModel(ph, VarianceBlock(K, I, S; effects=(:direct, :social)))

@testset "CUDA genomic kernel" begin
    snps = SnpArray(undef, 8, 4)
    for j in axes(snps, 2), i in axes(snps, 1)
        snps[i, j] = UInt8(mod(i + 2j, 4))  # includes missing calls (code 1)
    end
    W = SnpLinAlg{Float64}(snps; center=true, scale=true, impute=true)
    K = GenomicKernel(W, [8, 2, 11, 1, 6, 12, 3, 5], 12)
    Kgpu = cuda_kernel(K)
    @test Kgpu.genomic_diagonal == K.genomic_diagonal
    x = randn(MersenneTwister(22), 12)
    @test relationship(Kgpu, x) ≈ relationship(K, x) rtol=1e-10 atol=1e-10
    X = randn(MersenneTwister(21), 12, 3)
    @test relationship(Kgpu, X) ≈ relationship(K, X) rtol=1e-10 atol=1e-10
end

@testset "CUDA dense genomic kernel" begin
    d = simulate_social(1000, 600, 500, 420)
    D = DenseGenomicKernel(build_grm(d.kernel.W; ids=d.kernel.genotyped); level_ids=1:1000)
    Dgpu = cuda_kernel(D)
    X = randn(MersenneTwister(24), 1000, 5)
    @test relationship(Dgpu, X) ≈ relationship(D, X) rtol=1e-10 atol=1e-10
    @test relationship(Dgpu, X[:, 1]) ≈ relationship(D, X[:, 1]) rtol=1e-10 atol=1e-10
    grm32 = build_grm(d.kernel.W; ids=d.kernel.genotyped, eltype=Float32)
    D32 = cuda_kernel(DenseGenomicKernel(grm32; level_ids=1:1000))
    @test relationship(D32, X) ≈ relationship(D, X) rtol=1e-6
    solver = AIREMLSolver(nprobes=32, seed=422, cg_reltol=1e-5)
    cpu, gpu = fit!(social(d.phenotypes, D, d.S), solver), fit!(social(d.phenotypes, Dgpu, d.S), solver)
    @test cpu.status === :converged && gpu.status === :converged
    @test gpu.parameters ≈ cpu.parameters rtol=5e-4 atol=1e-5
    # Float32 storage with Float64 arithmetic meets the default CG tolerance.
    @test fit!(social(d.phenotypes, D32, d.S), AIREMLSolver(nprobes=32, seed=422)).status === :converged
    @test snapshot(gpu).backend === :gpu
end

@testset "Hybrid CPU/GPU social model" begin
    d = simulate_social(1000, 600, 500, 420)
    Kgpu = cuda_kernel(d.kernel)
    cpu, gpu = social(d.phenotypes, d.kernel, d.S), social(d.phenotypes, Kgpu, d.S)
    other = social(d.phenotypes, Kgpu, d.S)
    device(model) = first(model.workspace.solver.operator.blocks).workspace.device
    @test device(gpu) !== device(other)

    theta = [0.5, 0.25, 0.05, 0.5]
    update_covariance!(cpu.workspace.solver, theta)
    update_covariance!(gpu.workspace.solver, theta)
    x = randn(MersenneTwister(23), 1000)
    expected = mul!(similar(x), cpu.workspace.solver.operator, x)
    @test mul!(similar(x), gpu.workspace.solver.operator, x) ≈ expected rtol=1e-9 atol=1e-9
    @test gpu.workspace.solver.preconditioner.diag == cpu.workspace.solver.preconditioner.diag

    probes = Float64.(2 .* rand(MersenneTwister(422), Bool, 1000, 16) .- 1)
    cpu_score = score_ai!(cpu.workspace, d.phenotypes, theta, probes; reltol=1e-7)
    gpu_score = score_ai!(gpu.workspace, d.phenotypes, theta, probes; reltol=1e-7)
    @test gpu_score.score ≈ cpu_score.score rtol=1e-7 atol=1e-7
    @test gpu_score.ai ≈ cpu_score.ai rtol=1e-7 atol=1e-7

    solver = AIREMLSolver(nprobes=32, seed=422, cg_reltol=1e-5)
    fit!(cpu, solver)
    fit!(gpu, solver)
    @test cpu.status === :converged && gpu.status === :converged
    @test gpu.parameters ≈ cpu.parameters rtol=5e-4 atol=1e-5
    @test gpu.beta ≈ cpu.beta rtol=5e-4 atol=1e-5
    mktempdir() do dir
        result = snapshot(gpu; solver)
        save_results(result, joinpath(dir, "result.jld2"))
        saved = load_results(joinpath(dir, "result.jld2"))
        @test saved.parameters == gpu.parameters && saved.backend === :gpu
        @test saved.diagnostics == gpu.diagnostics && saved.solver === solver
    end
    warm = fit!(social(d.phenotypes, Kgpu, d.S), AIREMLSolver(nprobes=32, seed=422, cg_reltol=1e-5,
                                                            cg_warm_start=true))
    @test warm.status === :converged
    @test warm.parameters ≈ gpu.parameters rtol=5e-4 atol=1e-5
end
