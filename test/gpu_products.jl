# Packed genotype products of the vendored SnpArrays fork: CPU, CUDA kernel arithmetic on
# the host, and (with argument cuda) the CUDA products against CPU for all genetic models.
using Test
using LinearAlgebra
using SnpArrays

length(ARGS) == 1 && ARGS[1] in ("cpu", "cuda") ||
    error("Usage: julia --project=<environment> test/gpu_products.jl cpu|cuda")
backend = only(ARGS)

snps = SnpArray(undef, 5, 3)
snps[:, 1] = UInt8[0, 1, 2, 3, 0]
snps[:, 2] = UInt8[3, 2, 0, 1, 2]
snps[:, 3] = UInt8[2, 3, 1, 0, 3]
W = SnpLinAlg{Float64}(snps; center=true, scale=true, impute=true)
dense = convert(Matrix{Float64}, snps; center=true, scale=true, impute=true)
individuals = [0.5, -0.3, 0.7, 1.5, -1.0]
markers = [-0.8, 0.2, 1.1]

@testset "Packed genotype products: CPU" begin
    @test W * markers ≈ dense * markers atol=1e-12
    @test W' * individuals ≈ dense' * individuals atol=1e-12
    @test W * (W' * individuals) ≈ dense * (dense' * individuals) atol=1e-12
end

module HostKernelTest
const block = Ref(1)
const thread = Ref(1)
blockIdx() = (x=block[],)
threadIdx() = (x=thread[],)
blockDim() = (x=3,)
gridDim() = (x=2,)
include(joinpath(@__DIR__, "..", "vendor", "SnpArrays", "src", "cuda_kernels.jl"))

function launch!(kernel, out, packed, input, means)
    for b in 1:2, t in 1:3
        block[] = b
        thread[] = t
        kernel(out, packed, input, means)
    end
end
end

@testset "CUDA kernel arithmetic on host (not a GPU test)" begin
    snps9 = SnpArray(undef, 9, 3)
    for j in axes(snps9, 2), i in axes(snps9, 1)
        snps9[i, j] = snps[mod1(i, size(snps, 1)), j]
    end
    for T in (Float32, Float64),
        (model, name) in ((SnpArrays.ADDITIVE_MODEL, "additive"),
                          (SnpArrays.DOMINANT_MODEL, "dominant"),
                          (SnpArrays.RECESSIVE_MODEL, "recessive")),
        impute in (false, true)
        cpu = SnpLinAlg{T}(snps9; model, impute)
        x = T.([0.5, -0.3, 0.7, 1.5, -1.0, 0.4, -0.6, 0.9, 0.2])
        v = T.(markers)
        suffix = impute ? "_meanimpute!" : "!"
        ax = getfield(HostKernelTest, Symbol("_snparray_cuda_ax_", name, suffix))
        atx = getfield(HostKernelTest, Symbol("_snparray_cuda_atx_", name, suffix))
        forward, transpose = zeros(T, length(x)), zeros(T, length(v))
        HostKernelTest.launch!(ax, forward, snps9.data, v, cpu.μ)
        HostKernelTest.launch!(atx, transpose, snps9.data, x, cpu.μ)
        atol = T == Float32 ? 3e-5 : 1e-10
        @test forward ≈ cpu * v atol=atol
        @test transpose ≈ cpu' * x atol=atol
    end
end

if backend == "cuda"
    Base.find_package("CUDA") === nothing &&
        error("CUDA.jl is not installed in the active environment; instantiate the GPU environment")
    @eval using CUDA
    CUDA.functional() || error("CUDA.jl is installed but no functional NVIDIA CUDA device is available")
    CUDA.allowscalar(false)
    @testset "Packed genotype products: CUDA" begin
        complete = SnpArray(undef, size(snps)...)
        for j in axes(snps, 2), i in axes(snps, 1)
            complete[i, j] = snps[i, j] == 1 ? UInt8(0) : snps[i, j]
        end
        other = [-0.4, 0.8, 0.3, -0.5, 1.2]
        for T in (Float32, Float64), (fixture, label) in ((snps, "missing"), (complete, "complete")),
            model in (SnpArrays.ADDITIVE_MODEL, SnpArrays.DOMINANT_MODEL, SnpArrays.RECESSIVE_MODEL),
            center in (false, true), scale in (false, true), impute in (false, true)
            @testset "$T $label $model center=$center scale=$scale impute=$impute" begin
                cpu = SnpLinAlg{T}(fixture; model, center, scale, impute)
                gpu = SnpArrays.CuSnpArray{T}(fixture; model, center, scale, impute)
                x, y, v = T.(individuals), T.(other), T.(markers)
                gx, gy, gv = CUDA.CuArray(x), CUDA.CuArray(y), CUDA.CuArray(v)
                forward = CUDA.zeros(T, length(x))
                transpose = CUDA.zeros(T, length(v))
                atol = T == Float32 ? 3e-5 : 1e-10
                rtol = T == Float32 ? 3e-5 : 1e-10
                @testset "forward" begin
                    mul!(forward, gpu, gv)
                    @test Array(forward) ≈ cpu * v atol=atol rtol=rtol
                end
                @testset "transpose" begin
                    mul!(transpose, gpu', gx)
                    @test Array(transpose) ≈ cpu' * x atol=atol rtol=rtol
                end
                @testset "composed product" begin
                    mul!(transpose, gpu', gx)
                    mul!(forward, gpu, transpose)
                    kx = Array(forward)
                    @test kx ≈ cpu * (cpu' * x) atol=atol rtol=rtol
                    mul!(transpose, gpu', gy)
                    mul!(forward, gpu, transpose)
                    ky = Array(forward)
                    @test dot(x, ky) ≈ dot(y, kx) atol=atol rtol=rtol
                    @test dot(x, kx) >= -atol
                end
            end
        end
    end
end
