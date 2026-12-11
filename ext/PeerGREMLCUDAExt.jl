module PeerGREMLCUDAExt

using CUDA
using LinearAlgebra
using SnpArrays
using PeerGREML
using PeerGREML: GenomicKernel, GenomicWorkspace, DenseGenomicKernel, DenseWorkspace,
                 columns!, gather!

# Hybrid backend: kernel products on the GPU; PCG, traces and incidences stay on the CPU.

# Packed genotypes. CuSnpArray multiplies vectors only, so batches loop over columns.
struct CUDAGenomicMatrix <: AbstractMatrix{Float64}
    cpu::SnpLinAlg{Float64}
end

Base.size(W::CUDAGenomicMatrix) = size(W.cpu)
Base.getindex(W::CUDAGenomicMatrix, i::Int, j::Int) = W.cpu[i, j]

struct CUDAWorkspace{G}
    W::G
    selected::CuVector{Float64}
    markers::CuVector{Float64}
    genetic::CuVector{Float64}
end

function PeerGREML.genomic_device_workspace(W::CUDAGenomicMatrix)
    CUDA.functional() || error("CUDA device is not functional")
    cpu = W.cpu
    # SnpArrays defines CuSnpArray through Requires.jl when CUDA loads, so it does not
    # exist while this extension is precompiled; resolve it at run time.
    CuSnpArray = getproperty(SnpArrays, :CuSnpArray)
    gpu = Base.invokelatest(CuSnpArray{Float64}, cpu.s; model=cpu.model, center=cpu.center,
                            scale=cpu.scale, impute=cpu.impute)
    return CUDAWorkspace(gpu, CUDA.zeros(Float64, size(W, 1)),
                         CUDA.zeros(Float64, size(W, 2)), CUDA.zeros(Float64, size(W, 1)))
end

function PeerGREML.genomic_product!(K::GenomicKernel{CUDAGenomicMatrix}, X::AbstractMatrix,
                                   ws::GenomicWorkspace)
    device = ws.device
    device isa CUDAWorkspace || error("CUDA genomic workspace is missing")
    w, ng = size(X, 2), length(K.genotyped)
    selected, genetic = columns!(ws.selected, w), columns!(ws.genetic, w)
    gather!(selected, X, K.genotyped)
    # Host scratch views are contiguous leading columns: copy columns as flat ranges.
    for c in 1:w
        CUDA.@sync begin
            copyto!(device.selected, 1, parent(selected), (c - 1) * ng + 1, ng)
            mul!(device.markers, device.W', device.selected)
            mul!(device.genetic, device.W, device.markers)
            copyto!(parent(genetic), (c - 1) * ng + 1, device.genetic, 1, ng)
        end
    end
    return genetic
end

function PeerGREML.cuda_kernel(K::GenomicKernel{<:SnpLinAlg{Float64}})
    CUDA.functional() || error("CUDA device is not functional")
    return GenomicKernel(CUDAGenomicMatrix(K.W), K.genotyped, K.n; diagonal=K.genomic_diagonal)
end

# Dense genotyped kernel: one cuBLAS matrix-matrix product per batch, in Float64. A
# Float32 matrix is converted in panels on the device, as on the CPU.
mutable struct CUDADenseWorkspace
    selected::CuMatrix{Float64}
    genetic::CuMatrix{Float64}
    panel::CuMatrix{Float64}
end

PeerGREML.dense_device_workspace(G::CuMatrix) =
    CUDADenseWorkspace((CuMatrix{Float64}(undef, size(G, 1), 0) for _ in 1:3)...)

device_product!(genetic, G::CuMatrix{Float64}, selected, _) = mul!(genetic, G, selected)

function device_product!(genetic, G::CuMatrix{Float32}, selected, device)
    fill!(genetic, 0)
    panel_width = PeerGREML.DENSE_PANEL
    size(device.panel, 2) < panel_width && (device.panel = CuMatrix{Float64}(undef, size(G, 1), panel_width))
    for first in 1:panel_width:size(G, 2)
        cols = first:min(first + panel_width - 1, size(G, 2))
        panel = view(device.panel, :, 1:length(cols))
        panel .= view(G, :, cols)
        mul!(genetic, panel, view(selected, cols, :), 1.0, 1.0)
    end
    return genetic
end

function PeerGREML.dense_product!(genetic, G::CuMatrix, selected, ws::DenseWorkspace)
    device, w, ng = ws.device, size(selected, 2), size(G, 1)
    if size(device.selected, 2) < w
        device.selected = CuMatrix{Float64}(undef, ng, w)
        device.genetic = CuMatrix{Float64}(undef, ng, w)
    end
    # Host scratch views are contiguous leading columns, so copy them as flat ranges.
    len = length(selected)
    CUDA.@sync begin
        copyto!(device.selected, 1, parent(selected), 1, len)
        device_product!(view(device.genetic, :, 1:w), G, view(device.selected, :, 1:w), device)
        copyto!(parent(genetic), 1, device.genetic, 1, len)
    end
    return genetic
end

function PeerGREML.cuda_kernel(K::DenseGenomicKernel{T, Matrix{T}}) where {T}
    CUDA.functional() || error("CUDA device is not functional")
    return DenseGenomicKernel(CuMatrix{T}(K.G), copy(K.genotyped), K.n, copy(K.genomic_diagonal))
end

end
