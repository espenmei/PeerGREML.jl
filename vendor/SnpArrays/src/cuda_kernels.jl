for (_ftn!, expr) in [
        (:_snparray_cuda_ax_additive!, :(((Aij >= 2) + (Aij >= 3)) * v[j])),
        (:_snparray_cuda_ax_dominant!, :((Aij >= 2) * v[j])),
        (:_snparray_cuda_ax_recessive!, :((Aij >= 3) * v[j])),
        (:_snparray_cuda_ax_additive_meanimpute!, :(((Aij >= 2) + (Aij >= 3) + (Aij == 1) * μ[j]) * v[j])),
        (:_snparray_cuda_ax_dominant_meanimpute!, :(((Aij >= 2) + (Aij == 1) * μ[j]) * v[j])),
        (:_snparray_cuda_ax_recessive_meanimpute!, :(((Aij >= 3) + (Aij == 1) * μ[j]) * v[j]))
    ]
    @eval begin
        function $_ftn!(out, s, v, μ)
            packedstride = size(s, 1)
            index_x = (blockIdx().x - 1) * blockDim().x + threadIdx().x
            stride_x = blockDim().x * gridDim().x
            for i = index_x:stride_x:length(out)
                outi = zero(eltype(out))
                for j = 1:length(v)
                    k = 2 * ((i-1) & 3)
                    block = s[(j-1) * packedstride + ((i-1) >> 2) + 1]
                    Aij = (block >> k) & 3
                    @inbounds outi += $expr
                end
                out[i] = outi
            end
        end
    end
end

for (_ftn!, expr) in [
        (:_snparray_cuda_atx_additive!, :((((Aij >= 2) + (Aij >= 3))) * v[j])),
        (:_snparray_cuda_atx_dominant!, :((Aij >= 2) * v[j])),
        (:_snparray_cuda_atx_recessive!, :((Aij >= 3) * v[j])),
        (:_snparray_cuda_atx_additive_meanimpute!, :(((Aij >= 2) + (Aij >= 3) + (Aij == 1) * μ[i]) * v[j])),
        (:_snparray_cuda_atx_dominant_meanimpute!, :(((Aij >= 2) + (Aij == 1) * μ[i]) * v[j])),
        (:_snparray_cuda_atx_recessive_meanimpute!, :(((Aij >= 3) + (Aij == 1) * μ[i]) * v[j]))
    ]
    @eval begin
        function $_ftn!(out, s, v, μ)
            packedstride = size(s, 1)
            index_x = (blockIdx().x - 1) * blockDim().x + threadIdx().x
            stride_x = blockDim().x * gridDim().x
            for i = index_x:stride_x:length(out)
                outi = zero(eltype(out))
                for j = 1:length(v)
                    k = 2 * ((j-1) & 3)
                    block = s[(i-1) * packedstride + ((j-1) >> 2) + 1]
                    Aij = (block >> k) & 3
                    @inbounds outi += $expr
                end
                out[i] = outi
            end
        end
    end
end
