using Test
using LinearAlgebra
using Random
using SparseArrays
using CSV
using SnpArrays
using IterativeSolvers
using Logging
using PeerGREML
using PeerGREML: score_ai!, cg_solve, cg_solve!, update_covariance!, trace_probes,
                 kernel_mul!, kernel_workspace, kernel_diagonal, cholesky_parameters,
                 natural_parameters!, cholesky_jacobian!
include(joinpath(@__DIR__, "reference", "References.jl"))
using .References

BLAS.set_num_threads(1)

function simulated(; kwargs...)
    sim = simulate(; kwargs...)
    W = SnpLinAlg{Float64}(sim.snps; center=true, scale=true, impute=true)
    return Phenotypes(sim.y), GenomicKernel(W, sim.genotyped, length(sim.y))
end

"""Dense kernel with the levels of the packed kernel `K`, by way of a `GRM`."""
grm_kernel(K; kwargs...) =
    DenseGenomicKernel(build_grm(K.W; ids=K.genotyped, kwargs...); level_ids=1:K.n)

dmodel(ph, K) = GREMLModel(ph, VarianceBlock(K, I; effects=(:direct,)))
smodel(ph, K, S) = GREMLModel(ph, VarianceBlock(K, I, S; effects=(:direct, :social)))

function ring_exposure(n)
    S = spzeros(n, n)
    for i in 1:n
        S[i, mod1(i + 1, n)] = 0.6
        S[i, mod1(i + 3, n)] = 0.4
    end
    return S
end

exact_probes(n) = sqrt(n) .* Matrix{Float64}(I, n, n)

"""Dense dV for parameter (r, s) of a block with incidences Zs and kernel Kd."""
pair_component(Zr, Zs, Kd, r, s) = r == s ? Zr * Kd * Zr' : Zr * Kd * Zs' + Zs * Kd * Zr'

"""Outcome drawn from N(1, V) for a dense covariance V."""
draw_outcome(V, seed) = ones(size(V, 1)) + cholesky(Symmetric(V)).L * randn(MersenneTwister(seed), size(V, 1))

include("operators.jl")
include("fitting.jl")
include("absorbed.jl")
include("data.jl")
include("trio_peer.jl")
include("general_models.jl")
include("show.jl")
include("loglikelihood.jl")
include("inference.jl")
