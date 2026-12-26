module PeerGREML

using LinearAlgebra
using Printf
using Random
using SparseArrays
using CSV
using JLD2
using SnpArrays
# The generic statistical verbs are those of StatsAPI, so they are the same functions as
# the ones StatsBase, GLM or MixedModels export and can be used together with them.
import StatsAPI: fit!, confint, loglikelihood, aic, bic
import StatsAPI: coef, vcov, stderror, nobs, dof_residual, residuals, fitted

export Phenotypes
export Kernel, GenomicKernel, DenseGenomicKernel, IdentityKernel, relationship
export GRM, build_grm, subset_grm, save_grm, load_grm
export Incidence, IdentityIncidence, MatrixIncidence, GroupExposure
export VarianceBlock
export GREMLModel, parameter_names, effect_covariances
export AIREMLSolver, fit!, ranef, marker_effects, genomic_values
export GREMLResult, snapshot, save_results, load_results
export parameter_covariance, standard_errors, near_boundary, delta_method, correlations, confint
export monte_carlo_errors
export coef, vcov, stderror, nobs, dof_residual, residuals, fitted
export loglikelihood!, loglikelihood, aic, bic, likelihood_ratio
export open_genotypes, fam_ids, load_data, group_exposure, group_incidence
export simulate, save_simulation
export cuda_kernel

include("operators/scratch.jl")
include("data/absorbed.jl")
include("data/phenotypes.jl")
include("data/grm.jl")
include("operators/kernels.jl")
include("operators/incidence.jl")
include("operators/blocks.jl")
include("operators/covariance.jl")
include("solve/pcg.jl")
include("solve/trace.jl")
include("fit/solver.jl")
include("fit/model.jl")
include("fit/reml.jl")
include("fit/parameterization.jl")
include("fit/progress.jl")
include("fit/aireml.jl")
include("results.jl")
include("inference.jl")
include("result_io.jl")
include("loglikelihood.jl")
include("ranef.jl")
include("marker_effects.jl")
include("data/genotypes.jl")
include("data/grm_build.jl")
include("data/exposure.jl")
include("simulation.jl")
include("show.jl")

"""
    cuda_kernel(kernel::GenomicKernel)

Return a kernel whose genotype products run on a CUDA device. Requires `using CUDA`.
"""
function cuda_kernel end

end
