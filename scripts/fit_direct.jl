# Fit the direct model to saved data (outcomes.csv + genotypes.{bed,bim,fam}).
# Usage: julia --project=. scripts/fit_direct.jl [data_directory]
using PeerGREML
using LinearAlgebra

BLAS.set_num_threads(Threads.nthreads())
length(ARGS) <= 1 || error("Usage: julia --project=. scripts/fit_direct.jl [data_directory]")
directory = isempty(ARGS) ? joinpath(@__DIR__, "..", "data") : ARGS[1]
(; phenotypes, kernel) = load_data(directory)
solver = AIREMLSolver(verbose=true)
model = fit!(GREMLModel(phenotypes, VarianceBlock(kernel, I; effects=(:direct,))), solver)
display(snapshot(model; solver))
println()
model.status === :converged || exit(1)
