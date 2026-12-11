# Usage: julia --project=. scripts/simulate.jl [output_directory]
using PeerGREML

length(ARGS) <= 1 || error("Usage: julia --project=. scripts/simulate.jl [output_directory]")
directory = isempty(ARGS) ? joinpath(@__DIR__, "..", "data") : ARGS[1]
save_simulation(directory, simulate())
println("Wrote simulated PLINK files and outcomes to $directory")
