"""
    simulate(; n=200, ng=150, markers=100, genetic_var=0.6, residual_var=0.4,
             intercept=1.0, seed=42)

Simulate a direct genomic model with `ng` genotyped of `n` individuals and independent
markers (monomorphic markers are rejected). Returns `(; y, genotyped, snps, ...)`.
"""
function simulate(; n=200, ng=150, markers=100, genetic_var=0.6,
                  residual_var=0.4, intercept=1.0, seed=42)
    n > 1 && 2 <= ng <= n && markers > 0 ||
        throw(ArgumentError("require n > 1, 2 <= ng <= n, and markers > 0"))
    genetic_var >= 0 && residual_var > 0 ||
        throw(ArgumentError("genetic variance must be nonnegative and residual variance positive"))
    rng = MersenneTwister(seed)
    genotyped = sort(randperm(rng, n)[1:ng])
    snps = SnpArray(undef, ng, markers)
    fill!(snps, 0x00)
    for j in 1:markers
        p = 0.1 + 0.4 * rand(rng)
        while true
            total = 0
            for i in 1:ng
                dosage = (rand(rng) < p) + (rand(rng) < p)
                total += dosage
                snps[i, j] = UInt8(iszero(dosage) ? 0 : dosage + 1)
            end
            0 < total < 2ng && break
        end
    end
    W = SnpLinAlg{Float64}(snps; center=true, scale=true, impute=true)
    g = sqrt(genetic_var) .* randn(rng, n)
    g[genotyped] = sqrt(genetic_var / markers) .* (W * randn(rng, markers))
    y = intercept .+ g .+ sqrt(residual_var) .* randn(rng, n)
    return (; y, genotyped, snps, genetic_var, residual_var, intercept, seed)
end

"""
    save_simulation(directory, simulation)

Write `genotypes.{bed,bim,fam}`, `outcomes.csv` and `truth.csv`; refuses to overwrite.
"""
function save_simulation(directory::AbstractString, simulation)
    filenames = ["genotypes.bed", "genotypes.bim", "genotypes.fam", "outcomes.csv", "truth.csv"]
    any(name -> ispath(joinpath(directory, name)), filenames) &&
        throw(ArgumentError("simulation output already exists in $directory"))
    mkpath(directory)
    prefix = joinpath(directory, "genotypes")
    open(prefix * ".bed", "w") do io
        write(io, 0x1b6c)
        write(io, 0x01)
        write(io, simulation.snps.data)
    end
    open(prefix * ".fam", "w") do io
        for id in simulation.genotyped
            println(io, "family_$id\tid_$id\t0\t0\t0\t-9")
        end
    end
    open(prefix * ".bim", "w") do io
        for j in axes(simulation.snps, 2)
            println(io, "1\tsnp_$j\t0\t$j\tA\tG")
        end
    end
    CSV.write(joinpath(directory, "outcomes.csv"),
              [(; id="id_$i", y=simulation.y[i]) for i in eachindex(simulation.y)])
    CSV.write(joinpath(directory, "truth.csv"),
              [(; genetic_var=simulation.genetic_var, residual_var=simulation.residual_var,
                 intercept=simulation.intercept, seed=simulation.seed)])
    return directory
end
