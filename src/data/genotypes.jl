"""
    open_genotypes(plink_prefix)

Open SNP-major PLINK files and return a centred, scaled, mean-imputed `SnpLinAlg`.
The caller supplies the mapping from FAM rows to outcome rows.
"""
function open_genotypes(plink_prefix::AbstractString)
    bed, bim, fam = (plink_prefix * suffix for suffix in (".bed", ".bim", ".fam"))
    for path in (bed, bim, fam)
        isfile(path) || throw(ArgumentError("PLINK file not found: $path"))
    end
    n, m = countlines(fam), countlines(bim)
    n > 0 && m > 0 || throw(ArgumentError("PLINK files must contain samples and markers"))
    snps = SnpArray(bed, n)
    size(snps, 2) == m || throw(DimensionMismatch("BED and BIM marker counts differ"))
    return SnpLinAlg{Float64}(snps; center=true, scale=true, impute=true)
end

"""
    fam_ids(plink_prefix)

Individual IDs (IID, the second FAM column) in genotype row order.
"""
function fam_ids(plink_prefix::AbstractString)
    return open(plink_prefix * ".fam") do io
        map(eachline(io)) do line
            fields = split(line; limit=3)
            length(fields) >= 2 || throw(ArgumentError("FAM row is missing its IID"))
            String(fields[2])
        end
    end
end

"""
    load_data(directory) -> (; phenotypes, kernel)

Read `outcomes.csv` (columns `id`, `y`) and PLINK files `genotypes.*`; FAM IIDs are
matched to outcome IDs. The fixed effects are an intercept.
"""
function load_data(directory::AbstractString)
    rows = CSV.File(joinpath(directory, "outcomes.csv");
                    types=Dict(:id => String, :y => Float64), strict=true)
    (:id in propertynames(rows) && :y in propertynames(rows)) ||
        throw(ArgumentError("outcomes.csv must contain id and y columns"))
    ids = String[]
    y = Float64[]
    for row in rows
        ismissing(row.id) && throw(ArgumentError("outcome ID is missing"))
        ismissing(row.y) && throw(ArgumentError("outcome is missing for $(row.id)"))
        push!(ids, row.id)
        push!(y, row.y)
    end
    isempty(ids) && throw(ArgumentError("outcomes.csv is empty"))
    allunique(ids) || throw(ArgumentError("duplicate outcome ID"))
    prefix = joinpath(directory, "genotypes")
    W = open_genotypes(prefix)
    genotype_ids = fam_ids(prefix)
    allunique(genotype_ids) || throw(ArgumentError("duplicate IID in genotype FAM file"))
    positions = Dict(id => i for (i, id) in enumerate(ids))
    all(id -> haskey(positions, id), genotype_ids) ||
        throw(ArgumentError("every genotype IID must have an outcome"))
    genotyped = [positions[id] for id in genotype_ids]
    return (; phenotypes=Phenotypes(y), kernel=GenomicKernel(W, genotyped, length(y)))
end
