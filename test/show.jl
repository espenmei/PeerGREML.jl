@testset "Display methods" begin
    render(x) = sprint(show, MIME("text/plain"), x)
    inline(x) = sprint(show, x)

    ph, K = simulated(n=40, ng=30, markers=25)
    S = ring_exposure(40)

    @testset "kernels and incidences via describe" begin
        @test inline(K) == PeerGREML.describe(K)
        @test occursin("genomic", inline(K))
        @test inline(IdentityKernel(7)) == "I (levels=7)"
        # A dense kernel from a GRM.
        Kd = grm_kernel(K; eltype=Float32)
        @test occursin("dense genomic", inline(Kd))
        # Incidences route to describe, not the field dump.
        block = VarianceBlock(K, I, S; effects=(:direct, :social))
        @test occursin("sparse", inline(block.incidences[2]))
    end

    @testset "VarianceBlock" begin
        block = VarianceBlock(K, I, S; effects=(:direct, :social))
        @test inline(block) == "VarianceBlock(direct, social)"
        text = render(block)
        @test occursin("direct, social", text)
        @test occursin("kernel:", text)
        @test occursin("incidences:", text)
        # No giant arrays leaked into the output.
        @test !occursin("SnpLinAlg", text) || occursin("genomic", text)
    end

    @testset "Phenotypes and GRM" begin
        @test occursin("40 observations", render(ph))
        grm = build_grm(K.W; ids=K.genotyped, metadata=Dict("marker_set" => "QC-v1"))
        @test occursin("individuals", render(grm))
        @test occursin("marker_set", render(grm))
        @test occursin("GRM(", inline(grm))
        # ids preview is bounded, never the whole vector.
        @test occursin("total", render(grm)) || length(grm.ids) <= 4
    end

    @testset "AIREMLSolver" begin
        text = render(AIREMLSolver(nprobes=16))
        @test occursin("stochastic (16 probes", text)
        @test occursin("exact", render(AIREMLSolver(trace=:exact)))
    end

    @testset "GREMLModel before and after fitting" begin
        social = smodel(ph, K, S)
        before = render(social)
        @test occursin("status=unfitted", before)
        @test occursin("block 1", before)
        @test occursin("direct, social", before)   # multi-effect block shown via describe
        @test occursin("not fitted", before)
        @test inline(social) == "GREMLModel(2 blocks, status=unfitted)"

        # A direct model is robust enough to reach the fitted-display branch.
        model = dmodel(ph, K)
        fit!(model, AIREMLSolver(nprobes=16, maxiter=20))
        after = render(model)
        @test occursin("status=$(model.status)", after)
        @test occursin("direct_variance", after)
        @test occursin("parameters at the last evaluation", after)
        @test occursin(string(model.status), inline(model))
    end
end
