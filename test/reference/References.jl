# Independent dense references for small problems. Never used by the package itself.
module References

using LinearAlgebra
using SnpArrays
import GREMLModels
using PeerGREML: Phenotypes, GenomicKernel

export dense_kernel

dense_genotypes(W::SnpLinAlg) = convert(Matrix{Float64}, W.s; center=true, scale=true, impute=true)
dense_genotypes(W::AbstractMatrix) = Matrix(W)

"""Dense K = blockdiag(W W' / m, I) built directly from the genotypes."""
function dense_kernel(K::GenomicKernel)
    W = dense_genotypes(K.W)
    D = Matrix{Float64}(I, K.n, K.n)
    D[K.genotyped, K.genotyped] = W * W' / size(W, 2)
    return D
end

"""REML projection P and its pieces for a dense V."""
function projection(V, X)
    Vinv = inv(Symmetric(V))
    return Vinv - Vinv * X * ((X' * Vinv * X) \ (X' * Vinv))
end

"""Exact score and AI for dense derivative matrices dV_j."""
function score_ai(V, X, y, components)
    P = projection(V, X)
    Py = P * y
    D = hcat((C * Py for C in components)...)
    score = [0.5 * (dot(Py, view(D, :, j)) - tr(P * components[j])) for j in eachindex(components)]
    return score, (D' * P * D) / 2
end

"""Direct model fitted by GREMLModels.jl (dense, derivative-free REML)."""
function gremlmodels_fit(ph::Phenotypes, K::GenomicKernel; max_n=500)
    n = length(ph.y)
    n <= max_n || throw(ArgumentError("dense reference is limited to $max_n outcomes"))
    data = GREMLModels.GREMLData(ph.y, ph.X, [Symmetric(dense_kernel(K)), Diagonal(ones(n))])
    model = GREMLModels.GREMLModel(data, [0.5, 0.5], [0.0, 0.0], true)
    solver = GREMLModels.NLoptSolver(xtol_abs=1e-11, ftol_abs=1e-12, ftol_rel=1e-14, maxfeval=3000)
    GREMLModels.fit!(model, solver; verbose=false)
    model.opt.ret in (:SUCCESS, :STOPVAL_REACHED, :FTOL_REACHED, :XTOL_REACHED) ||
        error("GREMLModels optimization did not converge: $(model.opt.ret)")
    return model
end

function gremlmodels_objective(ph::Phenotypes, K::GenomicKernel, theta)
    n = length(ph.y)
    data = GREMLModels.GREMLData(ph.y, ph.X, [Symmetric(dense_kernel(K)), Diagonal(ones(n))])
    model = GREMLModels.GREMLModel(data, copy(theta), [0.0, 0.0], true)
    GREMLModels.update!(model, theta)
    return GREMLModels.objective(model)
end

"""Spectral profile REML for the direct model (eigendecomposition of the genotyped block)."""
function spectral_data(ph::Phenotypes, K::GenomicKernel)
    n, p = size(ph.X)
    ids = K.genotyped
    W = dense_genotypes(K.W)
    G = Matrix{Float64}(undef, length(ids), length(ids))
    BLAS.syrk!('U', 'N', inv(Float64(size(W, 2))), W, 0.0, G)
    E = eigen!(Symmetric(G, :U))
    YX = hcat(ph.X, ph.y)
    genotyped = falses(n)
    genotyped[ids] .= true
    R = qr(YX[.!genotyped, :]).R
    return (; n, p, eigenvalues=max.(E.values, 0.0), rotated=E.vectors' * YX[ids, :], R)
end

function profile_reml(data, fraction)
    (; n, p, eigenvalues, rotated, R) = data
    d = @. (1 - fraction) + fraction * eigenvalues
    X, y = view(rotated, :, 1:p), view(rotated, :, p + 1)
    Xu, yu = view(R, :, 1:p), view(R, :, p + 1)
    weights = inv.(d)
    factor = cholesky(Symmetric(X' * (weights .* X) + Xu' * Xu))
    beta = factor \ (X' * (weights .* y) + Xu' * yu)
    scale = (dot(weights, abs2.(y - X * beta)) + sum(abs2, yu - Xu * beta)) / (n - p)
    objective = (sum(log, d) + logdet(factor) + (n - p) * (log(scale) + 1)) / 2
    return (; objective, beta, parameters=[fraction * scale, (1 - fraction) * scale])
end

function spectral_fit(data)
    grid = range(0.0, 1 - 1e-8; length=33)
    profiles = [profile_reml(data, h) for h in grid]
    best = argmin([r.objective for r in profiles])
    a, b = grid[max(1, best - 1)], grid[min(length(grid), best + 1)]
    ratio = (sqrt(5.0) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = profile_reml(data, c), profile_reml(data, d)
    while b - a > 1e-9
        if fc.objective < fd.objective
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = profile_reml(data, c)
        else
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = profile_reml(data, d)
        end
    end
    candidate = fc.objective < fd.objective ? fc : fd
    return candidate.objective < profiles[best].objective ? candidate : profiles[best]
end

end
