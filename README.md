# PeerGREML.jl

PeerGREML fits Gaussian linear mixed models by REML when the data are too large to form
the covariance matrix `V` or the relationship matrix `K`. It estimates variance
components for direct and social (indirect) genetic effects, maternal and trio models,
GxE, random regression (reaction norms) and group or environmental random effects.

- **One engine, many models.** A model is a list of *variance blocks*. There are no
  model-specific constructors: a new model is a new set of blocks, not new code.
- **Matrix-free.** Every computation is a product with `V`, streamed from packed PLINK
  genotypes or taken from a precomputed GRM. `V`, `K` and the mixed-model equations are
  never formed.
- **What you get.** Variance components with standard errors, the Monte Carlo error left
  by the stochastic trace, fixed effects, BLUPs of the random effects, marker effects,
  and (on request) the restricted log-likelihood with AIC and BIC.
- **Where it runs.** Multithreaded CPU, with optional GPU kernel products through CUDA.

The name reflects the social ("peer") effects the package was first built for; the
estimator is general.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [The model](#the-model)
- [Aligning observations, levels and genotypes](#aligning-observations-levels-and-genotypes)
- [Building models](#building-models)
  - [Inputs](#inputs)
  - [Social exposure: sums and means of group peers](#social-exposure-sums-and-means-of-group-peers)
  - [Peers and parents without outcomes](#peers-and-parents-without-outcomes)
  - [GxE and random regression](#gxe-and-random-regression)
  - [Many fixed effects: absorbed designs](#many-fixed-effects-absorbed-designs)
- [Genomic kernels: streamed or dense](#genomic-kernels-streamed-or-dense)
- [Results and inference](#results-and-inference)
  - [How many probes?](#how-many-probes)
  - [What the inference supports](#what-the-inference-supports)
  - [Random effects, marker effects and prediction](#random-effects-marker-effects-and-prediction)
  - [Model comparison: log-likelihood, AIC and BIC](#model-comparison-log-likelihood-aic-and-bic)
  - [Restarting a fit](#restarting-a-fit)
- [The solver](#the-solver)
- [Performance](#performance)
- [What the classroom peer model estimates](#what-the-classroom-peer-model-estimates)
- [Trio and classroom peer simulation](#trio-and-classroom-peer-simulation)
- [Extending](#extending)
- [Layout and development](#layout-and-development)

## Installation

The package is not registered. It needs Julia 1.11 or later and uses the patched
SnpArrays in `vendor/SnpArrays`, which the project file points to. Clone the repository
and instantiate its environment:

```sh
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

Do not replace the vendored SnpArrays with the registered release: the fork fixes GPU
mean imputation and gives concurrent packed CPU fits independent scratch.

## Quick start

A fit needs three things in the same row order: outcomes `y`, a fixed-effect design `X`,
and a kernel that says which genotype row belongs to which observation.

```julia
using PeerGREML, SnpArrays, LinearAlgebra

BLAS.set_num_threads(Threads.nthreads())         # CPU fits: see "Threads" under Performance
W = open_genotypes("genotypes")                  # centred, scaled, mean-imputed PLINK genotypes
K = GenomicKernel(W, genotyped_rows, n)          # genotype row k belongs to outcome row genotyped_rows[k]
ph = Phenotypes(y, X; names=["intercept", "age"])
solver = AIREMLSolver(nprobes=32)

# Direct model: y = Xb + g + e
direct = fit!(GREMLModel(ph, VarianceBlock(K, I; effects=(:direct,))), solver)

# Social model: y = Xb + g_d + S g_s + e, with S[i, j] the exposure of i to j
S = GroupExposure(groups; weights=:mean)         # or :sum, or any sparse n x n exposure
social = fit!(GREMLModel(ph, VarianceBlock(K, I, S; effects=(:direct, :social))), solver)

# Any number of blocks: add a group random effect
Z, levels = group_incidence(groups)
model = GREMLModel(ph, VarianceBlock(K, I, S; effects=(:direct, :social)),
                   VarianceBlock(I, Z; effects=(:group,)))
fit!(model, solver)
```

Here `n = length(y)`, and `genotyped_rows[k]` is the **1-based row of `y`** for row `k` of
`W`, not a person ID. Getting this right is the caller's job and nothing checks it: read
[Aligning observations, levels and genotypes](#aligning-observations-levels-and-genotypes)
before a real analysis.

Look at the fit:

```julia
social.status                 # :converged, or :iteration_limit (not converged)
result = snapshot(social)     # the statistical fit, without data
result                        # shows estimates and standard errors
```

```text
GREMLResult (status=converged, iterations=3, n=4000)
  parameter              estimate    std. error
  direct_variance        0.510114     0.0414402
  residual_variance      0.480667     0.0352389
  fixed effect           estimate    std. error
  intercept              0.995022     0.0109621
  Monte Carlo error from 64 trace probes: at most 0.11 standard errors (monte_carlo_errors)
```

(This display is from a direct model on simulated data.) Then use it:

```julia
standard_errors(social)       # (; parameters, beta)
correlations(social)          # the direct-social correlation with its standard error
effect_covariances(social)    # [:direct, :social] => Σ, [:residual] => ...
ranef(social)                 # BLUPs: .direct, .social, .residual
save_results(result, "social.jld2")   # some tens of kilobytes, no individual-level data
```

**Three things to check after every fit:**

1. `model.status === :converged`. `:iteration_limit` is not convergence.
2. `near_boundary(model)` is empty. A variance near zero or a correlation of ±1 is on the
   boundary, where standard errors do not describe the uncertainty.
3. The Monte Carlo error is a small fraction of the standard errors (the last line of
   the display, or `monte_carlo_errors(model)`). If not, use more probes: see
   [How many probes?](#how-many-probes)

## The model

Every model is a sum of *variance blocks* plus a residual:

$$
y = X\beta + \sum_b \sum_{r=1}^{k_b} Z_{br}\,u_{br} + e,\qquad
\begin{bmatrix}u_{b1}\\ \vdots \\ u_{bk_b}\end{bmatrix} \sim N(0, \Sigma_b \otimes K_b),
$$

so that

$$
V = \sum_b \sum_{r,s} \Sigma_b[r,s]\; Z_{br} K_b Z_{bs}^\top + \sigma^2_e I .
$$

A block has three ingredients:

- a **kernel** `K_b`: the relationship structure among the *levels* (individuals, groups)
  of its effects;
- `k_b` **incidences** `Z_b1, …, Z_bk`: each maps the levels of one effect to the
  observations;
- a `k_b x k_b` **covariance** `Σ_b` of those effects. Its entries are the parameters
  that are estimated.

`VarianceBlock(kernel, incidences...; effects=(names...))` writes one block. `GREMLModel`
takes the phenotypes and any number of blocks, and always appends the residual block.

| Model | Block | What `Σ` captures |
|---|---|---|
| Direct genetic | `VarianceBlock(K, I; effects=(:direct,))` | genetic variance (1x1) |
| Social / IGE | `VarianceBlock(K, I, S; effects=(:direct, :social))` — `I` maps each individual's own effect, `S` the peer exposure | direct and social variances, and their covariance (2x2) |
| Maternal | `VarianceBlock(K, I, Zm; effects=(:direct, :maternal))` — `Zm` maps each offspring to its mother | direct and maternal variances, and their covariance (2x2) |
| Trio (GCTA) | `VarianceBlock(K, I, Zmo, Zfa; effects=(:offspring, :mother, :father))` — `Zmo`/`Zfa` map each offspring to its mother/father | 3x3 covariance of the offspring, maternal and paternal genetic effects |
| GxE (character state) | `VarianceBlock(K, Z1, Z2; effects=(:env1, :env2))` — `Ze` selects the observations made in environment `e` | per-environment variances and their covariance; a correlation below 1 is the GxE |
| Random regression (reaction norm) | `VarianceBlock(K, Z0, Z1; effects=(:intercept, :slope))` — `Zk = diag(φk(t)) Z` weights the individual's effect by basis term `φk` of a covariate `t` | (co)variances of the reaction-norm coefficients |
| Group / environmental | `VarianceBlock(I, Z; effects=(:group,))` — `Z` has one column per group | shared-environment variance (1x1) |
| Residual (always added) | `K = I`, `Z = I` | residual variance |

The social, maternal and trio models are the same construction with more incidences:
each extra effect is one more `Z` in the same block, and `Σ` grows to hold its variance
and its covariances with the others. The direct model is the social model without the
social effect. GxE and random regression reuse the same machinery, with effects that are
specific to an environment or a basis term rather than to a role.

**Parameter order.** Within a block: the variances in effect order, then the covariances
`(1,2), (1,3), (2,3), …`. Blocks follow in the order given, and the residual variance is
last. `parameter_names(model)` lists them. For the social model:
`[direct_variance, social_variance, direct_social_covariance, residual_variance]`.

**Kernels.** `GenomicKernel` (streams packed genotypes), `DenseGenomicKernel` (a
precomputed GRM), `IdentityKernel`, or `I` for independent levels. Any `Kernel` subtype
plugs in (see [Extending](#extending)). Pedigree (`A`) and single-step (`H`) kernels are
planned.

The test suite checks the score and average information of the direct, social, group,
GxE and random-regression models against independent dense references.

## Aligning observations, levels and genotypes

Getting this alignment right is the single most error-prone step, and a wrong alignment
produces a clean-looking but incorrect fit: nothing throws. There are three indexed
sets, and the package never guesses how they line up. You state it.

1. **Observations** `1:n_obs`: the rows of `y`, `X`, and every incidence `Z`.
2. **Kernel levels** `1:n`: the individuals the kernel is defined over. They are the
   columns of the incidences, and the rows and columns of the relationship structure.
3. **Marker rows** `1:ng`: the rows of the genotype operator `W` (or of the GRM), one
   per genotyped individual.

Two maps connect them, and each belongs to a different object:

- **Incidence: levels to observations.** An incidence `Z` is `n_obs x n`: `Z[i, ℓ]` is
  how much level `ℓ` contributes to observation `i`. `I` is the special case
  `n = n_obs` with each observation its own level, in `y` order. `S` (peer exposure), a
  selection matrix for parents, or `diag(φ_k(t)) Z` (random regression) are
  non-identity incidences. An incidence does **not** carry genotypes.
- **Kernel: marker rows to levels.** `GenomicKernel(W, genotyped, n)` says *genotype
  row `k` of `W` belongs to level `genotyped[k]`*. So `genotyped` is read **by genotype
  row**, in `W`'s row order, and its values are **level indices** in `1:n`. The
  relationship structure is `K = blockdiag(W W'/m, I)`: a level that appears in
  `genotyped` gets its genomic value; a level that does not gets unit variance and no
  covariance (it is treated as an independent individual, not dropped). For a dense
  kernel, `DenseGenomicKernel(grm; level_ids)` matches the GRM's stored IDs to levels in
  the same way.

The common direct model uses `Z = I`, so levels **are** observations and `genotyped[k]`
is simply the `y`-row of genotype row `k`. Suppose `y` has four observations and only
observations 2 and 4 are genotyped, as rows 1 and 2 of `W`:

```julia
# W row 1 -> y row 2, W row 2 -> y row 4; four observations, four levels (= observations)
K = GenomicKernel(W, [2, 4], 4)
model = fit!(GREMLModel(Phenotypes(y, X), VarianceBlock(K, I; effects=(:direct,))), solver)
```

Rules that keep the three sets consistent:

- `genotyped` is aligned to `W` **by row**: `genotyped[k]` must be the level of `W`'s
  row `k`. Permuting `y` (or `W`) without permuting `genotyped` the same way silently
  changes which genotype is attributed to whom.
- With `Z = I`, `genotyped[k]` is a **1-based row of `y`**, not a person ID. The package
  does no ID matching here; sample selection and ID linkage belong to the caller.
  (`load_data` and the trio simulator do it for you by matching FAM IIDs to outcome IDs
  as strings.)
- Levels need not have outcomes. See
  [Peers and parents without outcomes](#peers-and-parents-without-outcomes).
- For `marker_effects` on a `DenseGenomicKernel` fit, the markers you supply must be the
  same `W`, in the **GRM's row order**. This is verified against the GRM
  (`W W'/m ≈ G`).
- Keep BIM in BED marker order, align `groups` and `S` to `y`, and exclude monomorphic
  and all-missing markers.

## Building models

### Inputs

`Phenotypes(y, X; names, absorb)` holds the outcomes and fixed effects:

- `y` is a finite outcome vector and `X` a finite design with full column rank, in the
  same row order. Include an intercept in `X` if you want one; `Phenotypes(y)` alone
  uses an intercept.
- A zero column or linearly dependent columns (a constant together with a full set of
  dummies, say) are refused when the `Phenotypes` are created.
- `names` labels the columns of `X` in results. The default is `X[1]`, `X[2]`, …, and
  `intercept` for the default design.
- Thousands of fixed effects (one per school, say) go in `absorb`, not in `X`: see
  [Many fixed effects](#many-fixed-effects-absorbed-designs).

For an intercept-only fit from files, `load_data(directory)` reads `outcomes.csv`
(columns `id`, `y`) and SNP-major PLINK `genotypes.{bed,bim,fam}`. It matches FAM IIDs
to outcome IDs as strings: both must be unique, every IID must have an outcome, and
outcomes may lack genotypes. It returns `(; phenotypes, kernel)`.

### Social exposure: sums and means of group peers

`GroupExposure(groups; weights)` is the exposure of every observation to the other
members of its group, with one group ID per observation in outcome order:

- `weights=:sum`: `S[i, j] = 1` for peers `j` of `i`. The outcome receives the **sum** of
  the peers' social effects, so the social contribution grows with group size.
- `weights=:mean`: `S[i, j] = 1 / (group size - 1)`. The outcome receives their **mean**.

The two weightings put the social variance on different scales, and with unequal group
sizes they are different models. With one common group size `g` they are the same model:
the mean-scale social variance is `(g - 1)²` times the sum-scale one, and the covariance
`(g - 1)` times. Do not apply formulas derived for one scale to estimates on the other.

A `GroupExposure` never stores the matrix: products go through the group totals
(`S u = weight * (group total - u)`), one pass over the observations per right-hand side
whatever the group sizes. Its weighting is recorded in the saved result. Any other
exposure (peers without outcomes, unequal weights within a group, several groups per
individual) is passed as a sparse matrix, which a saved result records only by its size.
`sparse(S)` or `group_exposure(groups; weights)` gives the same exposure as a sparse
matrix, e.g. to simulate outcomes.

### Peers and parents without outcomes

Kernel levels are individuals, not necessarily observations. With incidence `I` the
levels are the observations. To let individuals without an outcome exert effects
(parents in the trio and maternal models, peers in the social model), make the levels
*all* `m` individuals and pass non-identity incidences: an `n_obs x m` selection matrix
for the direct effect and an `n_obs x m` exposure or parent matrix for the others.

```julia
K = GenomicKernel(W, genotyped, m)               # levels: all m individuals
VarianceBlock(K, Zdirect, S; effects=(:direct, :social))
```

### GxE and random regression

**GxE (character state).** Correlated environment-specific genetic effects: effect `e`
acts only on the observations made in environment `e`, so a genetic correlation below 1
between environments is the GxE.

```julia
env = [...]                                      # environment of each observation
Ze(e) = sparse(1:n, 1:n, Float64.(env .== e), n, n)
gxe = GREMLModel(ph, VarianceBlock(K, Ze(1), Ze(2), Ze(3); effects=(:e1, :e2, :e3)))
# parameters: e1/e2/e3 variances, their covariances, then residual
```

**Random regression (reaction norms).** Correlated random coefficients of a basis in a
continuous covariate `t` (age, time, an environmental gradient). Incidence `Z_k` carries
the basis term `φ_k`, with `individual[i]` the level of observation `i`:

```julia
Z0 = sparse(1:n, individual, 1.0, n, m)          # φ0(t) = 1
Z1 = sparse(1:n, individual, t,   n, m)          # φ1(t) = t  (linear reaction norm)
rrm = GREMLModel(ph, VarianceBlock(K, Z0, Z1; effects=(:intercept, :slope)))
# parameters: intercept/slope variances, their covariance, then residual
```

Higher-order bases (quadratic, Legendre) add more incidences and a larger `Σ`. A
permanent-environment effect is another block with `K = I`.

### Many fixed effects: absorbed designs

A fixed effect for every school, or every school cohort, means thousands of
fixed-effect columns. As columns of `X`, each costs one CG solve per REML evaluation and
a dense `n`-vector in several buffers. `Phenotypes(y, X; absorb=W)` *absorbs* the
columns of `W` instead: they are adjusted for exactly, but their coefficients are not
computed.

```julia
Zs, _ = group_incidence(school)                     # one column per school
main = Phenotypes(y, hcat(cohort_dummies, pcs); absorb=Zs)

Zsc, _ = group_incidence(tuple.(school, cohort))    # one column per school cohort
control = Phenotypes(y, pcs; absorb=Zsc)            # cohort is part of the absorbed design

Zc, _ = group_incidence(cohort)
crossed = Phenotypes(y, pcs; absorb=hcat(Zs, Zc))   # several factors side by side
```

`W` is any `n x k` matrix, usually sparse; what its columns mean is up to the caller,
and the model, blocks and solver are used as before. The REML score, the
average-information matrix, the variance components, and `beta` with its covariance for
the columns of `X` are those of the model with the design `[X W]`: the tests compare
them with explicit dummy columns.

Rules:

- **Only the column space of `W` matters.** Dependent columns, which crossed factors
  always have, are handled; `result.n_absorbed` is the rank. A column that the others
  reproduce to within 1e-9 of its norm counts as dependent; near-dependence short of
  that is refused (centre a continuous column with a large level).
- **`X` must have full column rank *given* `W`.** `X` holds the covariates whose
  coefficients are wanted. A column of `X` in the column space of `W` is an error, not
  something that is dropped silently.
- **Leave the constant out of `X` when a grouping factor is absorbed.** The constant is
  then in the column space of `W`. The default `X` is the constant unless the absorbed
  design contains it, and then it has no columns. The same holds for cohort dummies
  when school cohorts are absorbed; and when schools are absorbed, one cohort must be
  the reference (the dummies sum to a constant).
- **`beta` then has no intercept.** An overall level is one of the absorbed
  coefficients, and those are not estimated. A design that does not contain the
  constant (dummies with a reference level left out, say) leaves it to `X`, as without
  `absorb`.

**The statistical price in the social model.** A peer group's social effects are almost
constant within the group (exactly so but for each member's own effect). Fixed effects
for the peer groups themselves, or for cells that contain a single peer group, therefore
leave little to separate direct from social effects:

- With one peer group per absorbed cell and `:sum` weights, or `:mean` weights and one
  common group size, the direct, social and covariance terms are exactly aliased, and
  the fit stops because the information matrix is singular.
- With `:mean` weights and unequal group sizes such a fit can converge, but it is
  identified by group-size variation alone and its standard errors are very large.
- The information about the social variance and covariance comes from peer groups
  within absorbed cells, not from the number of observations: cells with a single peer
  group contribute nothing to the separation.
- A random effect whose levels are nested in the absorbed design (a school effect with
  schools absorbed) has no information left.

Compare the standard errors with and without the absorbed design before interpreting a
fit. Absorbing schools does not remove class-level environment.

**How it works.** With $M = I - W(W^\top W)^{-}W^\top$, built once per `Phenotypes` and
independent of the variance parameters, every CG solve runs in the complement of the
column space of `W` and returns $P_W b$ instead of $V^{-1}b$, where
$P_W = V^{-1} - V^{-1}W(W^\top V^{-1}W)^{-}W^\top V^{-1}$. The REML projection of
`[X W]` is then $P = P_W - P_W X (X^\top P_W X)^{-1} X^\top P_W$, and the rest of an
evaluation is unchanged. A CG iteration costs the covariance product and two
applications of `M`, and the number of solves per evaluation does not depend on `k`.
When every row of `W` has at most one nonzero (the dummy columns of one factor,
including an interaction such as school x cohort), `M` is one pass over the observations
per right-hand side; otherwise it uses a sparse Cholesky factor of `W'W`.

## Genomic kernels: streamed or dense

Both kernels give the same estimates. Choose by cost:

| | `GenomicKernel(W, genotyped, n)` | `DenseGenomicKernel(grm; level_ids)` |
|---|---|---|
| Data | packed genotypes, streamed in every product | a precomputed relationship matrix (a `GRM`) |
| Cost of one product | `2 x genotyped x markers` operations per right-hand side | `genotyped²` operations per right-hand side |
| Memory | the packed genotypes | `genotyped² x 8` bytes (half with Float32 storage) |
| Use when | the default | markers greatly outnumber genotyped individuals and the matrix fits in memory |

For example, 60,000 genotyped individuals with 1,000,000 SNPs need 28.8 GB dense
(14.4 GB in Float32) for about 30 times fewer operations per product. With few markers
the streamed kernel wins: in the trio benchmark under
[Performance](#measurements) (39,983 genotyped, 5,000 SNPs) dense was 4.33 times slower.

Float32 storage only rounds the stored matrix entries (about 6e-8 relative). Products
are still computed in Float64, converting panels of columns on the fly, so the CG
tolerance still applies. Independent fits may share one packed kernel; each fit owns its
multiplication scratch.

### The GRM is data: build once, reuse across analyses

Building a GRM is data preparation, separate from fitting. A fit with a dense kernel
never reads SNPs; it takes a `GRM` (matrix, ordered IDs and provenance) like any other
input.

```julia
# Once, on CPU, as its own job (see scripts/build_grm.jl):
grm = build_grm(open_genotypes(prefix); ids=fam_ids(prefix), eltype=Float32,
                memory_bytes=128 * 1024^3, metadata=Dict("marker_set" => "QC-v1"))
save_grm("cohort.jld2", grm)

# In every analysis, no SNPs required:
grm = load_grm("cohort.jld2")
K = DenseGenomicKernel(grm; level_ids=model_ids)
# K = cuda_kernel(K)  # optional, with CUDA loaded
```

From the shell, `scripts/build_grm.jl` does the first step for PLINK files:

```sh
julia --startup-file=no --threads=16 --project=. scripts/build_grm.jl /path/to/prefix cohort.jld2
```

What to know about a `GRM`:

- **Scale.** The builder computes `W W' / m`, **not** kinship `W W' / (2m)`. Use
  `GRM(G; ids)` to wrap an external symmetric Float32/64 matrix on the same scale.
- **Inputs.** `build_grm` accepts `open_genotypes(prefix)`, a packed `SnpArray`, or an
  already standardized Float64 matrix. `fam_ids(prefix)` gives the FAM IIDs in genotype
  row order.
- **IDs.** String IDs are matched exactly, integers by decimal spelling. Use unique
  composite IDs if family IDs are needed to distinguish individuals.
- **Levels.** `model_ids` are the kernel levels (incidence columns), not necessarily
  phenotype rows. Every GRM ID must occur once among them; extra levels have identity
  covariance.
- **Fewer individuals.** `subset_grm(grm, ids)` copies their rows and columns into a
  new, smaller GRM. A product costs the square of the GRM's size, so subset first.
- **Read-only.** The matrix is shared, not copied: treat it and its IDs as read-only.
- **Provenance.** Changing SNP selection, scaling or the reference allele frequencies
  changes the GRM even with identical people; record the input version in `metadata`.
  Store the GRM separately from the small fitted results.

Memory and threads of the builder:

- For `g` genotyped and panel width `b`, budget `8*g*g + 8*g*b` bytes, plus `4*g*g` if
  converting to Float32. At `g = 100_000`, Float64 accumulation alone needs **80 GB**
  (decimal), plus about **1.64 GB** for 2,048 markers; Float32 conversion adds
  **40 GB**.
- `block` limits the panel width. `memory_bytes` reduces it further, or fails if even
  one marker won't fit. This is not an out-of-core builder or a process memory limit:
  leave headroom for inputs, Julia, BLAS and I/O. If the matrix itself does not fit,
  use the streamed `GenomicKernel`.
- The builder unpacks one marker panel at a time on the Julia threads, then BLAS SYRK
  updates the upper triangle in Float64; a last threaded pass mirrors the triangle and
  converts to the storage type. SYRK is nearly all of the work, so the builder sets the
  BLAS thread count to `blas_threads` for the duration of the build and restores it
  afterwards. The default is the number of Julia threads, unless BLAS is already set
  higher, so start Julia with as many threads as the job has cores. Do not run other
  BLAS work in the same process during a build.
- `verbose=true` prints timestamped progress.

## Results and inference

After `fit!`, inspect `model.status`: `:converged`, or `:iteration_limit`, which is not
convergence. Either way the fit ends at the last point where the score and information
were evaluated, so everything it reports refers to that one point.

All the functions below take a fitted model or a `GREMLResult`.

```julia
result = snapshot(model)            # or load_results("social.jld2")
result                              # estimates, with standard errors if converged
near_boundary(result)               # blocks whose covariance is (nearly) singular
standard_errors(result)             # (; parameters, beta)
monte_carlo_errors(result)          # error left in the variance components by the probes
confint(result; level=0.95)         # Wald intervals: (; parameters, beta) of (lo, hi)
correlations(result)                # within-block correlations with delta-method SEs
Σ = Dict(effect_covariances(result))[[:direct, :social]]

# Any function of the parameters, with its standard error. The parameter order here is
# [σ2_direct, σ2_social, σ_direct_social, σ2_residual]. The gradient is taken by finite
# differences, or supply one.
delta_method(result, θ -> θ[3] / sqrt(θ[1] * θ[2]))     # == correlations(result)[1]
delta_method(result, θ -> θ[1] / (θ[1] + θ[4]))         # a variance proportion, with SE

C = parameter_covariance(result)    # the inverse information, for bespoke calculations
```

The fixed effects answer to the generic verbs of StatsAPI, as in GLM or MixedModels:

```julia
coef(model), vcov(model), stderror(model)   # fixed effects, (X'V⁻¹X)⁻¹, standard errors
nobs(model), dof_residual(model)
residuals(model), fitted(model)             # σ²_e P y and y - residuals; model only
```

`fit!`, `confint`, `loglikelihood`, `aic`, `bic` and the verbs above are the generic
functions of StatsAPI, so they do not clash with StatsBase, GLM or MixedModels loaded in
the same session.

**The saved fit.** `snapshot(model)` copies the statistical fit into a `GREMLResult`, on
either backend. It holds no outcomes, genotypes, relationship matrices or workspaces, so
a file is some tens of kilobytes and contains no individual-level data.
`save_results(result, filename)` and `load_results(filename)` round-trip it.

| Field | Content |
|---|---|
| `parameter_names`, `parameters` | variance components; `effect_covariances(result)` gives `Σ` per block |
| `score` | REML score at `parameters` |
| `information` | average-information matrix at `parameters` |
| `fixed_names`, `beta`, `beta_covariance` | fixed effects and `(X'V⁻¹X)⁻¹` |
| `status`, `n_obs`, `n_fixed` | outcome of the fit and its dimensions |
| `n_absorbed` | rank of an absorbed fixed-effect design (0 without one); residual degrees of freedom are `n_obs - n_fixed - n_absorbed` |
| `blocks` | effects, kernel and incidences of every block, as text |
| `solver`, `backend`, `metadata` | settings actually used (probes, seed, tolerances), `:cpu`/`:gpu`, your labels |
| `history` | parameters, score and criterion at every evaluation |
| `diagnostics` | per evaluation: seconds, fixed effects, CG work, step, capped parameters, halvings, next parameters, information matrix |
| `elapsed`, `cg_total` | total time and CG work |
| `loglikelihood` | the restricted log-likelihood, if `loglikelihood!(model)` was called before the snapshot (otherwise `nothing`) |
| `score_covariance` | Monte Carlo covariance of the score from the trace probes (zero with exact traces); `monte_carlo_errors` uses it |

The coefficients carry the `names` given to `Phenotypes`, unless
`snapshot(model; fixed_names=...)` relabels them; `metadata=Dict("trait" => "height")`
adds your own labels. Files written by earlier versions still load. They lack what was
added later: the Monte Carlo covariance of the score (before version 6), the
log-likelihood (before 5), the absorbed design (before 4) and the fixed-effect
covariance (before 3).

### How many probes?

By default the fit estimates `tr(P dV_j)` from `nprobes=64` random probes, fixed by
`seed`. `monte_carlo_errors` is the standard error this leaves in each variance
component: how far the estimate would move with another `seed`. It is separate from
`standard_errors`, which describe the sampling of the data and do not include it.

The display reports it relative to the standard errors:

```text
  Monte Carlo error from 64 trace probes: at most 0.11 standard errors (monte_carlo_errors)
```

- A small fraction means the probes are enough, and fewer would do.
- A large fraction calls for more probes.
- The error falls with the square root of the number of probes. In the fit shown (4,000
  observations, 12,000 markers), 16 probes gave 0.22 standard errors in less than half
  the time.

It costs nothing extra: it comes from the spread of `z'P dV_j z` over the probes of the
fit, carried to the estimates through the inverse information (`C S C`, with `S` the
covariance of the score). In a check over 40 seeds with 12 probes, the predicted errors
were within 30% of the observed spread of the estimates. With very few probes the
prediction is itself uncertain.

### What the inference supports

- **Converged interior estimates only.** The inverse information is the usual
  large-sample covariance at a converged interior estimate. `parameter_covariance` and
  `standard_errors` refuse a fit that did not converge, and the display shows no
  standard errors for it.
- **Not the boundary.** On the boundary (a variance near zero, a correlation of ±1) a
  fit still ends as `:converged`, but the inverse information does not describe the
  uncertainty there. `near_boundary` lists such blocks and the display marks them
  `ON THE BOUNDARY`. The score of a boundary estimate is not zero.
- **Tests of a zero variance.** A null hypothesis that puts a variance at zero (no
  social effects, say) is itself on the boundary: estimate / standard error is then not
  standard normal, even for an interior estimate.
- **Monte Carlo error is separate.** With stochastic traces, `score` is the score the
  fit solved, computed with its own probes. It is near zero at convergence whatever the
  Monte Carlo error, which the information matrix and the standard errors do not
  include either.
- **Fixed effects.** `beta_covariance` treats the variance components as known.
- **No likelihood by default.** A fit computes no likelihood value. Compute it on
  request to compare models: see below.

### Random effects, marker effects and prediction

`ranef(model)` returns the BLUPs of every effect as a NamedTuple (`.direct`, `.social`,
`.group`, `.residual`), for any blocks. It needs no extra CG solves: it reuses `P y`
from the last evaluation. The predictions need the data, so they are not stored in a
saved result.

`marker_effects(model)` backsolves the per-SNP effects of every genomic-kernel effect:
the ridge-regression (RR-BLUP) equivalent of the genetic values `ranef` returns,
`â_r = (1/m) W' t_r`, again without CG solves. `genomic_values(effects, W_new)` then
predicts individuals from their standardized genotypes.

```julia
me = marker_effects(social)          # NamedTuple: .direct, .social, one effect per marker
genomic_values(me.direct, W_new)     # predict new individuals; W_new uses the SAME markers
                                     # and standardization (training allele means and scales)
```

- `W â_r` reproduces `ranef`'s genetic values on the genotyped individuals.
- The effects are on the standardized-genotype scale; divide by a marker's standard
  deviation for a per-allele effect.
- These are shrunken BLUP effects, not association (GWAS) effects.

A streamed `GenomicKernel` carries its genotypes, so `marker_effects(model)` suffices. A
`DenseGenomicKernel` fit no longer has the markers: pass the ones its GRM was built
from, in the GRM's row order. They are checked against the GRM (`W W'/m ≈ G`), which
rejects a wrong marker set, standardization, normalization or row order:

```julia
me = marker_effects(dense_model, W)  # verify=false skips the check
```

### Model comparison: log-likelihood, AIC and BIC

The restricted log-likelihood is **never computed unless you ask for it**. AI-REML works
from the score and the average information, so a fit does not need it; it is for
comparing models only. `loglikelihood!(model)` computes it at the estimates of a
converged fit and stores it in the model. Everything else only reads the stored value,
and is an error without one. A new `fit!` discards it.

```julia
fit!(direct, solver); fit!(social, solver)
loglikelihood!(direct)             # compute and store: (; value, se, ...)
loglikelihood!(social)             # same probes by default (those of the solver)

loglikelihood(social)              # the stored value; never computes
aic(social), bic(social)           # -2 logL + 2q, -2 logL + q log(n - p); lower is better
likelihood_ratio(social, direct)   # (; statistic = 2 ΔlogL, se, paired)
snapshot(social)                   # the result keeps the stored log-likelihood
```

$$
-2\log L = \log\det V + \log\det(X^\top V^{-1}X) + y^\top P y + (n-p)\log 2\pi
$$

Here `q` counts the covariance parameters and `n - p` are the residual degrees of
freedom (fixed effects, estimated or absorbed, are not counted).

What a comparison needs:

- **The same outcomes, fixed effects and absorbed design.** REML likelihoods of models
  with different fixed effects are not comparable. The variance blocks may differ.
- **The same probes** (`seed` and `nprobes`) for both models. Each value has a Monte
  Carlo standard error `se`, which can be large relative to a likelihood-ratio
  statistic: about 4 for each log-likelihood in the example below. With the same probes
  most of that error is shared and cancels in the difference: `likelihood_ratio` then
  compares probe by probe and reports the error of the difference itself. Over four
  seeds the statistic `2 ΔlogL` of the example ranged from 6.1 to 7.9 with shared
  probes; with different seeds for the two models it would carry the full error of
  both.
- **A statistic that is large relative to its `se`.** If it is not, use more probes.
  The same applies to a difference in AIC or BIC.
- **Nested models, and care at the boundary.** `likelihood_ratio` gives a statistic,
  not a p-value. A reduced model that puts a variance at zero is on the boundary, where
  the statistic is not chi-squared with the usual degrees of freedom (for one variance,
  a 50:50 mixture of 0 and chi-squared(1)).

`trace=:exact` has no Monte Carlo error and is for small validation problems. With an
absorbed design the likelihood is that of the full design `[X W]`, up to a constant that
depends only on the absorbed design, so comparisons between models with the same
`Phenotypes` are unaffected.

**Cost.** `y'Py` and `X'V⁻¹X` are left by the fit, so the cost is `log det V`. It is
estimated by stochastic Lanczos quadrature: `tr log V` is the mean of `z' log(V) z` over
the probes, each from its own Lanczos recursion, and all probes share one covariance
product per step. There are no CG solves. For 8,000 observations (6,000 genotyped, 4,000
markers, 64 probes, four threads) it took 20 Lanczos steps: 2.4 s for the direct model
and 5.9 s for the social model, against 7.0 and 9.9 s for one REML evaluation of each.
The tests compare the value with a dense reference, with and without an absorbed design.

### Restarting a fit

Results are reports of completed runs, including iteration-limit exits, not crash
checkpoints. To restart:

1. Reconstruct the **same model** (inputs, scaling and block definitions).
2. Check `parameter_names(model) == result.parameter_names`.
3. Call `fit!(model, solver; start=result.parameters)`. In the same session, use
   `start=:current`.

After an iteration limit, `start=last(result.diagnostics).next_parameters` continues
from the last update without repeating the last evaluation. Keep the same probe count
and seed for a comparable stochastic fit. Each call to `fit!` starts a new history, so
take a `snapshot` first if you need the earlier one.

## The solver

`fit!(model, AIREMLSolver(; options...))` runs average-information REML.

| Option | Default | Meaning |
|---|---|---|
| `trace` | `:stochastic` | `:stochastic` uses random probes; `:exact` is for small validation problems only |
| `nprobes` | `64` | number of trace probes: see [How many probes?](#how-many-probes) |
| `seed` | `123` | fixes the probes for the whole fit |
| `maxiter` | `100` | AI iterations before the fit stops as `:iteration_limit` |
| `tol` | `1e-4` | convergence tolerance on the relative change of the parameters |
| `step`, `adaptive_step` | `1.0`, `true` | starting step length in (0, 1], and whether it adapts |
| `cg_reltol` | `1e-6` | true relative residual every CG solve must reach |
| `cg_maxiter` | `2000` | CG iterations per solve |
| `cg_warm_start` | `false` | start each CG solve from the previous solution (one more large matrix) |
| `verbose` | `false` | timestamped progress |

`fit!` also takes `start` (`:initial`, `:current` or a parameter vector),
`on_iteration`, `on_solve` and `io` for the verbose output.

**The update.** Each `Σ_b` is parameterized by its log-Cholesky factor
(`Σ_b = L_b L_b'`, `log L_rr` on the diagonal), so every update is positive definite and
boundary optima (a correlation of ±1, a variance tending to 0) are reached with
`:converged` status. Each iteration targets `θ + α AI⁻¹ score` in the natural
parameters. A positive-definite target is taken exactly, with each `log L_rr` change
capped so a variance changes by at most a factor of 5 per iteration. A target beyond the
boundary is replaced by the nearest feasible point in the AI metric. The step length `α`
adapts as in PeerIGE.jl: it starts at `step`, grows by 1.5 (up to 1) when the AI step in
standard errors falls by at least 10%, and halves when it rises by more than 10%.

**Convergence.** The fit converges when every proposed change in the natural parameters
is below `tol` relative to `|σ_rr|` for variances and `sqrt(σ_rr σ_ss)` for covariances.
A fit never stops while a variance is still held back by its cap.

**A variance at zero.** A variance tending to 0 is not followed all the way, since each
iteration brings it only a factor of 5 closer. Once it is below `min(tol, 1e-4)` times
the largest variance and its score is still negative, it has settled at zero and is left
out of the criterion, with the covariances of its effect. The fit then ends as soon as
the other parameters have converged, with that variance small but not exactly zero, and
`near_boundary` reports it. Boundary fits that took 17 to 28 iterations take 7.

**CG tolerance.** Relative to `1e-9`, the default `cg_reltol=1e-6` left the estimates
and standard errors unchanged to six digits for 30% fewer CG iterations. Tighten it when
comparing fits beyond that precision.

**When a fit fails.** The fit stops with an error if a CG solve fails its true-residual
check, if a CG search direction shows that `V` is not positive definite (e.g. an
imported relationship matrix that is not positive semidefinite), or if the information
matrix is singular (a variance component the data carry no information about). The model
then has `status === :failed` and keeps its previous estimates.

**Starting values** must give positive-semidefinite block covariances. Singular ones (a
boundary estimate reused with `start=:current`) are moved just inside.

**When a fit hits the iteration limit.** The estimates of the last evaluation are
available but the fit has not converged. Inspect `model.history` (parameters, score and
criterion) before deciding whether more iterations are warranted, then restart as
described under [Restarting a fit](#restarting-a-fit).

**Progress output.** With `verbose=true`, `fit!` prints timestamped, flushed lines (to
`stdout`, or the `io` keyword), so a cluster log shows what a long run is doing:

- the settings, and a description of every block (kernel, levels, genotyped, markers,
  incidence sizes and nonzeros), with threads;
- for every CG batch (`X, y and k probes`, then `AI columns`): its start, progress every
  100 CG iterations or 10 seconds (columns still running, largest recursive residual),
  and its outcome (range of CG iterations, largest true residual, time);
- after every AI iteration: time, total time, CG work, peak memory, a table of
  estimates, scores and next changes, correlations, the convergence criterion, and any
  capped, halved or settled steps;
- a final summary, or `FAILED` with the error.

## Performance

### Threads

Start Julia with `--threads=N` and, **before fitting on the CPU, call**

```julia
using LinearAlgebra
BLAS.set_num_threads(Threads.nthreads())
```

The two kinds of threads do different work, one after the other:

- **BLAS threads** run the products of a `DenseGenomicKernel` (each is one BLAS matrix
  product; with one BLAS thread the whole dense fit runs on about one core) and the wide
  batches of a packed `GenomicKernel`.
- **Julia threads** run the packed products of narrow batches, the CG updates of the
  right-hand sides, sparse and group exposure products, and the Float32 conversion of a
  dense kernel.

A packed kernel only switches to BLAS when BLAS has at least as many threads as Julia;
otherwise it keeps the packed product on the Julia threads. A dense kernel has no such
fallback: its products use only the BLAS threads. An environment that exports
`OPENBLAS_NUM_THREADS=1` (common on clusters) needs the call above;
`scripts/social_fit.jl` makes it. `fit!` with `verbose=true` prints both thread counts
and a `NOTE` when BLAS has fewer threads than Julia. With `cuda_kernel` the kernel
products run on the device and the BLAS setting does not matter.

For example, a 10,000 x 10,000 dense product of 65 columns took 0.59 s with one BLAS
thread and 0.31 s with four (laptop, Core Ultra 7 155H).

### GPU

With `using CUDA`, `cuda_kernel(K)` returns a kernel whose products run on the GPU (the
`PeerGREMLCUDAExt` extension). For a `DenseGenomicKernel` the matrix lives on the GPU
and each batch is one cuBLAS product. For a `GenomicKernel` the packed genotypes live on
the GPU and batches loop over columns (the SnpArrays GPU product takes vectors). PCG,
traces and incidences stay on the CPU, on the Julia threads. Results are saved as on the
CPU, with `backend === :gpu`. The `gpu/` directory holds a Julia environment with
CUDA.jl.

### How a fit spends its time

Each AI iteration is one REML evaluation, and nearly all of its time is CG solves of
`V x = b`. An evaluation runs two **batches** of solves:

1. `y`, all trace probes and the columns of `X`;
2. the AI columns `dV_j P y`, one per parameter except the last.

In each CG iteration a batch shares one covariance product, i.e. one pass over the
genotypes for all its columns, while every column keeps its own CG recursion and
true-residual check and leaves the batch once converged. Results and CG iteration counts
equal those of separate solves. For one block, each product `V x`, each trace term and
each AI derivative makes one batched kernel product: `Z_s' x` of all its effects are
placed side by side and multiplied by `K` together. The social model thus passes the
genotypes once per `V x`, with twice the columns.

Two choices follow from the fact that a narrow batch still makes a full pass over the
genotypes (a batch of one column costs about a tenth of one of 65 columns):

- **The columns of `X` ride in the first batch.** As a batch of its own the `X` solve
  took 17% of a fit with an intercept only.
- **The last AI column (the residual variance) is not solved.** `V = Σ_j θ_j dV_j` and
  `P V P = P` give `Σ_j θ_j P dV_j P y = P y`, so it follows from the other columns and
  `P y`. A direct model then solves one AI column instead of two, which saved 8% of an
  evaluation at 20,000 observations and markers.

So the cost of a fit is roughly (AI iterations) x (CG iterations per solve) x (cost of
one covariance product of `1 + nprobes + p` columns). To make a fit cheaper: use fewer
probes if the Monte Carlo error allows, keep BLAS threaded, and choose the kernel that
suits the ratio of markers to genotyped individuals.

### Memory

The large scratch is a number of `n x (1 + nprobes + p)` matrices, with `p` the columns
of `X`: about 208 MB each for n = 400,000 with 64 probes. There are

- two for `[y probes X]` and their projections (three with CG warm starts, which keep
  the solutions),
- three for CG (residuals, directions, products), and
- `k + 1` per variance block with `k` effects.

The social model has eight (1.7 GB), or nine with warm starts. Kernel scratch (genotyped
individuals by columns) comes in addition, and the genotypes or the GRM usually dominate.

### Packed products and BLAS panels

A packed `GenomicKernel` has two ways to multiply, and picks one by batch width:

- **Packed**: the SnpArrays products straight from the packed genotypes, on the Julia
  threads. Cost grows in proportion to the number of right-hand sides.
- **BLAS panels**: unpack 256 standardized markers `B` at a time (on the Julia threads)
  and accumulate `B * (B' * X)` with BLAS, in Float64. Unpacking is paid once for all
  columns, so this wins for wide batches. Neither builds a relationship matrix.

Batches of at least `panel_columns` right-hand sides (default 16) use BLAS panels,
provided BLAS has at least as many threads as Julia. Because a variance block multiplies
all its effects in one batch, the social model reaches 16 columns with 8 right-hand
sides, and its first batch is always wide. `GenomicKernel(W, genotyped, n;
panel_columns=typemax(Int))` always uses the packed product and `panel_columns=1` always
BLAS; the two agree to rounding. The crossover depends on hardware: measure it with

```sh
julia --startup-file=no --threads=4 --project=. scripts/bench_genomic_product.jl 10000 20003 5 both
```

### Measurements

All on a laptop (Core Ultra 7 155H, Julia 1.12.5, four Julia and four OpenBLAS threads).
These are warmed CPU measurements on synthetic in-memory genotypes, not GPU
measurements, cold reads of a memory-mapped PLINK file, or large-scale results.

**One kernel product, packed against BLAS panels.** Median seconds per complete product
(gather, multiplication, scaling and scatter; five repetitions), genotypes with missing
calls, twice as many levels as genotyped individuals:

| Genotyped x markers | Right-hand sides | Packed | BLAS panels |
|---|---:|---:|---:|
| 4,000 x 8,003 | 1 | 0.026 | 0.050 |
| | 9 | 0.117 | 0.116 |
| | 17 | 0.159 | 0.108 |
| | 33 | 0.311 | 0.165 |
| | 65 | 0.526 | 0.190 |
| | 130 | 1.051 | 0.406 |
| 10,000 x 20,003 | 1 | 0.107 | 0.298 |
| | 9 | 0.451 | 0.594 |
| | 17 | 0.892 | 0.840 |
| | 33 | 1.623 | 0.970 |
| | 65 | 3.108 | 1.648 |
| | 130 | 6.369 | 2.407 |

Relative output differences were below `1.4e-15`.

**One social-model evaluation, by product setting.** `scripts/bench_social_panels.jl`
runs one complete score/AI evaluation (fixed parameters, 16 or 64 fixed probes, cold CG
starts, tolerance `1e-9`) with each setting in its own process:

```sh
julia --startup-file=no --threads=4 --project=. scripts/bench_social_panels.jl 3200 6401 3
```

Medians in seconds for three repetitions, with twice as many observations as genotyped
individuals and groups of five:

| Genotyped x markers | Probes | Packed only | BLAS panels only | By batch width (default) |
|---|---:|---:|---:|---:|
| 1,200 x 2,401 | 16 | 1.23 | 0.78 | 0.75 |
| | 64 | 3.66 | 1.13 | 1.15 |
| 3,200 x 6,401 | 16 | 5.06 | 5.08 | 3.94 |
| | 64 | 14.98 | 7.53 | 6.74 |

All settings took the same total CG iterations; true relative residuals were below
`8.5e-10`, and score and AI differed from packed by less than `3e-15`. Process peaks on
the larger case were 903, 841 and 914 MiB (including Julia, compilation and setup).

**Batched against separate solves.** One score/AI evaluation (20,000 observations, 8,000
genotyped, 5,000 markers, 16 probes) took 34.5 s with separate solves and 20.1 s
batched. On the same problem the dense kernel took 13.8 s (build 7.5 s).

**Group exposure through group totals.** For 200,000 observations and 65 right-hand
sides, the two exposure products of one covariance product (`S'X` and `S U`) took 0.03 s
through group totals against 0.08 s with the sparse matrix for groups of 5, and 0.04 s
against 0.33 s for groups of 25 (0.08 against 0.10 s, and 0.07 against 0.73 s, with the
observations in random rather than group order).

**Streamed against dense with few markers.** On the 10,000-family trio simulation
(19,983 child outcomes, 39,983 genotyped people, 5,000 SNPs, 64 probes), one score/AI
evaluation took 219 s streamed against 948 s dense Float32: dense was 4.33 times slower.
Both took 2,680 total CG iterations and passed the 1e-7 true-residual target. The
Float32 GRM build took 153 s and its storage was 6.39 GB (decimal). Covariance-product
and AI normalized differences were 1.31e-8 and 2.17e-9; the score difference, normalized
by `max(norm(score), 1)`, was 8.80e-5 near the converged point. These are
single-evaluation measurements, not full-refit timing or evidence of Float64 dense
performance. For this marker count, keep SNP streaming; benchmark again for
substantially larger SNP sets.

## What the classroom peer model estimates

The classroom model asks whether pupils differ in their genetically associated
contribution to classmates' achievement, without requiring the traits that mediate
that contribution to be specified or measured. For example, if a pupil's genetically
influenced ability to concentrate helps keep the classroom quiet, that quiet is part
of a classmate's learning environment. The source of variation is genetic in the
pupil who influences others; the route to the classmate is environmental.

The rationale parallels estimating SNP heritability before identifying individual
variants: we can ask how much variation the SNPs account for together without
knowing which ones contribute. Here the first question is how much pupils vary in
their net additive genetic contribution to classmates' achievement across all
mediating pathways represented by the model. Measuring a few traits, such as
motivation and disruptive behaviour, can test specific explanations, but we have
no reason to assume those traits exhaust the pathways. They are not prerequisites
for estimating the variance; they can help explain it afterwards. This aggregate
interpretation applies to both sum and mean peer weights: the weights change the
scale of exposure, not which mediating traits must be measured.

In the peer-effects literature, an *endogenous* effect is a response to peers'
outcomes, whereas a *contextual* (exogenous) effect is a response to peers'
predetermined characteristics. Genotypes are predetermined, but their association
with classmates' achievement can operate through either pathway. The model does
not separate them.

In the 2x2 genetic covariance matrix, `σ2_d` describes variation in pupils' direct
additive genetic contributions to their own achievement; `σ2_s` describes variation
in their social additive genetic contributions to classmates' achievement, on the
scale defined by the peer weights `S`. `σ_ds` is the covariance between those two
contributions **for the same pupil**. These are variance components, not the average
causal effect of gaining a particular classmate. They do not capture total peer
influence, and sorting across schools or classes can produce genetically patterned
associations even without peer influence.

## Trio and classroom peer simulation

`scripts/trio_peer_simulation.jl` simulates child outcomes from four correlated genetic
effects: the child's own genotype, its mother's and father's genotypes, and its
classmates' genotypes. It fits the corresponding four-effect block (ten genetic
parameters plus a residual variance) and prints the true and fitted parameters:

```powershell
julia --startup-file=no --threads=4 --project=. scripts\trio_peer_simulation.jl
```

**The design.** Each family has one, two or three children, sampled uniformly. Both
parents and all children are genotyped; only children have outcomes. Unrelated parents
have independent SNPs, and each child inherits one allele from each parent. Children are
randomly assigned to approximately equal-sized classes, regardless of family or age;
siblings can be classmates. Peers are the other children in the same class. The default
is sum-weighted exposure; a singleton has no peer exposure.

**What the truth means.** The four SNP effects are drawn jointly with a specified 4 x 4
covariance, and genotypes are standardized jointly over parents and children, matching
the fitted genomic kernel. The printed truth is the **effect covariance**, not
necessarily the variance of each contribution to the outcome. In particular, changing
the peer weighting changes the meaning of the peer-effect scale.

**Its limits.** This is a deliberately idealized baseline: it has independent markers,
random mating and independent residuals, but no shared family or classroom environmental
effects, population structure, genotype missingness or age-based class assignment. It is
not yet a realistic power or bias study.

**Settings.** Environment variables (defaults in parentheses): `GREML_FAMILIES` (300),
`GREML_MARKERS` (500), `GREML_CLASS_SIZE` (20), `GREML_SEED` (42), `GREML_PEER_WEIGHTS`
(`sum` or `mean`, default `sum`), `GREML_TRACE` (`stochastic` or `exact`, default
`stochastic`), `GREML_NPROBES` (32), `GREML_PROBE_SEED` (123), `GREML_MAXITER` (100),
`GREML_TOL` (1e-4), `GREML_CG_RELTOL` (1e-7) and `GREML_CG_MAXITER` (2000). Exact traces
are for small validation runs. Set `GREML_RESULT` to a new `.jld2` path to save the
fitted result and simulation settings, including the truth; the script refuses to
overwrite an existing file. For repeated simulations vary the data and probe seeds and
keep each result separately. Check convergence, boundary warnings and the Monte Carlo
error before interpreting recovery.

The simulator can also be called directly. The return value contains the family and
class assignments, SNPs, phenotype, kernel, incidences, generated components and truth:

```julia
include(joinpath("scripts", "trio_peer_simulation.jl"))
sim = simulate_trio_peer(families=300, markers=500, class_size=20, seed=42)
model = GREMLModel(sim.phenotypes,
    VarianceBlock(sim.kernel, sim.incidences...;
                  effects=(:offspring, :mother, :father, :peer)))
```

**Comparing kernels on a saved simulation.** To compare the SNP-streamed and dense
kernels on exactly the same saved simulation:

```powershell
julia --startup-file=no --threads=4 --project=. scripts\bench_trio_kernels.jl result.jld2
```

This regenerates the data from the saved settings, checks the streamed score against
the saved fit, and compares three 65-column covariance products and one cold score/AI
evaluation per kernel at identical parameters and trace probes. It reports build time,
evaluation time, CG diagnostics and numerical differences; it does not perform a full
dense refit. Evaluation timings include first-use compilation for each kernel. The
benchmark-only builder computes Float64 row tiles of the GRM and stores Float32,
avoiding a full Float64 accumulator. Its major-buffer limit is 10 GiB, not a total
process-memory limit; leave additional headroom for Julia and fitting scratch. This
builder is separate from the production `build_grm` path. Its results are under
[Measurements](#measurements).

## Extending

- **New kernel** (e.g. pedigree): subtype `Kernel` and implement `kernel_size`,
  `kernel_workspace`, `kernel_mul!(out, K, X, workspace)` for a matrix `X` whose columns
  are right-hand sides (batch as many columns as possible in one pass), and
  `kernel_diagonal`. A fit calls `kernel_mul!` in place (`out === X`) with the columns of
  all effects of a block side by side. Keep scratch in the workspace (see `Scratch` in
  `src/operators/scratch.jl`), sized to the widest batch; optionally add `describe(K)`
  for progress output and saved results.
- **New incidence**: pass any matrix (wrapped as `MatrixIncidence`) or subtype
  `Incidence`, as `GroupExposure` does.
- **New random effect**: add a `VarianceBlock`; score, AI, preconditioner and parameter
  names follow automatically. A block is a specification only: every model creates its
  own scratch for it, so one block can be used in several models.

## Layout and development

```text
src/PeerGREML.jl          module, exports
src/data/                 Phenotypes, absorbed fixed effects, PLINK loading, GRM (data, builder), group exposure/incidence
src/operators/            Scratch, Kernel, Incidence, VarianceBlock, CovarianceOperator
src/solve/                batched preconditioned CG, trace probes
src/fit/                  AIREMLSolver, GREMLModel, REML score/AI, AI-REML update and fit, progress
src/results.jl            GREMLResult: the statistical fit detached from the data, snapshot
src/inference.jl          standard errors, Monte Carlo errors, delta method, intervals, StatsAPI verbs
src/result_io.jl          saving and loading results, upgrades of earlier formats
src/loglikelihood.jl      restricted log-likelihood on request (Lanczos log-determinant), AIC, BIC
src/simulation.jl         simulate, save_simulation
ext/PeerGREMLCUDAExt.jl   hybrid GPU genotype products
scripts/                  simulate, fit_direct, build_grm, social_fit (cluster driver), benchmarks
gpu/                      Julia environment with CUDA.jl for GPU runs
test/                     tests; dense, GREMLModels.jl and spectral references; GPU checks
vendor/SnpArrays          patched SnpArrays 0.3.23 used by both CPU and GPU environments
```

```powershell
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=test -e "using Pkg; Pkg.instantiate()"   # needs ..\GREMLModels.jl
julia --project=test test/runtests.jl
julia --threads=4 --project=test test/runtests.jl
julia --project=. scripts/simulate.jl data
julia --project=. scripts/fit_direct.jl data
```

**What the tests cover.** They compare operators, preconditioners, scores and AI
matrices with dense references; the direct fit with GREMLModels.jl and a spectral
profile REML; the saved score, information matrix and fixed-effect covariance with dense
references; absorbed fixed effects with explicit dummy columns (one factor, crossed
factors, redundant columns); the Monte Carlo errors with the spread of the estimates
over seeds; and the estimates with stored regression values (within the convergence
tolerance). They also check boundary optima. Run them with one and with several Julia
threads: with one thread the covariance product must not allocate and wide packed
batches take the BLAS path; with several, the threaded column loops and the packed path
are exercised.

**Invariants.**

- `V`, `K` and the mixed-model equations are never formed.
- Every model owns the scratch of its blocks: no sharing between models, blocks or
  threads.
- In a threaded column loop each task writes only its own column, and BLAS is called
  only outside such loops.
- Stochastic probes are fixed per fit by `seed`.
