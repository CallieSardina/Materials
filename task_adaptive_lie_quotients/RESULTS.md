# CPU results (Tiers 1–2)

All numbers come from `experiments/run_all.sh` plus the two oracle controls
(`e2_overlap_spectrum.py --oracle`, `e3_handedness.py --oracle`), run on 2 CPU cores.
Raw outputs are in `results/*.json`, figures in `results/figures/`. Most runs use 1–3 seeds and
600–1200 steps, so treat them as a first pass rather than final numbers.

## Bottom line

1. **The theory and the measurement code are right.** All closed-form claims of the note pass as
   unit tests. When each task's generator is fixed to the true right action of its stabilizer
   (the oracle control), the learned model reproduces the note's predictions exactly: quotient
   rank |G/K|, principal angles, the S3 spectrum, and handedness at chance from the views but
   perfectly readable after an interaction.
2. **Learning the generators does not yet work.** With learned generators the task views fit their
   tasks perfectly, but they are not quotients. Their readout spaces have full rank |G|, the
   generators implement neither K nor the nuisance rotation, and every prediction that relies on
   an exact quotient fails. On continuous data the quotient discards information the tasks need.
3. **The gap is symmetry discovery, not the architecture.** Section 3 below gives three concrete
   causes found along the way and what was changed in response.

## 1. Predictions

| | Prediction | Oracle generators | Learned generators |
|---|---|---|---|
| P1 | task quotient fibers = cosets G/K | (exact by construction) | fibers match (ARI 1.00), but the identity-view baseline matches too (within-coset variance 1.3% against 3–9% for TALQ) |
| P1 | generator implements right multiplication by K | — | no: every matched element is the identity, as for an untrained generator |
| P2 | S3 angles {0, 60, 60}°, spectrum {2, 1.5, 1.5, 0.5, 0.5, 0} | **exact** (projector distance 0.000) | no: readout rank 6 instead of 3, all eigenvalues 2 |
| P2 | D4 views permute: angles only 0/90° | **exact** | no: rank 7–8 instead of 4 |
| P3 | det(g) at chance from φ_u ⊕ φ_v, readable after interaction | **yes**: 0.50–0.52 from views (energy on G 0.00), 1.00 from interaction features | no: 0.96–0.97 from views alone |
| P3 | exposure needs an even-degree term (GELU yes, tanh no) | partial: random untrained next layer gives 0.59 linear / 0.74 tanh / 0.79 GELU; LayerNorm adds even terms, so tanh is not clean | — |
| P4 | composition queries capped at \|H ∩ aKa⁻¹\|/\|H\| | not run | no: 1.00 accuracy where the bound is 0.25 or 0.5, because the views leak |
| P5 | quotient adapters are more label-efficient | — | no (E7) |
| P6 | non-monotone defect across depth | — | uninformative at this width (64-d layers keep all of L²(S4) at every depth) |

## 2. Experiments

**E1 — recovery on S4** (four non-normal cyclic stabilizers, orders 2, 2, 3, 4; 2 seeds).
All TALQ variants and both baselines reach 100% accuracy.

| method | within-coset variance | stabilizer Jaccard | pairwise joint-stabilizer Jaccard | generator matches K |
|---|---|---|---|---|
| finite-order generators | 0.033 | 0.76 | 0.96 | no (identity only) |
| cyclic generators (k = 4 planes) | 0.078 | 0.40 | 0.92 | no |
| U(1) generators | 0.087 | 0.40 | 0.92 | alignment with θ circle 0.006 (chance 0.016) |
| identity views (no quotient) | **0.013** | **0.91** | **1.00** | — |
| hard-sharing MLP | 0.435 | 0.40 | 0.92 | — |

Without the θ nuisance (`e1_recovery_no_nuisance.json`) the picture is the same.

**E2/E3 — oracle against learned** (`results/figures/e2_overlap_spectrum.png`, `e3_handedness.png`).
The oracle runs use the linear embedding x = [vec ρ(g); nuisance], an identity stem and no
whitening, with each involution fixed to the −1 eigenspace of the true right action.

**E4 — composition bound.** With learned views every query is answered at 1.00 accuracy,
including queries whose bound is 0.25 or 0.5. That is the same leak as in E2/E3.

**E5 — layerwise.** Linear probes are at 1.00 for every task at every depth. The isotypic profile
is full (all of L²(S4)) at every depth, and the Procrustes defect of each K action is 0.13–0.41 of
the variance with no clear trend. Rerun with layer width below |G| to make this informative.

**E6 — continuous factors** (`e6_*_sensitivity.png`, 1 seed, 1200 steps). TALQ U(1) against
identity views:

| | TALQ u1 | identity views | MLP |
|---|---|---|---|
| Shapes2D shape acc / angle R² / scale R² / hue R² | 0.95 / −0.61 / 0.25 / 0.47 | 1.00 / 0.13 / 0.72 / 0.81 | 1.00 / 0.96 / 0.49 / 0.99 |
| Point clouds chirality acc / rg R² / axis R² | 0.97 / 0.82 / −0.45 | 1.00 / 0.83 / 0.63 | 1.00 / 0.32 / 0.28 |

Generator–factor tangent alignment is at chance (≈ 1/64) for every task and factor. Chirality is
not linearly readable in z₀ (0.51–0.64) and becomes readable at depth 1 for every model.

**E7 — label efficiency** (backbone pretrained on shape + angle; adapt to scale, x, y, hue; 3 seeds).

| method | AUC scale | AUC x | AUC y | R² at n = 4096 (scale / x / y) |
|---|---|---|---|---|
| talq_u1 | 0.27 | 0.30 | 0.33 | 0.52 / 0.50 / 0.55 |
| talq_torus | 0.08 | 0.27 | 0.46 | 0.35 / 0.47 / 0.64 |
| probe (identity views) | 0.05 | 0.65 | 0.58 | 0.16 / 0.69 / 0.63 |
| linear, best layer (closed-form ridge) | **0.77** | **0.95** | **0.95** | 0.82 / 0.96 / 0.96 |

Every gradient-trained adapter, including the no-quotient probe, is far below closed-form ridge,
so the adapter training recipe (400 steps, depth gating, LayerNorm on views) is the first
bottleneck here. Hue is poorly linear in this backbone for all methods.

**E8 — post-hoc discovery on a frozen MLP.** The discovered order-2 generators pick out exactly K
for both order-2 tasks at all three depths (Jaccard 1.0; the untrained control picks only the
identity, 0.5). The match is loose, though: residual 0.77–1.08 of the variance. For the order-3
and order-4 tasks, recovery is at control level except one depth (0.5 against 0.25).

## 3. Why discovery fails, and what changed during the run

1. **Whitened orbit fraction is constant.** After whitening every 2k-plane carries exactly 2k/d of
   the variance, so the compression term gave no gradient. Fixed: displacement is measured in the
   original metric (`losses.orbit_fraction(..., Winv)`).
2. **MMD and Chamfer are weak or degenerate.** MMD in 64-d barely moved the generators. Plain
   Chamfer made the identity optimal. Displacement-normalized Chamfer sat near 1 everywhere because
   nearest neighbours are sparse in 12+ dimensions. Sliced Wasserstein (now the default) found a
   planted circle only sometimes: across 3 seeds × 6 weight settings, alignment ranged from 0.10 to
   0.97 (chance 0.08), and a higher orbit weight helped more than the distribution term. So variance, not symmetry, is doing most
   of the work.
3. **Finite symmetries of a finite point set are not identifiable after whitening.** The K action
   on the latents is close to orthogonal (Procrustes defect 1–12% of the variance) but moves all of
   it, and after whitening the 24 group clusters form a near-regular simplex on which almost any
   label-preserving permutation is an isometry. The full-rank finite-order generator stays at the
   identity because the order penalty makes R = I an attractor and there is no gradient path to a
   discrete symmetry.
4. **With learned generators, invariance comes from the networks around them.** A Reynolds quotient
   with a nonlinear ψ, plus a trainable trunk, can make features nearly coset-constant without the
   generator implementing anything. Supervision then does the work the quotient was meant to do.

## 4. Suggested next steps

- Discovery objective: an adversarial distribution term (LieGAN-style discriminator), or local
  tangent-space consistency, in place of sample-based distances. Add multiple restarts selected by
  relative defect.
- Discrete symmetries: search over candidate group elements (e.g. ICP-style matching with
  Procrustes and random order-n starts) instead of SGD from the identity. Score candidates by
  defect / displacement and task invariance.
- Separate discovery from adaptation: discover generators on frozen features first (post-hoc mode,
  where E8 shows partial success), then freeze them and train quotient heads. E2/E3 show that
  correct generators give exactly the predicted behaviour.
- Fix the adapter recipe before reading P5: more steps, no depth gate (`fixed_depth`) for small n,
  and compare against `linear_val` at equal budgets.
- E5 needs layers narrower than |G|, or larger groups, before the isotypic profile can change with
  depth.
