# Theory-exact mode: results

**Every prediction of the note holds exactly in this mode, with each task head choosing its own
subgroup (no oracle).** The only remaining gap is sample size: below about 100 labels per task,
subgroup selection tends to over-quotient.

Code: `talq/theory/` (core, diagnostics, gradient selection), `experiments/theory_suite.py`,
`tests/test_theory.py`. Results: `results/theory_T*.json`; figures:
`results/figures/theory_*.png`. Everything runs on CPU in about 15 minutes.

## What changed from the first version, and why

The first version asked each head to discover a symmetry anywhere in so(d) on a trainable
latent space. That failed (see `RESULTS.md`). The note does not ask for that. In the note:

- the group G acts on the **inputs**, and the action is known;
- the quotient is an **orbit average** over that action, which defines a function on G/H whether
  or not a layer carries the action linearly; the induced action ρ_ℓ is only a diagnostic;
- the learned object is **which subgroup** each layer quotients, chosen by loss plus complexity.

The theory-exact mode implements exactly that.

1. **Inputs.** x = [Q·e(g) + noise; nuisance]. The default e(g) is the regular one-hot code, so
   averaging over any subgroup gives an injective feature on G/H (the hypothesis of Prop. 1).
   The note's D4 example uses e(g) = vec(g). Right translation T_h acts on x by a known matrix,
   so it applies to any observed input without knowing g.
2. **Representation as an orbit table.** Every sample is stored with its whole right orbit:
   Z_ℓ[n, g] = z_ℓ(T_g x_n). The quotient by H is the exact average
   φ_H(T_g x) = mean over h in H of Z_ℓ[n, g h].
3. **Each head selects its subgroup** from the full subgroup lattice: the largest H whose quotient
   still solves the task (within 0.02 of the best candidate). The head's "generator" is a
   generating set of that subgroup. A gradient version (`theory/softselect.py`) minimizes the
   exact expectation Σ π_H (loss_H − λ log|H|) and is checked to agree with it.
4. **Layers** are the note's hypothesis class: selected views, their pairwise tensor products
   (interactions), and optionally the residual and an elementwise activation of a random
   bias-free linear map.

## Results

| Test | Prediction | Result |
|---|---|---|
| T1 selection (S4) | each head selects its task's stabilizer | **144/144** (12 tasks × 3 seeds × n ∈ {500, 3000} × noise ∈ {0.3, 0.8}); gradient selection agrees 33/33 with weights fully concentrated |
| T2 overlap (S3) | principal angles {0, 60, 60}°, spectrum {2, 1.5, 1.5, 0.5, 0.5, 0} | **exact**; selected views have rank 3 = \|G/K\|, projector error 3e-16 |
| T2 overlap (D4) | permuting views: angles only 0/90° | **exact**: {0, 0, 90, 90}°, spectrum {2, 2, 1, 1, 1, 1, 0, 0} |
| T3 handedness (D4, x = vec g) | chance from the views and from odd activations; readable after an interaction or an even-degree activation | views 0.52, linear 0.52, tanh 0.49 (energy on G **0.00**); interaction 0.998, x² 0.998, ReLU 0.997, GELU 0.998 (energy **1.00**) |
| T4 composition (S4) | accuracy = \|H ∩ aKa⁻¹\|/\|H\| | 9 queries, bounds 0.17–1.0; accuracy within 0.016 of the bound in every case |
| T5 symmetry evolution (S4) | right translations acting linearly at depth ℓ = elements whose conjugation permutes the selected subgroups; left action preserved | measured = predicted at every depth: **24 → 2 → 24**; left-action defect below 1e-26 |
| T6 label efficiency (S4, noise 0.4) | quotient views need fewer labels | true quotient beats raw input at every n (e.g. S3 at 16 labels: 0.39 against 0.33); the **selected** quotient matches it from about 128 labels, but over-quotients below that (worse than raw at 16–32) |

### Details worth knowing

- **T1 coverage.** The 12 tasks span every kind of subgroup in S4: the trivial group; cyclic
  orders 2, 3 and 4; normal and non-normal V4; S3; D4; A4 (as a coset task and as the sign); a
  composition task, where the head correctly selects the conjugate aKa⁻¹; and the nuisance angle,
  where the head quotients all of S4.
- **T3 needed bias-free activations and no LayerNorm.** The parity argument requires an odd map of
  degree-1 view features. A bias term or a normalization adds even-degree terms, which is why the
  earlier learned-generator runs could not show the tanh result cleanly.
- **T5, refined prediction.** The first version of the prediction, the common normalizer
  ∩ N_G(H_i), is too strict. When two equally weighted views use conjugate subgroups, an element
  that swaps them also acts linearly. The exact statement is the stabilizer of the multiset
  {H_i} under conjugation. It is tested over random pairs of S4 subgroups in
  `tests/test_theory.py`. In T5:
  - depth 1 selects ⟨(01)⟩ and ⟨(012)⟩, leaving {e, (01)};
  - depth 2 selects A4 for the sign task, and A4 is normal, so all 24 come back.

  The readout space is all 24 dimensions of L²(S4) at depths 0 and 1, and the 2-dimensional
  trivial ⊕ sign at depth 2.
- **A numerical leak.** In the D4 representation cos(π/2) is stored as 6e-17. Quotienting by
  {±I} should then give exactly zero, but leaves a 1e-17 residue that depends on g, and
  standardization in the probe amplified it into a perfect classifier. The fix rounds
  representation matrices and drops columns that are constant to round-off. A similar
  amplification of tiny residues probably contributed to the leaks in the first version.

## What this settles, and what it doesn't

- **Settled:** with a known group action, the model's quotient views, their interactions and the
  layer construction behave exactly as the note says. That includes subgroup selection by task
  feedback and the layer-by-layer evolution of right-translation symmetry.
- **Not settled:**
  - Subgroup selection with few labels (T6). Possible fixes: share selection statistics across
    tasks, or use a calibrated complexity penalty instead of a fixed tolerance.
  - Continuous groups (Lie-algebra directions instead of subgroups).
  - Any case where the action on inputs is not known. Those are the next steps, in that order.
