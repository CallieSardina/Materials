# TALQ — Task-Adapted Lie Quotients

One learned generator per task head per layer. At every layer, each head reads only the
quotient of the layer's representation by the symmetry its generator spans, and each layer
superposes those quotient views, their pairwise interactions and a residual. This is the
hypothesis class of the *Deep Learning as Symmetry Evolution* note, built as a trainable model.
Counterfactual generators (the GLIDE-style companion in the design doc) are not included in
this version.

- Design doc: "TALQ: Task-Adapted Lie Quotients — Design" (Claude Docs)
- **Theory-exact mode** (known group action, learned subgroup selection; every prediction of the
  note holds): `THEORY_RESULTS.md`, `talq/theory/`, `experiments/theory_suite.py`
- First, free-generator version and why it fails: `RESULTS.md`, `results/*.json`, `results/figures/`
- Real-data runbook (GPU): section 4 below

## 1. Install

```bash
pip install -e .            # core: torch, numpy, scipy, scikit-learn, matplotlib
pip install -e ".[real]"    # + transformers, datasets, torchvision, torch_geometric (real-data extraction)
pytest -q                   # 41 tests, ~1 min on CPU
```

## 2. Layout

```
talq/
  groups/      finite.py (permutation groups, cosets, subgroups), catalog.py (Z_n, D_n, S_n, A_n, Q8, products),
               harmonic.py (quotient projectors, isotypic decomposition via class sums, accessibility degree),
               lie.py (so(d) utilities, commutators, closure residual)
  generators/  param.py     toral (u1 | torus), cyclic, involution, dense, finite-order generators
               quotient.py  exact polynomial invariants | Reynolds orbit average | canonicalizer
  layers/      whitening.py (running ZCA), qsl.py (View, ViewBank, Quotient Superposition Layer),
               heads.py (depth-gated heads)
  models/      trunk.py (stems, hard-sharing MLP baseline), talq.py (TALQNet end-to-end, TALQAdapter),
               posthoc.py (post-hoc invariance-generator discovery on a frozen model)
  losses.py    task losses/metrics, distributional terms (sliced Wasserstein | relative Chamfer | MMD),
               orbit fraction, model-invariance loss
  train.py     warm-up -> discovery (beta ramp) -> selection (view sparsity, depth-gate annealing)
  data/        finite_group.py (Tier 1), shapes2d.py and pointcloud.py (Tier 2), external.py (cached features)
  eval/        recovery, defect, spectral, accessibility, efficiency, bounds
experiments/   e1..e8 (CPU suite), real_adapter.py (GPU, any cached features), make_figures.py, run_all.sh
scripts/       extract_llm.py, extract_qm9.py, extract_celeba.py, pack_features.py, run_real_gpu.sh
tests/         analytic checks of the note's closed forms + generator/quotient/layer tests
```

### How the note maps to code

| Note | Code |
|---|---|
| quotient feature φ(gH) | `View`: generator → quotient map → projection (`layers/qsl.py`) |
| k_{l+1} = Σ w k^Q + Σ v k^Q k^Q + k^res | `QSL`: softplus view gates w, low-rank bilinear interactions v, gated residual |
| H_eff = ∩ H_i (Prop. 1) | `eval/recovery.recovered_stabilizer` on concatenated view codes |
| T = Σ w P_i, eq. (2), Lemma 2 | `groups/harmonic`, `eval/spectral` |
| Peter–Weyl types, accessibility degree (Prop. 3) | `harmonic.isotypic_decomposition`, `accessibility_degrees` |
| defect E_l(G), displacement, group-law residual | `eval/defect.equivariance_defect` |
| composition bound \|H_eff ∩ aKa⁻¹\|/\|H_eff\| | `eval/bounds` |

### Generator kinds

| `gen` | group quotiented | quotient | notes |
|---|---|---|---|
| `toral` (u1) | one phase shared by k planes | exact: fixed part + Hermitian Gram (complete for U(1)) | default for continuous nuisances |
| `torus` | independent phase per plane | exact: fixed part + per-plane radii | removes k phases |
| `cyclic` | Z_n on k planes (frequency 1) | Reynolds | low rank |
| `involution` | Z_2, R = I − 2WWᵀ | exact degree-2 invariants | reflections, sign flips |
| `finite` | Z_n, full-rank R = exp(A), order penalty | Reynolds | can express full-rank finite actions |
| `dense` | any one-parameter subgroup | Monte Carlo orbit average | small d only |
| `identity` | none | φ = z | the matched no-quotient baseline |

## 3a. Theory-exact mode (start here)

```bash
pytest -q tests/test_theory.py                 # exactness checks, ~1 min
python experiments/theory_suite.py             # T1–T6 acceptance tests, ~15 min on CPU
python experiments/make_figures.py             # results/figures/theory_*.png
```

```python
from talq.groups.catalog import get_group
from talq.theory.core import GroupInputs, LayerSpec, build_layer, select_subgroup
G = get_group("S4")
inp = GroupInputs(G, rep="regular", noise=0.3)              # known right action on inputs
(X, g, _), (Xv, gv, _) = inp.sample(3000, seed=0), inp.sample(1000, seed=1)
Z, Zv = inp.right_orbit(X), inp.right_orbit(Xv)             # Z[n, h] = T_h x_n
K = G.closure([G.index[(1, 2, 0, 3)]])                      # a task: which coset of <(012)> is g in?
y = G.right_coset_labels(K)
sel = select_subgroup(G, Z, y[g], Zv, y[gv], "class", G.all_subgroups())
assert sel.subgroup == K                                    # the head found its stabilizer
Z1, info = build_layer(G, Z, LayerSpec([sel.subgroup], interactions=False))   # next layer
```

## 3b. Free-generator experiment suite (first version)

```bash
cd experiments && ./run_all.sh          # ~2 h on 2 CPU cores; results/, results/figures/
```

| Script | Prediction tested |
|---|---|
| `e1_recovery.py` | P1: task quotients recover G/K_t; joint code recovers ∩K; do generators implement K? |
| `e2_overlap_spectrum.py` | P2: principal angles / spectrum of learned views vs. exact (S3 non-permuting, D4 permuting) |
| `e3_handedness.py` | P3: det(g) invisible to additive view readouts; exposed by interactions or even-degree activations |
| `e4_composition_bound.py` | P4: composition-query accuracy equals the identifiability bound |
| `e5_layerwise.py` | P6: defect, isotypic profile, accessibility and probes across depth (MLP vs TALQ) |
| `e6_continuous.py` | factor sensitivity and generator–factor alignment on Shapes2D and chiral point clouds |
| `e7_efficiency.py` | P5: label efficiency of quotient adapters on a frozen backbone |
| `e8_posthoc.py` | post-hoc invariance generators of a frozen hard-sharing network |

See `RESULTS.md` for what came out and what it means.

## 4. Real datasets on GPU

The real-data path has two steps, so the expensive backbone pass runs once:

1. **Extract** per-layer features of a frozen backbone into `features/<name>.npz` + `.json`
   (format in `talq/data/external.py`).
2. **Adapt**: `experiments/real_adapter.py` trains TALQ adapters and matched baselines on the
   cached features for several label budgets and seeds, and writes `results/real_<name>.json`.

All four extraction scripts accept `--smoke` (tiny random backbone, synthetic inputs). Run that first
on the GPU box to check the environment:

```bash
for s in llm qm9 celeba; do python scripts/extract_$s.py --smoke --out features/smoke_$s; done
python scripts/pack_features.py --smoke --out features/smoke_mat
python experiments/real_adapter.py --features features/smoke_llm --out smoke --ns 50 all --seeds 0 --steps 50
```

Then one domain at a time (`bash scripts/run_real_gpu.sh <domain>` runs these commands):

**Language — cyclic concepts in an LLM.** Templated sentences with day, month, place, date; tasks
include `day_angle` / `month_angle` (circular) alongside the class versions.
```bash
python scripts/extract_llm.py --model meta-llama/Llama-3.2-1B --n 20000 --pool mean --out features/llm_llama1b
python experiments/real_adapter.py --features features/llm_llama1b --out llm_llama1b \
    --ns 100 300 1000 3000 all --depth_proj 256 --view_dim 64 --steps 3000
```
Any HF causal LM works (`--model gpt2`, Pythia, Qwen…). `--layer_stride 2` halves storage for deep
models; `--depth_proj 256` learns a projection for wide hidden states before whitening.

**Molecules — QM9 on a chemical language model.**
```bash
python scripts/extract_qm9.py --model ibm/MoLFormer-XL-both-10pct --trust_remote_code --out features/qm9_molformer
python experiments/real_adapter.py --features features/qm9_molformer --out qm9_molformer \
    --ns 100 300 1000 3000 all --view_dim 64 --steps 3000
```
QM9 comes from PyTorch Geometric (`--root data/qm9`). `--csv file.csv --targets a,b` takes any SMILES
table instead; `--model seyonec/ChemBERTa-zinc-base-v1` swaps the backbone.

**Vision — CelebA attributes on CLIP.**
```bash
python scripts/extract_celeba.py --model openai/clip-vit-base-patch16 --source hf --max_train 40000 --out features/celeba_clip
python experiments/real_adapter.py --features features/celeba_clip --out celeba_clip --ns 100 300 1000 3000 all \
    --tasks Male Smiling Young Eyeglasses Wearing_Hat Blond_Hair Bald Heavy_Makeup Attractive Wavy_Hair \
    --layers 0 2 4 6 8 10 12 --view_dim 64 --steps 3000
```
`--source torchvision` uses the official download (Google Drive, often rate-limited). All 40 tasks ×
13 layers is 520 views; start with a subset as above.

**Materials — your own embeddings.** Pack any per-sample embeddings (e.g. structural, composition
and CHGNet vectors as three "layers") with a property CSV:
```bash
python scripts/pack_features.py --layers emb/structural.npy emb/composition.npy emb/chgnet.npy \
    --targets props.csv --tasks band_gap:regress formation_energy:regress is_metal:class:2 \
    --split_column split --out features/materials
python experiments/real_adapter.py --features features/materials --out materials --ns 100 300 1000 all --view_dim 32
```

### What `real_<name>.json` contains

- `scores[method][n][task]`: test metric per seed (accuracy for class tasks; R² for regression;
  R² on (cos, sin) for circular tasks).
- `auc[method]`: area under the mean-over-tasks learning curve on a log₂ label axis (P5).
- `diagnostics["talq_*@n"]`: the depth each head selected, the orbit fraction of every task
  generator at every depth (how much variance each task's quotient discards), and the normalized
  commutator ‖[A_s, A_t]‖ for every task pair at every depth (by Lemma 2, commuting task quotients
  mean H_s H_t is a subgroup).

Methods: `talq_u1`, `talq_torus`, `talq_involution` (quotient adapters); `probe` (the same adapter
with identity views: the only difference is the quotient); `mlp_probe` (identity views + MLP heads);
`linear_val` (ridge per layer, layer chosen on the validation split).

### Knobs that matter

| flag | default | effect |
|---|---|---|
| `--k` | 4 | planes per generator; u1 removes one phase regardless of k, torus removes k |
| `--beta` | 2.0 | orbit (compression) weight; larger = bigger quotients |
| `--lam_dist`, `--dist_kind` | 1.0, swd | distribution-preservation term: sliced Wasserstein, relative Chamfer, or MMD |
| `--steps`, `--lr` | 2000, 2e-3 | adapter optimisation |
| `--depth_proj` | 0 | learned projection before whitening, for wide layers |

## 5. Known limitations (see RESULTS.md for the evidence)

- **The model is right when the generators are right.** With each task's generator fixed to the
  true action (oracle control), the learned views reproduce the note's predictions exactly
  (E2, E3). With learned generators they do not: the views fit their tasks but are not quotients.
- **Gradient-trained adapters underfit.** On cached features every trained adapter, including the
  no-quotient probe, is well below closed-form ridge (E7). Compare against `linear_val` and raise
  `--steps` before reading label-efficiency results.

- **Symmetry discovery by gradient descent is not reliable yet.** On a planted circle the u1
  generator's alignment ranged from 0.10 to 0.97 across seeds and loss weights (chance 0.08). The orbit term, which rewards moving variance, appears to drive discovery more than the
  distribution term does.
- **The orbit term must be measured in the original metric.** After whitening every plane carries
  exactly 2k/d of the variance, so a whitened orbit fraction is constant and gives no signal. The
  code measures displacement through the inverse whitening map.
- **Finite symmetries of finite point clouds are not identifiable after whitening.** |G| clusters in
  d ≥ |G| − 1 dimensions form a near-regular simplex, so almost any label-preserving permutation
  is an isometry, and right multiplication by K cannot be singled out from the geometry.
- No counterfactual generators and no generator library in this version.
