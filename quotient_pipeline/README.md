# Quotient-representation pipeline (stages 0.2 and 1–5)

All scripts live in one folder and import each other; run them from this folder.
`D=Ag_Sn_Se_Analysis/Discovery_Experiments` below is your existing results folder.

## Setup

```bash
pip install pymatgen mp-api scikit-learn pyxtal ase umap-learn chgnet mattersim
# PyTorch with CUDA for quotientnet / MatterSim / CHGNet (pip or conda, per your cluster)
export MP_API_KEY=...
```

| File | Role |
|---|---|
| `quotient_encoder.py` | Ag–Sn–Se reference encoder (manuscript results); now with the l = 3 pseudoscalar family |
| `qcore.py` | General-element invariant features, random/learned quotient nets, orbit graphs |
| `qtools.py` | Materials Project download (cached), MatterSim/CHGNet relaxation, hull utilities |
| `model_symmetry_tests.py` | Pretrained-model tests (already run) |

## 0.2 CHGNet readout check

```bash
python chgnet_readout_check.py --cif-dir $D/substitution_sources --only-mp --out chgnet_readout_check
```
Prints whether `crystal_fea` equals the sum or the mean of the atom features, the supercell
norm ratio (2 for a sum), the equivariance defect for raw, per-atom-normalized and
mean-pooled readouts, and the correlation of the recomputed embedding map with atoms per
cell (the first analysis found rho = -0.74). Plot: `maps_by_readout.png`.

## Stage 1: train (manuscript step i)

```bash
python stage1_train.py --out stage1 \
    --models pooled-ridge,pooled-mlp,quotientnet \
    --baselines composition,chgnet,mattersim --device cuda
# wider chemistry:   --elements Ag,Cu,Ge,Sn,Pb,S,Se,Te
# hold out systems:  --holdout-systems Ag-Se-Sn,Cu-Pb-Te
# asymmetric unit:   --asymmetric-unit
```
Outputs: `metrics.csv` (held-out compositions), `invariance_after_training.csv` (should be
float noise), `results.json` (incl. distance-vs-property Spearman), `embeddings.npz`,
`quotientnet.pt`, `*.joblib`. Stage 4 reads this folder.

## Stage 2: faithfulness (manuscript limitations)

```bash
python stage2_faithfulness.py --cif-dir $D/relaxed_cifs --out stage2
```
One row per configuration (views × pooling × cutoff × message-passing depth): invariance,
smallest distance between distinct crystals, Jacobian rank deficit at rattled structures
(0 = locally injective), separation of a homometric pair (identical pair distances), and
orbit agreement including the Sn clathrate.

## Stage 3: asymmetric unit (manuscript step iii)

```bash
python stage3_asymmetric_unit.py --cif-dir $D/relaxed_cifs --out stage3 --group SO3
```
Checks that orbit-based and full-cell embeddings agree, reports node reduction and
speedup, and checks equivariant vectors against each site's symmetry.

## Stage 4: inverse design (manuscript step iv)

```bash
python stage4_inverse_design.py directions --stage1 stage1 --model quotientnet
python stage4_inverse_design.py strata --cif-dir my_ternaries/ --property piezoelectric
python stage4_inverse_design.py generate --stage1 stage1 --model quotientnet \
    --composition Ag4Sn3Se8 --spacegroups 198,212,213,215,217 --n-per-group 40 --top 10 \
    --direction stage4/direction_quotientnet_formation_energy_per_atom.npz --steer-weight 0.05 \
    --relax mattersim
python stage4_inverse_design.py benchmark --stage1 stage1 --model quotientnet \
    --systems Ag-Sn-Se,Cu-Sn-Se,Ag-Ge-Se,Cu-Ge-Se,Ag-Sn-Te,Cu-Sn-Te \
    --methods substitution,wyckoff,guided --relaxer mattersim --out stage4_benchmark
# add CrystaLLM samples: --external-dir crystallm_cifs/  (files named <system>*.cif)
```
`benchmark` reports, per method, composition recall, structure recall and structures
recovered per 100 relaxations (`recall_summary.csv`). `--relaxer surrogate` gives a fast
dry run without relaxation (structure recall will be near zero because unrelaxed
substituted cells keep their parent lattice).

## Stage 5: ground truth

```bash
python stage5_ground_truth.py dft-prepare --structures cands/ known/ --chemsys Ag-Sn-Se \
    --functional pbe --out dft_pbe        # also --functional r2scan
python stage5_ground_truth.py dft-analyze --runs dft_pbe --compatibility --ml-csv ml_values.csv
python stage5_ground_truth.py disorder --rocksalt-cif $D/relaxed_cifs/MP_competitors_mp-aaaaadzp.cif \
    --ordered-cifs AgSnSe2_R-3m.cif AgSnSe2_P4mmm.cif --n-configs 40 --relaxer mattersim
python stage5_ground_truth.py xrd --cifs xrd_phases/ --measured sample.xy
```
`ml_values.csv`: columns `formula` plus any of `chgnet_vs_binaries_meV`,
`mattersim_vs_binaries_meV`, `mp_vs_binaries_meV` for the comparison table.

## What was tested before delivery

Run end to end on the 68 Ag–Sn–Se structures in a sandbox without PyTorch or MP access:
stage 1 (scikit-learn models, composition baseline, invariance and distance checks; offline
`--cif-dir` mode), stage 2 (all configurations), stage 3, stage 4 (`directions`, `strata`,
`generate` without relaxation, `benchmark` with a local cache and the surrogate), and stage
5 (`dft-prepare` without POTCARs, `disorder` without relaxation, `xrd` on a synthetic
two-phase pattern, recovered at 0.70/0.30).

Not run here: anything needing PyTorch, CHGNet, MatterSim or the MP API
(`quotientnet`, pretrained baselines, ML relaxation, live downloads), `chgnet_readout_check.py`,
and `dft-analyze` (needs finished VASP runs).
