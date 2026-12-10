# Priority Ag–Sn–Se discovery experiments


## What it does

1. Downloads all Materials Project competing phases in the seven Ag–Sn–Se
   subsystems (three elements, three binaries, and the ternary).
2. Downloads structures from Ag–Sn–S, Cu–Sn–Se, and Ag–Ge–Se and applies
   S→Se, Cu→Ag, and Ge→Sn substitutions.
3. Relaxes the Ag–Sn–Se competing phases and substituted candidates with the
   same CHGNet 0.3.0 model.
4. Builds a CHGNet-only convex hull, ranks candidates by CHGNet energy above
   hull, checks the three known ternaries, and reports candidates within
   50 meV/atom.
5. Queries the proposal focus ternaries (Ag/Cu + Ge/Sn/Pb + Se/Te) and reports
   the number/fraction of MP entries marked theoretical among entries with
   MP energy above hull ≤ 1 meV/atom.

## Environment

Run in the conda environment where `mp-api`, `pymatgen`, `chgnet`, `ase`,
`numpy`, `pandas`, and `tqdm` are installed.

```bash
conda activate ag_sn_se
export MP_API_KEY="YOUR_MATERIALS_PROJECT_API_KEY"
python run_priority_materials_experiments.py
```

For a faster smoke test, use fewer relaxation steps:

```bash
python run_priority_materials_experiments.py --steps 30 --fmax 0.15
```

Do not use the smoke-test settings for final reported rankings. For the final
run, the defaults are 300 steps and fmax 0.05 eV/Å.

To run only the MP theoretical/stable survey:

```bash
python run_priority_materials_experiments.py --skip-relax
```

To skip the MP survey and run only the CHGNet substitution/hull experiment:

```bash
python run_priority_materials_experiments.py --skip-mp-survey
```

## Outputs

All results are written to `Ag_Sn_Se_Analysis/Discovery_Experiments/`:

- `substitution_source_manifest.csv`
- `substitution_candidate_manifest.csv`
- `chgnet_relaxed_competitors.csv`
- `chgnet_relaxed_candidates.csv`
- `chgnet_candidate_hull_ranking.csv`
- `known_ternary_chgnet_hull.csv`
- `known_ternary_rediscovery.csv`
- `chgnet_substitution_candidates_ranked.csv`
- `chgnet_candidates_within_50meV.csv`
- `mp_focus_ternaries_all.csv`
- `mp_focus_ternaries_stable.csv`
- `mp_synthesizability_summary.json`
- CIF files in `substitution_sources/`, `candidate_cifs/`, and `relaxed_cifs/`


