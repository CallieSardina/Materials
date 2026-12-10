#!/usr/bin/env python3
"""
Priority Ag-Sn-Se materials-discovery experiments, using MatterSim.

Rewrite of run_priority_materials_experiments_fixed.py with CHGNet replaced by
MatterSim and the three scoring bugs from the first run fixed:

  * Every relaxed structure gets an energy above hull (the old version kept only
    the lowest-energy structure per composition and silently dropped the rest).
  * Known ternaries are identified by formula from the MP download, not by
    hard-coded legacy material IDs (MP now returns IDs in a different format).
  * Rediscovery is scored against a BLIND hull built without the known MP
    Ag-Sn-Se ternaries, so candidates are not judged against the answers.

Experiments:
  1. Element-substitution candidates from related systems
       Ag-Sn-S  : S  -> Se
       Cu-Sn-Se : Cu -> Ag
       Ag-Ge-Se : Ge -> Sn
  2. MatterSim relaxation of every MP Ag-Sn-Se phase and every candidate, and
     three hulls built only from MatterSim energies:
       full     : all MP phases + all candidates
       blind    : elements + binaries + candidates (known ternaries removed)
       binaries : elements + binaries only
  3. Rediscovery check: energy, rank and structure match of the best candidate
     at each known ternary composition, plus a selenium-sublattice match.
  4. Calibration: MatterSim vs MP DFT formation energies, energies above hull,
     and ternary stabilization relative to elements + binaries.
  5. Optional side-by-side comparison with an earlier CHGNet run.
  6. Materials Project survey of the 12 focus ternary systems, including how
     many experimentally known compositions sit above the DFT hull.

IMPORTANT
  - MatterSim energies are model estimates, not DFT energies.
  - No hull mixes MP DFT energies with MatterSim energies.
  - MP theoretical=True means MP holds no experimental record; it does not
    prove a compound has never been made.

Requirements: mattersim, ase, pymatgen, mp-api, pandas, numpy, tqdm (scipy optional).
Usage:
  export MP_API_KEY='YOUR_KEY'
  python run_priority_materials_experiments_mattersim.py \
      --model MatterSim-v1.0.0-5M.pth \
      --compare-chgnet Ag_Sn_Se_Analysis/Discovery_Experiments/reanalysis_all_entries.csv
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
TARGET_ELEMENTS = ("Ag", "Sn", "Se")
TARGET_SUBSYSTEMS = ["Ag", "Sn", "Se", "Ag-Sn", "Ag-Se", "Sn-Se", "Ag-Sn-Se"]

# (source chemical system, {old element: new element}, label).
# All swaps in a row are applied at once. Add rows to broaden the search.
SUBSTITUTIONS = [
    ("Ag-Sn-S", {"S": "Se"}, "S_to_Se"),
    ("Cu-Sn-Se", {"Cu": "Ag"}, "Cu_to_Ag"),
    ("Ag-Ge-Se", {"Ge": "Sn"}, "Ge_to_Sn"),
    # Two-element swaps are supported, for example:
    # ("Cu-Sn-S", {"Cu": "Ag", "S": "Se"}, "CuS_to_AgSe"),
    # ("Ag-Ge-S", {"Ge": "Sn", "S": "Se"}, "GeS_to_SnSe"),
]

FOCUS_TERNARY_SYSTEMS = [
    f"{a}-{b}-{c}"
    for a, b, c in itertools.product(("Ag", "Cu"), ("Ge", "Sn", "Pb"), ("Se", "Te"))
]

MP_FIELDS = [
    "material_id", "formula_pretty", "composition", "elements", "nelements",
    "energy_above_hull", "formation_energy_per_atom", "band_gap", "theoretical",
    "database_IDs", "structure", "symmetry", "volume", "density",
]

STANDARD_MATCHER = dict(ltol=0.2, stol=0.3, angle_tol=5,
                        primitive_cell=True, scale=True, attempt_supercell=True)
LOOSE_MATCHER = dict(ltol=0.3, stol=0.5, angle_tol=10,
                     primitive_cell=True, scale=True, attempt_supercell=True)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


def composition_key(comp: Composition) -> str:
    return comp.reduced_composition.alphabetical_formula.replace(" ", "")


def get_mp_key() -> str:
    key = os.environ.get("MP_API_KEY", "").strip()
    if not key:
        raise RuntimeError("MP_API_KEY is not set. Run: export MP_API_KEY='YOUR_KEY'")
    return key


def normalize_structure(value) -> Structure | None:
    if value is None:
        return None
    if isinstance(value, Structure):
        return value
    if isinstance(value, dict):
        return Structure.from_dict(value)
    raise TypeError(f"Unsupported MP structure payload: {type(value).__name__}")


def normalize_composition(value, structure: Structure | None = None) -> Composition:
    if isinstance(value, Composition):
        return value
    if isinstance(value, (dict, str)) and value:
        try:
            return Composition(value)
        except Exception:
            pass
    if structure is not None:
        return structure.composition
    raise ValueError("MP record has neither a usable composition nor a structure.")


# --------------------------------------------------------------------------
# Materials Project download
# --------------------------------------------------------------------------
def query_system(mpr, system: str, fields=None, require_structure=True):
    print(f"Querying Materials Project: {system}")
    docs = mpr.materials.summary.search(
        chemsys=system, fields=fields or MP_FIELDS, deprecated=False
    )
    valid = []
    for doc in docs:
        if not isinstance(doc, dict):
            raise TypeError(f"Expected raw MP dictionary for {system}; got {type(doc).__name__}")
        mid = str(doc.get("material_id") or "")
        if not mid.startswith("mp-"):
            print(f"  Skipping record with unexpected material ID: {mid!r}")
            continue
        if require_structure and doc.get("structure") is None:
            print(f"  Skipping {mid}: no structure returned")
            continue
        valid.append(doc)
    print(f"  Retrieved {len(valid)} materials for {system}")
    return valid


def mp_doc_to_record(doc: dict, system: str, structure: Structure) -> dict:
    comp = normalize_composition(doc.get("composition"), structure)
    amounts = comp.get_el_amt_dict()
    total = float(sum(amounts.values()))
    return {
        "id": str(doc.get("material_id", "")),
        "formula": comp.reduced_formula,
        "chemical_system": system,
        "nelements": int(doc.get("nelements") or len(comp.elements)),
        "n_sites": len(structure),
        "mp_energy_above_hull": doc.get("energy_above_hull"),
        "mp_formation_energy_per_atom": doc.get("formation_energy_per_atom"),
        "mp_band_gap": doc.get("band_gap"),
        "mp_theoretical": doc.get("theoretical"),
        "mp_database_IDs": str(doc.get("database_IDs")),
        **{f"{el}_fraction": amounts.get(el, 0.0) / total for el in TARGET_ELEMENTS},
    }


def download_target_competitors(mpr, dirs):
    print("\n[1] Downloading all MP phases in Ag-Sn-Se ...")
    items = {}
    for system in TARGET_SUBSYSTEMS:
        for doc in query_system(mpr, system):
            structure = normalize_structure(doc.get("structure"))
            if structure is None:
                continue
            rec = mp_doc_to_record(doc, system, structure)
            structure.to(filename=str(dirs["sources"] / f"{safe_name(rec['id'])}.cif"))
            items[rec["id"]] = {**rec, "source": "MP", "structure": structure}
    pd.DataFrame([{k: v for k, v in r.items() if k != "structure"} for r in items.values()]
                 ).to_csv(dirs["out"] / "mp_ag_sn_se_competitors.csv", index=False)
    print(f"  {len(items)} unique MP structures across Ag-Sn-Se subsystems.")
    return list(items.values())


def download_substitution_sources(mpr, dirs):
    print("\n[2] Downloading substitution source structures ...")
    sources = []
    for system, mapping, label in SUBSTITUTIONS:
        count = 0
        for doc in query_system(mpr, system):
            structure = normalize_structure(doc.get("structure"))
            if structure is None:
                continue
            present = {el.symbol for el in structure.composition.elements}
            if not set(mapping).issubset(present):
                continue
            mid = str(doc["material_id"])
            path = dirs["sources"] / f"{label}_{safe_name(mid)}.cif"
            structure.to(filename=str(path))
            sources.append({
                "source_system": system,
                "source_material_id": mid,
                "source_formula": doc.get("formula_pretty", ""),
                "substitution": label,
                "mapping": json.dumps(mapping),
                "source_theoretical": doc.get("theoretical"),
                "structure": structure,
            })
            count += 1
        print(f"  {system}: {count} structures containing {', '.join(mapping)}")
    pd.DataFrame([{k: v for k, v in s.items() if k != "structure"} for s in sources]
                 ).to_csv(dirs["out"] / "substitution_source_manifest.csv", index=False)
    return sources


# --------------------------------------------------------------------------
# Candidate generation
# --------------------------------------------------------------------------
def substitute_structure(structure: Structure, mapping: dict) -> Structure:
    """Swap every element in `mapping` simultaneously, keeping geometry."""
    result = structure.copy()
    result.replace_species({old: new for old, new in mapping.items()})
    return result


def generate_substitution_candidates(sources, dirs):
    print("\n[3] Generating substituted candidates ...")
    matcher = StructureMatcher(primitive_cell=False, scale=True, attempt_supercell=True,
                               ltol=0.2, stol=0.3, angle_tol=5)
    seen, candidates, skipped = [], [], []
    for src in tqdm(sources, desc="Substitutions"):
        cand = substitute_structure(src["structure"], json.loads(src["mapping"]))
        els = {el.symbol for el in cand.composition.elements}
        if els != set(TARGET_ELEMENTS):
            continue
        if not cand.is_ordered:
            skipped.append({**{k: v for k, v in src.items() if k != "structure"},
                            "reason": "partially occupied sites (cannot relax directly)"})
            continue
        key = composition_key(cand.composition)
        if any(old["key"] == key and matcher.fit(cand, old["structure"]) for old in seen):
            continue
        seen.append({"key": key, "structure": cand})
        cid = f"{src['substitution']}_{src['source_material_id']}_{key}"
        path = dirs["candidates"] / f"{safe_name(cid)}.cif"
        cand.to(filename=str(path))
        candidates.append({
            **{k: v for k, v in src.items() if k != "structure"},
            "id": cid,
            "formula": cand.composition.reduced_formula,
            "composition_key": key,
            "n_sites": len(cand),
            "nelements": 3,
            "source": src["substitution"],
            "structure": cand,
        })
    if skipped:
        pd.DataFrame(skipped).to_csv(dirs["out"] / "substitution_skipped_disordered.csv", index=False)
    pd.DataFrame([{k: v for k, v in c.items() if k != "structure"} for c in candidates]
                 ).to_csv(dirs["out"] / "substitution_candidate_manifest.csv", index=False)
    print(f"  {len(candidates)} unique Ag-Sn-Se candidates ({len(skipped)} disordered skipped).")
    return candidates


# --------------------------------------------------------------------------
# MatterSim relaxation
# --------------------------------------------------------------------------
def load_calculator(model: str, device: str):
    import torch
    from mattersim.forcefield import MatterSimCalculator
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nLoading MatterSim model {model} on {device} ...")
    return MatterSimCalculator(load_path=model, device=device)


def _cell_filter(atoms):
    try:
        from ase.filters import FrechetCellFilter  # ASE >= 3.23
        return FrechetCellFilter(atoms)
    except ImportError:
        from ase.constraints import ExpCellFilter
        return ExpCellFilter(atoms)


def _fix_symmetry_constraint():
    try:
        from ase.constraints import FixSymmetry
    except ImportError:
        from ase.spacegroup.symmetrize import FixSymmetry
    return FixSymmetry


def relax_structure(structure: Structure, calc, fmax=0.05, steps=500,
                    optimizer="FIRE", fix_symmetry=False):
    """Relax positions and cell; return final structure, eV/atom, and run info."""
    from ase.optimize import BFGS, FIRE
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    if fix_symmetry:
        atoms.set_constraint(_fix_symmetry_constraint()(atoms, symprec=1e-3))
    filt = _cell_filter(atoms)
    opt_cls = {"FIRE": FIRE, "BFGS": BFGS}[optimizer]
    opt = opt_cls(filt, logfile=None)
    opt.run(fmax=fmax, steps=steps)

    forces = filt.get_forces()  # includes cell degrees of freedom
    final_fmax = float(np.sqrt((forces ** 2).sum(axis=1)).max())
    atoms.set_constraint()  # drop constraints before conversion
    energy_pa = float(atoms.get_potential_energy()) / len(atoms)
    final = AseAtomsAdaptor.get_structure(atoms)
    info = {
        "relax_steps": int(opt.nsteps),
        "final_fmax": final_fmax,
        "converged": bool(final_fmax <= fmax),
        "volume_change_pct": 100 * (final.volume / structure.volume - 1),
    }
    return final, energy_pa, info


def relax_dataset(items, calc, label, dirs, args, cache):
    records, failures = [], []
    for item in tqdm(items, desc=f"Relaxing {label}"):
        sid = str(item["id"])
        cif_path = dirs["relaxed"] / f"{safe_name(label)}_{safe_name(sid)}.cif"
        key = f"{label}/{sid}"
        meta = {k: v for k, v in item.items() if k != "structure"}
        try:
            if key in cache and cif_path.exists() and not args.no_cache:
                rec = {**meta, **cache[key]}
            else:
                final, e_pa, info = relax_structure(
                    item["structure"], calc, fmax=args.fmax, steps=args.steps,
                    optimizer=args.optimizer, fix_symmetry=args.fix_symmetry,
                )
                final.to(filename=str(cif_path))
                result = {"energy_eV_per_atom": e_pa, "relaxed_cif": str(cif_path), **info}
                cache[key] = result
                rec = {**meta, **result}
            records.append(rec)
        except Exception as exc:
            failures.append({"id": sid, "label": label, "reason": repr(exc)})
            print(f"\n  FAILED {label}/{sid}: {exc}")
    if failures:
        pd.DataFrame(failures).to_csv(dirs["out"] / f"{safe_name(label)}_failures.csv", index=False)
    n_unconv = sum(not r["converged"] for r in records)
    if n_unconv:
        print(f"  WARNING: {n_unconv}/{len(records)} {label} relaxations did not reach fmax "
              f"in {args.steps} steps; see 'converged' column.")
    return records


# --------------------------------------------------------------------------
# Hulls (MatterSim energies only)
# --------------------------------------------------------------------------
def to_entry(rec) -> PDEntry:
    s = Structure.from_file(rec["relaxed_cif"])
    return PDEntry(s.composition, rec["energy_eV_per_atom"] * len(s), name=str(rec["id"]))


def e_above_hull(hull_df: pd.DataFrame, all_df: pd.DataFrame) -> pd.Series:
    """Energy above the hull built from hull_df, for EVERY row of all_df (eV/atom).
    Negative values mean the structure lies below that hull."""
    pdg = PhaseDiagram(list(hull_df["entry"]))
    return pd.Series(
        [pdg.get_decomp_and_e_above_hull(e, allow_negative=True)[1] for e in all_df["entry"]],
        index=all_df.index,
    )


def build_hulls(df: pd.DataFrame, max_mp_ehull: float):
    """Adds e_hull_full, e_hull_blind and e_hull_vs_binaries columns."""
    df = df.copy()
    df["entry"] = [to_entry(r) for _, r in df.iterrows()]
    is_mp = df["source"] == "MP"
    broken = is_mp & (pd.to_numeric(df["mp_energy_above_hull"], errors="coerce") > max_mp_ehull)
    if broken.any():
        print(f"  Excluding {broken.sum()} MP entries with MP E_hull > {max_mp_ehull} eV/atom "
              f"from hull construction: {list(df.loc[broken, 'id'])}")
    usable = df[~broken]
    known_mask = is_mp & (df["nelements"] == 3)
    df["is_known_ternary"] = known_mask
    df["excluded_from_hulls"] = broken

    df["e_hull_full"] = e_above_hull(usable, df)
    df["e_hull_blind"] = e_above_hull(usable[~known_mask[usable.index]], df)
    df["e_hull_vs_binaries"] = e_above_hull(usable[is_mp[usable.index] & (usable["nelements"] < 3)], df)
    return df


# --------------------------------------------------------------------------
# Rediscovery and structure matching
# --------------------------------------------------------------------------
def se_sublattice(s: Structure) -> Structure:
    s = s.copy()
    s.remove_species([el for el in TARGET_ELEMENTS if el != "Se"])
    return s


def assess_rediscovery(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    std = StructureMatcher(**STANDARD_MATCHER)
    loose = StructureMatcher(**LOOSE_MATCHER)
    cands = df[df["source"] != "MP"].copy()
    cands["blind_rank"] = cands["e_hull_blind"].rank(method="min").astype(int)
    rows = []
    for _, known in df[df["is_known_ternary"]].iterrows():
        k_relaxed = Structure.from_file(known["relaxed_cif"])
        k_original = Structure.from_file(out / "substitution_sources" / f"{safe_name(known['id'])}.cif")
        subset = cands[cands["formula"] == known["formula"]]
        for _, c in subset.iterrows():
            s = Structure.from_file(c["relaxed_cif"])
            rows.append({
                "known_formula": known["formula"],
                "known_id": known["id"],
                "known_mp_theoretical": known.get("mp_theoretical"),
                "candidate_id": c["id"],
                "source_formula": c.get("source_formula"),
                "candidate_e_hull_blind_meV": 1000 * c["e_hull_blind"],
                "candidate_blind_rank": int(c["blind_rank"]),
                "dE_vs_known_meV_per_atom": 1000 * (c["energy_eV_per_atom"] - known["energy_eV_per_atom"]),
                "match_relaxed_known_standard": std.fit(s, k_relaxed),
                "match_original_known_standard": std.fit(s, k_original),
                "match_relaxed_known_loose": loose.fit(s, k_relaxed),
                "se_sublattice_match_loose": loose.fit(se_sublattice(s), se_sublattice(k_relaxed)),
                "candidate_spacegroup": s.get_space_group_info(symprec=0.1)[0],
                "known_spacegroup": k_relaxed.get_space_group_info(symprec=0.1)[0],
            })
        if subset.empty:
            rows.append({"known_formula": known["formula"], "known_id": known["id"],
                         "known_mp_theoretical": known.get("mp_theoretical"),
                         "candidate_id": None, "note": "no candidate at this composition"})
    res = pd.DataFrame(rows)
    res.to_csv(out / "known_ternary_rediscovery.csv", index=False)
    return res


# --------------------------------------------------------------------------
# Calibration against MP DFT
# --------------------------------------------------------------------------
def calibrate_against_mp(df: pd.DataFrame, out: Path) -> dict:
    mp = df[(df["source"] == "MP") & ~df["excluded_from_hulls"]].copy()
    pdg = PhaseDiagram(list(mp["entry"]))
    mp["model_formation_energy_per_atom"] = [pdg.get_form_energy_per_atom(e) for e in mp["entry"]]
    mp["mp_formation_energy_per_atom"] = pd.to_numeric(mp["mp_formation_energy_per_atom"])
    mp["mp_energy_above_hull"] = pd.to_numeric(mp["mp_energy_above_hull"])

    # MP DFT stabilization of each known ternary vs elements + binaries
    def mp_entry(r):
        comp = Composition({el: r[f"{el}_fraction"] for el in TARGET_ELEMENTS})
        return PDEntry(comp, r["mp_formation_energy_per_atom"] * comp.num_atoms, name=r["id"])
    bins = mp[mp["nelements"] < 3]
    pd_bin = PhaseDiagram([mp_entry(r) for _, r in bins.iterrows()])
    stab = []
    for _, r in mp[mp["nelements"] == 3].iterrows():
        dft = pd_bin.get_decomp_and_e_above_hull(mp_entry(r), allow_negative=True)[1]
        stab.append({"formula": r["formula"], "id": r["id"],
                     "dft_vs_binaries_meV": 1000 * dft,
                     "mattersim_vs_binaries_meV": 1000 * r["e_hull_vs_binaries"]})
    stab_df = pd.DataFrame(stab)
    stab_df.to_csv(out / "calibration_ternary_stabilization.csv", index=False)

    summary = {
        "n_mp_structures": int(len(mp)),
        "formation_energy_MAE_eV_per_atom": float((mp["model_formation_energy_per_atom"]
                                                   - mp["mp_formation_energy_per_atom"]).abs().mean()),
        "formation_energy_pearson_r": float(np.corrcoef(mp["model_formation_energy_per_atom"],
                                                        mp["mp_formation_energy_per_atom"])[0, 1]),
        "e_hull_MAE_eV_per_atom": float((mp["e_hull_full"] - mp["mp_energy_above_hull"]).abs().mean()),
    }
    try:
        from scipy.stats import spearmanr
        summary["e_hull_spearman"] = float(spearmanr(mp["e_hull_full"], mp["mp_energy_above_hull"])[0])
    except ImportError:
        pass
    if len(stab_df):
        ratio = stab_df["dft_vs_binaries_meV"] / stab_df["mattersim_vs_binaries_meV"]
        summary["dft_over_model_stabilization_ratio"] = {
            f: float(x) for f, x in zip(stab_df["formula"], ratio)}
    mp.drop(columns=["entry"]).to_csv(out / "calibration_mp_structures.csv", index=False)
    return summary


def compare_with_chgnet(df: pd.DataFrame, chgnet_csv: Path, out: Path):
    """Side-by-side of best structure per composition: MatterSim vs earlier CHGNet run.
    Accepts reanalysis_all_entries.csv (columns formula, kind, eh_blind)."""
    old = pd.read_csv(chgnet_csv)
    if "eh_blind" not in old.columns:
        print(f"  {chgnet_csv} has no 'eh_blind' column; skipping CHGNet comparison.")
        return None
    if "nel" in old.columns:
        old = old[old["nel"] == 3]
    if "kind" in old.columns:
        old = old[old["kind"] != "MP"]  # candidates only
    old_best = old.groupby("formula")["eh_blind"].min().mul(1000).rename("chgnet_e_hull_blind_meV")
    new = df[(df["nelements"] == 3) & (df["source"] != "MP")]
    new_best = new.groupby("formula")["e_hull_blind"].min().mul(1000).rename("mattersim_e_hull_blind_meV")
    cmp = pd.concat([new_best, old_best], axis=1).sort_values("mattersim_e_hull_blind_meV")
    cmp.to_csv(out / "mattersim_vs_chgnet_blind_hull.csv")
    return cmp


# --------------------------------------------------------------------------
# MP survey of focus systems
# --------------------------------------------------------------------------
def run_synthesizability_survey(mpr, out: Path):
    print("\n[6] Surveying MP stability and theoretical flags in focus systems ...")
    fields = ["material_id", "formula_pretty", "composition", "nelements",
              "energy_above_hull", "theoretical", "database_IDs"]
    rows = []
    for system in tqdm(FOCUS_TERNARY_SYSTEMS, desc="MP focus systems"):
        try:
            docs = query_system(mpr, system, fields=fields, require_structure=False)
        except Exception as exc:
            print(f"\n  MP query failed for {system}: {exc}")
            continue
        for doc in docs:
            if int(doc.get("nelements") or 0) != 3:
                continue
            rows.append({
                "material_id": str(doc.get("material_id", "")),
                "formula": doc.get("formula_pretty", ""),
                "chemical_system": system,
                "energy_above_hull_mp": doc.get("energy_above_hull"),
                "theoretical_mp": doc.get("theoretical"),
                "database_IDs": str(doc.get("database_IDs")),
            })
        time.sleep(0.1)
    df = pd.DataFrame(rows).drop_duplicates("material_id")
    if df.empty:
        print("  No focus-system ternary entries returned.")
        return {}
    df["energy_above_hull_mp"] = pd.to_numeric(df["energy_above_hull_mp"], errors="coerce")
    df["stable_mp_1meV"] = df["energy_above_hull_mp"] <= 0.001
    df["theoretical_mp"] = df["theoretical_mp"].astype("boolean")
    df.to_csv(out / "mp_focus_ternaries_all.csv", index=False)

    stable = df[df["stable_mp_1meV"] & df["theoretical_mp"].notna()]
    experimental = df[df["theoretical_mp"] == False]  # noqa: E712
    exp_best = experimental.groupby("formula")["energy_above_hull_mp"].min()
    counts = df.groupby("chemical_system").size().reindex(FOCUS_TERNARY_SYSTEMS, fill_value=0)
    summary = {
        "n_ternary_entries": int(len(df)),
        "entries_per_system": {k: int(v) for k, v in counts.items()},
        "systems_with_no_ternaries": [k for k, v in counts.items() if v == 0],
        "n_stable_entries_le_1meV": int(len(stable)),
        "n_stable_marked_theoretical": int(stable["theoretical_mp"].sum()),
        "stable_theoretical_formulas": sorted(stable.loc[stable["theoretical_mp"] == True, "formula"]),  # noqa: E712
        "n_experimental_compositions": int(len(exp_best)),
        "n_experimental_compositions_above_1meV": int((exp_best > 0.001).sum()),
        "experimental_compositions_above_hull_meV": {
            f: round(1000 * float(v), 1) for f, v in exp_best[exp_best > 0.001].sort_values().items()},
        "interpretation": ("theoretical=True means MP holds no experimental record; "
                           "it is not proof that a compound has never been synthesized."),
    }
    (out / "mp_synthesizability_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def make_dirs(base: Path, out_name: str) -> dict:
    out = base / out_name
    dirs = {"out": out, "sources": out / "substitution_sources",
            "candidates": out / "candidate_cifs", "relaxed": out / "relaxed_cifs"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def print_report(df, rediscovery, calib, cmp, survey):
    pd.set_option("display.width", 200)
    cands = df[df["source"] != "MP"].copy()
    best = (cands.sort_values("e_hull_blind").groupby("formula", as_index=False).first()
            .sort_values("e_hull_blind"))
    print("\n=== Candidates: best structure per composition (blind hull, meV/atom) ===")
    print(best.assign(e_hull_blind_meV=(1000 * best["e_hull_blind"]).round(1))
          [["formula", "id", "source_formula", "e_hull_blind_meV", "converged"]].to_string(index=False))
    if not rediscovery.empty and "match_relaxed_known_standard" in rediscovery:
        print("\n=== Rediscovery of known ternaries ===")
        hits = rediscovery[rediscovery["match_relaxed_known_standard"] == True]  # noqa: E712
        for f, g in rediscovery.groupby("known_formula"):
            h = hits[hits["known_formula"] == f]
            best_e = g["candidate_e_hull_blind_meV"].min()
            print(f"  {f:10s} candidates={g['candidate_id'].notna().sum():2d}  "
                  f"best blind E_hull={best_e:6.1f} meV/atom  exact structure matches={len(h)}")
    print("\n=== MatterSim vs MP DFT ===")
    print(json.dumps(calib, indent=2))
    if cmp is not None:
        print("\n=== MatterSim vs CHGNet (blind hull, best per composition, meV/atom) ===")
        print(cmp.round(1).to_string())
    if survey:
        print("\n=== MP focus-system survey ===")
        print(json.dumps({k: v for k, v in survey.items() if k != "interpretation"}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="MatterSim-v1.0.0-5M.pth",
                   help="MatterSim checkpoint (MatterSim-v1.0.0-1M.pth is faster)")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--optimizer", choices=["FIRE", "BFGS"], default="FIRE")
    p.add_argument("--fix-symmetry", action="store_true",
                   help="Keep the starting space group during relaxation")
    p.add_argument("--max-mp-ehull", type=float, default=1.0,
                   help="Exclude MP entries above this E_hull (eV/atom) from hulls (broken structures)")
    p.add_argument("--base-dir", default=str(Path(__file__).resolve().parent / "Ag_Sn_Se_Analysis"))
    p.add_argument("--out-name", default="Discovery_Experiments_MatterSim")
    p.add_argument("--compare-chgnet", default=None,
                   help="Path to reanalysis_all_entries.csv from the CHGNet run")
    p.add_argument("--skip-mp-survey", action="store_true")
    p.add_argument("--no-cache", action="store_true", help="Re-relax even if cached results exist")
    args = p.parse_args()

    from mp_api.client import MPRester

    dirs = make_dirs(Path(args.base_dir), args.out_name)
    out = dirs["out"]
    cache_path = out / "relax_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    with MPRester(get_mp_key(), use_document_model=False) as mpr:
        competitors = download_target_competitors(mpr, dirs)
        sources = download_substitution_sources(mpr, dirs)
        candidates = generate_substitution_candidates(sources, dirs)

        calc = load_calculator(args.model, args.device)
        print("\n[4] Relaxing MP phases and candidates with MatterSim ...")
        try:
            comp_rec = relax_dataset(competitors, calc, "MP_competitors", dirs, args, cache)
            cand_rec = relax_dataset(candidates, calc, "substitution_candidates", dirs, args, cache)
        finally:
            cache_path.write_text(json.dumps(cache, indent=1))

        print("\n[5] Building MatterSim-only hulls (full, blind, binaries-only) ...")
        df = build_hulls(pd.DataFrame(comp_rec + cand_rec), args.max_mp_ehull)
        df.drop(columns=["entry"]).to_csv(out / "mattersim_all_entries.csv", index=False)
        df[df["source"] != "MP"].sort_values("e_hull_blind").drop(columns=["entry"]).to_csv(
            out / "mattersim_candidates_ranked_blind.csv", index=False)
        df[(df["source"] != "MP") & (df["e_hull_blind"] <= 0.05)].drop(columns=["entry"]).to_csv(
            out / "mattersim_candidates_within_50meV_blind.csv", index=False)

        rediscovery = assess_rediscovery(df, out)
        calib = calibrate_against_mp(df, out)
        cmp = compare_with_chgnet(df, Path(args.compare_chgnet), out) if args.compare_chgnet else None
        survey = {} if args.skip_mp_survey else run_synthesizability_survey(mpr, out)

    summary = {"model": args.model, "fmax": args.fmax, "steps": args.steps,
               "optimizer": args.optimizer, "fix_symmetry": args.fix_symmetry,
               "calibration": calib, "survey": survey}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print_report(df, rediscovery, calib, cmp, survey)
    print(f"\nFinished. Results saved in: {out}")


if __name__ == "__main__":
    main()