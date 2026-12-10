#!/usr/bin/env python3
"""
Priority Ag-Sn-Se materials-discovery experiments.

Implements:
  1. Held-out rediscovery by element substitution:
       Ag-Sn-S: S -> Se
       Cu-Sn-Se: Cu -> Ag
       Ag-Ge-Se: Ge -> Sn
  2. CHGNet relaxation and a CHGNet-consistent Ag-Sn-Se convex hull.
     All MP competing phases in the Ag-Sn-Se chemical system are relaxed
     with the same CHGNet model before the hull is constructed.
  3. Materials Project survey of ternaries in the proposal focus families:
       (Ag or Cu) + (Ge, Sn, or Pb) + (Se or Te)
     Reports the fraction of MP entries marked theoretical among entries
     at or below the MP stability threshold.

IMPORTANT:
  - CHGNet hull energies are model estimates, not DFT energies.
  - The hull is only as complete as the downloaded competing-phase set.
  - This script does not mix MP DFT energies with CHGNet energies in a hull.
  - A theoretical=True MP entry means MP currently marks it hypothetical;
    it does not prove that a material has never been synthesized elsewhere.
  - Rediscovery is assessed compositionally and, separately, by structural
    matching when a known reference CIF is available.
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

from mp_api.client import MPRester
from pymatgen.analysis.phase_diagram import PhaseDiagram, PDEntry
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "Ag_Sn_Se_Analysis"
CIF_DIR = BASE / "cifs"
OUT = BASE / "Discovery_Experiments"
SOURCE_DIR = OUT / "substitution_sources"
CANDIDATE_DIR = OUT / "candidate_cifs"
RELAXED_DIR = OUT / "relaxed_cifs"
for d in (OUT, SOURCE_DIR, CANDIDATE_DIR, RELAXED_DIR):
    d.mkdir(parents=True, exist_ok=True)

KNOWN_TERNARIES = {
    "Ag2SnSe3": "mp-1096812",
    "Ag8SnSe6": "mp-17984",
    "AgSnSe2": "mp-1229011",
}
SUBSTITUTIONS = [
    ("Ag-Sn-S", "S", "Se", "S_to_Se"),
    ("Cu-Sn-Se", "Cu", "Ag", "Cu_to_Ag"),
    ("Ag-Ge-Se", "Ge", "Sn", "Ge_to_Sn"),
]
FOCUS_TERNARY_SYSTEMS = [
    f"{coinage}-{group14}-{chalcogen}"
    for coinage, group14, chalcogen in itertools.product(
        ("Ag", "Cu"), ("Ge", "Sn", "Pb"), ("Se", "Te")
    )
]
MP_FIELDS = [
    "material_id", "formula_pretty", "composition", "elements",
    "nelements", "energy_above_hull", "formation_energy_per_atom",
    "band_gap", "theoretical", "database_IDs", "structure",
    "symmetry", "volume", "density",
]


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


def get_mp_key() -> str:
    key = os.environ.get("MP_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "MP_API_KEY is not set. Run: export MP_API_KEY='YOUR_KEY'"
        )
    return key


def normalize_structure(value) -> Structure | None:
    """Convert a raw Materials Project structure payload to pymatgen Structure."""
    if value is None:
        return None
    if isinstance(value, Structure):
        return value
    if isinstance(value, dict):
        return Structure.from_dict(value)
    raise TypeError(
        f"Unsupported MP structure payload: {type(value).__name__}; "
        "expected pymatgen Structure or serialized structure dictionary."
    )


def normalize_composition(value, structure: Structure | None = None) -> Composition:
    """Convert an MP composition payload to Composition, with structure fallback."""
    if isinstance(value, Composition):
        return value
    if isinstance(value, dict):
        try:
            return Composition(value)
        except Exception:
            pass
    if isinstance(value, str) and value.strip():
        try:
            return Composition(value)
        except Exception:
            pass
    if structure is not None:
        return structure.composition
    raise ValueError("MP record has neither a usable composition nor a structure.")


def mp_doc_to_record(doc: dict, system: str, structure: Structure | None = None) -> dict:
    """Convert one raw MP API dictionary into a JSON/CSV-friendly record."""
    if not isinstance(doc, dict):
        raise TypeError(f"Expected raw MP dictionary, received {type(doc).__name__}")

    if structure is None:
        structure = normalize_structure(doc.get("structure"))

    comp = normalize_composition(doc.get("composition"), structure)
    amounts = comp.get_el_amt_dict()
    total = float(sum(amounts.values()))
    if total <= 0:
        raise ValueError(f"Invalid composition for MP record {doc.get('material_id')}")

    nelements = doc.get("nelements")
    if nelements is None:
        nelements = len(comp.elements)

    return {
        "material_id": str(doc.get("material_id", "")),
        "formula": doc.get("formula_pretty") or comp.reduced_formula,
        "chemical_system": system,
        "nelements": int(nelements),
        "n_sites": len(structure) if structure is not None else None,
        "energy_above_hull_mp": doc.get("energy_above_hull"),
        "formation_energy_per_atom_mp": doc.get("formation_energy_per_atom"),
        "band_gap_mp": doc.get("band_gap"),
        "theoretical": doc.get("theoretical"),
        "database_IDs": str(doc.get("database_IDs")),
        "Ag_fraction": amounts.get("Ag", 0.0) / total,
        "Sn_fraction": amounts.get("Sn", 0.0) / total,
        "Se_fraction": amounts.get("Se", 0.0) / total,
    }


def query_system(mpr, system: str, fields=None, require_structure=True):
    """Query MP and return raw dictionaries; normalize structures downstream."""
    print(f"Querying Materials Project: {system}")
    if fields is None:
        fields = MP_FIELDS

    docs = mpr.materials.summary.search(
        chemsys=system,
        fields=fields,
        deprecated=False,
    )

    valid_docs = []
    for doc in docs:
        if not isinstance(doc, dict):
            # use_document_model=False should return dictionaries. Fail loudly
            # rather than silently mixing data representations.
            raise TypeError(
                f"Expected raw MP dictionary for {system}; got {type(doc).__name__}"
            )

        mid = str(doc.get("material_id") or "")
        if not mid.startswith("mp-"):
            print(f"Skipping record with unexpected material ID: {mid!r}")
            continue

        if require_structure and doc.get("structure") is None:
            print(f"Skipping {mid}: no structure returned")
            continue

        valid_docs.append(doc)

    print(f"Retrieved {len(valid_docs)} materials for {system}")
    return valid_docs


def download_target_competitors(mpr):
    """Download all MP phases in Ag-Sn-Se, including elemental and binary phases."""
    print("\n[1/3] Downloading all MP competing phases for Ag-Sn-Se ...")
    systems = ["Ag", "Sn", "Se", "Ag-Sn", "Ag-Se", "Sn-Se", "Ag-Sn-Se"]
    structures = {}
    rows_by_id = {}

    for system in systems:
        print(f"  Querying competing subsystem {system} ...")
        for doc in query_system(mpr, system, require_structure=True):
            mid = str(doc["material_id"])
            structure = normalize_structure(doc.get("structure"))
            if structure is None:
                continue

            structures[mid] = structure
            rows_by_id[mid] = mp_doc_to_record(doc, system, structure)
            structure.to(filename=str(SOURCE_DIR / f"{safe_name(mid)}.cif"))

    rows = list(rows_by_id.values())
    pd.DataFrame(rows).to_csv(OUT / "mp_ag_sn_se_competitors.csv", index=False)
    print(f"Downloaded {len(structures)} unique structures across Ag-Sn-Se subsystems.")
    return structures, rows


def download_substitution_sources(mpr):
    """Download the three related source systems used for element substitutions."""
    print("\nDownloading substitution source structures ...")
    sources = []

    for system, old_el, new_el, label in SUBSTITUTIONS:
        docs = query_system(mpr, system, require_structure=True)
        count = 0

        for doc in docs:
            structure = normalize_structure(doc.get("structure"))
            if structure is None:
                continue

            present_elements = {el.symbol for el in structure.composition.elements}
            if old_el not in present_elements:
                continue

            mid = str(doc["material_id"])
            path = SOURCE_DIR / f"{label}_{safe_name(mid)}.cif"
            structure.to(filename=str(path))

            sources.append({
                "source_system": system,
                "source_material_id": mid,
                "source_formula": doc.get("formula_pretty", ""),
                "old_element": old_el,
                "new_element": new_el,
                "substitution": label,
                "cif_path": str(path),
            })
            count += 1

        print(f"  {system}: {count} structures containing {old_el}")

    pd.DataFrame(sources).to_csv(
        OUT / "substitution_source_manifest.csv", index=False
    )
    return sources


def substitute_structure(structure: Structure, old_el: str, new_el: str) -> Structure:
    """Replace every occurrence of old_el by new_el, preserving geometry initially."""
    result = structure.copy()
    old_sites = [i for i, site in enumerate(result) if old_el in site.species]
    if not old_sites:
        raise ValueError(f"No {old_el} sites found")
    for i in old_sites:
        site = result[i]
        # Preserve fractional occupancies for disordered sites.
        replacement = {}
        for species, occ in site.species.items():
            symbol = species.symbol
            replacement[new_el if symbol == old_el else symbol] = occ
        result.replace(i, replacement, properties=site.properties)
    return result


def composition_key(comp: Composition) -> str:
    """Reduced formula normalized to a deterministic element-symbol ordering."""
    reduced = comp.reduced_composition
    return reduced.alphabetical_formula.replace(" ", "")


def generate_substitution_candidates(sources):
    print("\nGenerating substituted candidate structures ...")
    candidates = []
    matcher = StructureMatcher(
        primitive_cell=False, scale=True, attempt_supercell=True,
        ltol=0.2, stol=0.3, angle_tol=5
    )
    seen = []
    for item in tqdm(sources, desc="Substitutions"):
        source = Structure.from_file(item["cif_path"])
        candidate = substitute_structure(
            source, item["old_element"], item["new_element"]
        )
        els = {el.symbol for el in candidate.composition.elements}
        if not {"Ag", "Sn", "Se"}.issubset(els) or not els.issubset({"Ag", "Sn", "Se"}):
            continue
        key = composition_key(candidate.composition)
        # De-duplicate only if both composition and structure match.
        duplicate = False
        for old in seen:
            if old["composition_key"] == key and matcher.fit(candidate, old["structure"]):
                duplicate = True
                break
        if duplicate:
            continue
        seen.append({"composition_key": key, "structure": candidate})
        cid = f"{item['substitution']}_{item['source_material_id']}_{key}"
        cif_path = CANDIDATE_DIR / f"{safe_name(cid)}.cif"
        candidate.to(filename=str(cif_path))
        candidates.append({
            **item,
            "candidate_id": cid,
            "candidate_formula": candidate.composition.reduced_formula,
            "composition_key": key,
            "n_sites": len(candidate),
            "cif_path": str(cif_path),
            "structure": candidate,
        })
    print(f"Generated {len(candidates)} unique Ag-Sn-Se candidate structures.")
    return candidates


def load_chgnet():
    from chgnet.model import CHGNet, StructOptimizer
    print("\nLoading CHGNet 0.3.0 ...")
    model = CHGNet.load(model_name="0.3.0")
    relaxer = StructOptimizer(model=model)
    return model, relaxer


def relax_and_score(structure, model, relaxer, fmax=0.05, steps=300):
    """
    Relax structure, then re-evaluate energy on the final geometry.
    CHGNet predict_structure()['e'] is in eV/atom.
    """
    result = relaxer.relax(
        structure,
        fmax=fmax,
        steps=steps,
        relax_cell=True,
        verbose=False,
    )
    final_structure = result.get("final_structure")
    if final_structure is None:
        raise RuntimeError("CHGNet relaxer did not return final_structure")
    pred = model.predict_structure(final_structure, task="e")
    energy_value = pred["e"]
    if hasattr(energy_value, "detach"):
        energy_value = energy_value.detach().cpu().numpy()
    energy_pa = float(np.asarray(energy_value).reshape(-1)[0])
    return final_structure, energy_pa, result


def relax_dataset(items, model, relaxer, label, fmax, steps):
    records = []
    failures = []
    for item in tqdm(items, desc=f"Relaxing {label}"):
        sid = str(item["id"])
        try:
            structure = item["structure"]
            final, energy_pa, result = relax_and_score(
                structure, model, relaxer, fmax=fmax, steps=steps
            )
            cif_path = RELAXED_DIR / f"{safe_name(label)}_{safe_name(sid)}.cif"
            final.to(filename=str(cif_path))
            records.append({
                **{k: v for k, v in item.items() if k != "structure"},
                "chgnet_energy_eV_per_atom": energy_pa,
                "n_sites_relaxed": len(final),
                "relaxed_cif": str(cif_path),
                "relax_steps_recorded": len(getattr(result.get("trajectory"), "energies", [])),
            })
        except Exception as exc:
            failures.append({"id": sid, "label": label, "reason": repr(exc)})
            print(f"\nFAILED {label}/{sid}: {exc}")
    if failures:
        pd.DataFrame(failures).to_csv(OUT / f"{safe_name(label)}_failures.csv", index=False)
    return records


def build_chgnet_hull(competitor_records, candidate_records):
    """
    Build a single Ag-Sn-Se phase diagram using CHGNet energies for all entries.
    For each exact reduced composition, retain the lowest CHGNet energy.
    """
    all_records = competitor_records + candidate_records
    best = {}
    for rec in all_records:
        if rec.get("chgnet_energy_eV_per_atom") is None:
            continue
        cif = rec.get("relaxed_cif")
        if not cif or not Path(cif).exists():
            continue
        structure = Structure.from_file(cif)
        key = composition_key(structure.composition)
        if key not in best or rec["chgnet_energy_eV_per_atom"] < best[key]["chgnet_energy_eV_per_atom"]:
            best[key] = rec

    entries = []
    entry_records = []
    for key, rec in best.items():
        structure = Structure.from_file(rec["relaxed_cif"])
        total_energy = float(rec["chgnet_energy_eV_per_atom"]) * len(structure)
        entry = PDEntry(structure.composition, total_energy, name=str(rec["id"]))
        entries.append(entry)
        entry_records.append((entry, rec))

    if len(entries) < 4:
        raise RuntimeError(
            f"Only {len(entries)} unique relaxed compositions; insufficient "
            "for a meaningful ternary phase diagram."
        )
    pd_obj = PhaseDiagram(entries)
    rows = []
    for entry, rec in entry_records:
        e_above = float(pd_obj.get_e_above_hull(entry))
        rows.append({
            **{k: v for k, v in rec.items() if k not in ("structure",)},
            "chgnet_energy_above_hull_eV_per_atom": e_above,
            "on_chgnet_hull": e_above <= 1e-5,
        })
    return pd_obj, pd.DataFrame(rows)


def assess_rediscovery(ranked_df):
    known = []
    matcher = StructureMatcher(
        primitive_cell=True, scale=True, attempt_supercell=True,
        ltol=0.2, stol=0.3, angle_tol=5
    )
    for formula, mpid in KNOWN_TERNARIES.items():
        target = composition_key(Composition(formula))
        subset = ranked_df[ranked_df["composition_key"] == target].copy()
        reference_path = SOURCE_DIR / f"{mpid}.cif"
        reference = Structure.from_file(reference_path) if reference_path.exists() else None
        if len(subset):
            subset = subset.sort_values("chgnet_energy_above_hull_eV_per_atom")
            best = subset.iloc[0].to_dict()
            best["known_reference_formula"] = formula
            best["known_reference_material_id"] = mpid
            best["rediscovered_composition"] = True
            best["structurally_matches_known_reference"] = (
                bool(matcher.fit(Structure.from_file(best["relaxed_cif"]), reference))
                if reference is not None and best.get("relaxed_cif") else None
            )
            best["rank_within_all_candidate_structures"] = int(
                ranked_df["chgnet_energy_above_hull_eV_per_atom"]
                .rank(method="min").loc[subset.index[0]]
            )
            known.append(best)
        else:
            known.append({
                "known_reference_formula": formula,
                "known_reference_material_id": mpid,
                "rediscovered_composition": False,
                "structurally_matches_known_reference": False,
                "note": "No substitution candidate with this reduced composition",
            })
    result = pd.DataFrame(known)
    result.to_csv(OUT / "known_ternary_rediscovery.csv", index=False)
    return result


def run_synthesizability_survey(mpr):
    print("\n[3/3] Surveying MP theoretical/stable flags in focus ternary systems ...")
    rows = []
    survey_fields = [
        "material_id", "formula_pretty", "composition", "nelements",
        "energy_above_hull", "theoretical", "database_IDs",
    ]

    for system in tqdm(FOCUS_TERNARY_SYSTEMS, desc="MP focus systems"):
        try:
            docs = query_system(
                mpr, system, fields=survey_fields, require_structure=False
            )
        except Exception as exc:
            print(f"\nMP query failed for {system}: {exc}")
            continue

        for doc in docs:
            try:
                nelements = int(doc.get("nelements") or 0)
            except (TypeError, ValueError):
                nelements = 0
            if nelements != 3:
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
        print("No focus-system ternary entries returned.")
        return df

    df["energy_above_hull_mp"] = pd.to_numeric(
        df["energy_above_hull_mp"], errors="coerce"
    )
    df["stable_mp_1meV"] = df["energy_above_hull_mp"] <= 0.001
    stable = df[df["stable_mp_1meV"]].copy()
    stable["theoretical_mp"] = stable["theoretical_mp"].astype("boolean")
    known_status = stable[stable["theoretical_mp"].notna()]
    n_stable = len(known_status)
    n_theoretical = int(known_status["theoretical_mp"].sum())
    pct = 100 * n_theoretical / n_stable if n_stable else np.nan

    df.to_csv(OUT / "mp_focus_ternaries_all.csv", index=False)
    stable.to_csv(OUT / "mp_focus_ternaries_stable.csv", index=False)
    summary = {
        "focus_ternary_systems": FOCUS_TERNARY_SYSTEMS,
        "n_ternary_entries": int(len(df)),
        "n_stable_entries_le_1meV_atom": int(len(stable)),
        "n_stable_with_known_theoretical_flag": int(n_stable),
        "n_stable_marked_theoretical": int(n_theoretical),
        "percent_stable_marked_theoretical": pct,
        "interpretation": (
            "MP theoretical=True is used as a database proxy for currently "
            "hypothetical/not reported synthesized; it is not proof of global "
            "absence of experimental synthesis."
        ),
    }
    (OUT / "mp_synthesizability_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print("\nMP focus-system summary:")
    print(json.dumps(summary, indent=2))
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--skip-mp-survey", action="store_true")
    parser.add_argument("--skip-relax", action="store_true")
    args = parser.parse_args()

    api_key = get_mp_key()
    with MPRester(api_key, use_document_model=False) as mpr:
        # Download complete competing phases and source structures.
        competitor_structures, competitor_meta = download_target_competitors(mpr)
        source_manifest = download_substitution_sources(mpr)

        # Build the substitution candidate pool.
        candidates = generate_substitution_candidates(source_manifest)

        # Save candidate manifest without embedded Structure objects.
        cand_manifest = [
            {k: v for k, v in item.items() if k != "structure"}
            for item in candidates
        ]
        pd.DataFrame(cand_manifest).to_csv(
            OUT / "substitution_candidate_manifest.csv", index=False
        )

        if not args.skip_relax:
            model, relaxer = load_chgnet()

            # Relax every MP competing phase in the Ag-Sn-Se ternary system.
            comp_items = [
                {"id": mid, "formula": str(st.composition.reduced_formula),
                 "source": "MP_competitor", "structure": st}
                for mid, st in competitor_structures.items()
            ]
            comp_relaxed = relax_dataset(
                comp_items, model, relaxer, "MP_competitors",
                args.fmax, args.steps
            )
            pd.DataFrame(comp_relaxed).to_csv(
                OUT / "chgnet_relaxed_competitors.csv", index=False
            )

            # Relax all substituted candidates.
            cand_items = [
                {**{k: v for k, v in item.items() if k != "structure"},
                 "id": item["candidate_id"], "source": item["substitution"],
                 "structure": item["structure"]}
                for item in candidates
            ]
            cand_relaxed = relax_dataset(
                cand_items, model, relaxer, "substitution_candidates",
                args.fmax, args.steps
            )
            pd.DataFrame(cand_relaxed).to_csv(
                OUT / "chgnet_relaxed_candidates.csv", index=False
            )

            # Hull uses ONLY CHGNet-relaxed energies.
            _, ranked = build_chgnet_hull(comp_relaxed, cand_relaxed)
            ranked.to_csv(OUT / "chgnet_candidate_hull_ranking.csv", index=False)

            # Explicitly test whether CHGNet places the three known ternaries
            # on or near its own consistently computed hull.
            known_hull_rows = []
            for known_formula, known_mpid in KNOWN_TERNARIES.items():
                match = ranked[ranked["id"].astype(str) == known_mpid]
                if len(match):
                    rec = match.iloc[0].to_dict()
                    rec["known_reference_formula"] = known_formula
                    known_hull_rows.append(rec)
                else:
                    known_hull_rows.append({
                        "known_reference_formula": known_formula,
                        "id": known_mpid,
                        "note": "Known MP reference structure was not successfully relaxed."
                    })
            pd.DataFrame(known_hull_rows).to_csv(
                OUT / "known_ternary_chgnet_hull.csv", index=False
            )

            candidate_ranked = ranked[
                ranked.get("source", pd.Series(index=ranked.index)).astype(str)
                != "MP_competitor"
            ].copy()
            candidate_ranked = candidate_ranked.sort_values(
                "chgnet_energy_above_hull_eV_per_atom"
            )
            candidate_ranked.to_csv(
                OUT / "chgnet_substitution_candidates_ranked.csv", index=False
            )
            assess_rediscovery(candidate_ranked)

            # A concise top-candidate table with the requested 50 meV/atom cutoff.
            near = candidate_ranked[
                candidate_ranked["chgnet_energy_above_hull_eV_per_atom"] <= 0.05
            ]
            near.to_csv(OUT / "chgnet_candidates_within_50meV.csv", index=False)
            print(f"\nCandidates <= 50 meV/atom from CHGNet hull: {len(near)}")

        if not args.skip_mp_survey:
            run_synthesizability_survey(mpr)

    print(f"\nFinished. Results saved in: {OUT}")


if __name__ == "__main__":
    main()
