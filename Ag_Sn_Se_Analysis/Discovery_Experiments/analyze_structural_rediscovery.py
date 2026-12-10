#!/usr/bin/env python3
"""
Symmetry-aware structural rediscovery analysis for Ag-Sn-Se.

Run from the project directory on Styx:
    conda activate ag_sn_se
    cd /home/calliesardina/materials/Ag_Sn_Se_Analysis/Discovery_Experiments
    python analyze_structural_rediscovery.py

The script:
  * Uses the exact Ag-Sn-Se reference structures already downloaded from MP
    (or retrieves them by current MP material ID if a CIF is missing).
  * Compares every generated candidate CIF against all three reference
    structures using pymatgen StructureMatcher.
  * Compares both as-generated and CHGNet-relaxed candidate structures.
  * Also compares CHGNet-relaxed candidates to CHGNet-relaxed reference
    structures where available, for a like-for-like comparison.
  * Reports strict/moderate/loose tolerance sensitivity and RMS distances.

No candidate is called a structural rediscovery based on formula alone.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import pandas as pd
from pymatgen.core import Structure, Composition
from pymatgen.io.cif import CifWriter
from pymatgen.analysis.structure_matcher import StructureMatcher, SpeciesComparator

try:
    from mp_api.client import MPRester
except Exception:
    MPRester = None


# ---------------------------------------------------------------------------
# Paths and reference records
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

CANDIDATE_TABLE = HERE / "chgnet_relaxed_candidates.csv"
MANIFEST_TABLE = HERE / "substitution_candidate_manifest.csv"
RAW_CANDIDATE_DIR = HERE / "candidate_cifs"
RELAXED_CANDIDATE_DIR = HERE / "relaxed_cifs"
SOURCE_CIF_DIR = HERE / "substitution_sources"
RELAXED_CIF_DIR = HERE / "relaxed_cifs"

OUT_DIR = HERE / "structural_rediscovery"
REF_DIR = OUT_DIR / "reference_cifs"
REF_RELAXED_DIR = OUT_DIR / "reference_chgnet_relaxed_cifs"

# Current MP IDs are taken from mp_ag_sn_se_competitors.csv in the run output.
# Older IDs are retained as aliases for traceability to the original CSV.
REFERENCES = [
    {
        "formula": "Ag2SnSe3",
        "old_mp_id": "mp-1096812",
        "current_mp_id": "mp-aaackknc",
    },
    {
        "formula": "Ag8SnSe6",
        "old_mp_id": "mp-17984",
        "current_mp_id": "mp-aaaabaps",
    },
    {
        "formula": "AgSnSe2",
        "old_mp_id": "mp-1229011",
        "current_mp_id": "mp-aaacrybr",
    },
]

# StructureMatcher tolerances: fractional lattice-length tolerance,
# site tolerance in Angstrom, and lattice-angle tolerance in degrees.
TOLERANCES = {
    "strict":   (0.10, 0.20, 3.0),
    "standard": (0.20, 0.30, 5.0),
    "loose":    (0.30, 0.50, 10.0),
}


def find_cif(directory: Path, stem: str) -> Path | None:
    p = directory / f"{stem}.cif"
    return p if p.exists() else None


def load_structure(path: Path) -> Structure:
    if not path.exists():
        raise FileNotFoundError(path)
    return Structure.from_file(str(path))


def retrieve_reference_cif(ref: dict, api_key: str | None) -> Path:
    """Use archived MP CIF first; otherwise fetch the exact current MP entry."""
    REF_DIR.mkdir(parents=True, exist_ok=True)

    # The run ZIP already contains these exact raw MP CIFs in substitution_sources.
    archived = find_cif(SOURCE_CIF_DIR, ref["current_mp_id"])
    if archived:
        dest = REF_DIR / f'{ref["formula"]}_{ref["current_mp_id"]}_MP.cif'
        if not dest.exists():
            dest.write_bytes(archived.read_bytes())
        return dest

    # Some installations may instead have the source CIF in the root CIF folder.
    for folder in (HERE / "cifs", ROOT / "cifs", HERE):
        archived = find_cif(folder, ref["current_mp_id"])
        if archived:
            dest = REF_DIR / f'{ref["formula"]}_{ref["current_mp_id"]}_MP.cif'
            dest.write_bytes(archived.read_bytes())
            return dest

    if MPRester is None:
        raise RuntimeError(
            f"Missing {ref['current_mp_id']} CIF and mp-api is unavailable. "
            "Install mp-api or copy the exact MP CIF into substitution_sources/."
        )
    if not api_key:
        raise RuntimeError(
            f"Missing {ref['current_mp_id']} CIF. Set MP_API_KEY to retrieve it."
        )

    print(f"Retrieving {ref['formula']} ({ref['current_mp_id']}) from Materials Project...")
    with MPRester(api_key=api_key) as mpr:
        structure = mpr.get_structure_by_material_id(ref["current_mp_id"])
    if isinstance(structure, list):
        if len(structure) != 1:
            raise RuntimeError(
                f"Expected one final structure for {ref['current_mp_id']}, got {len(structure)}"
            )
        structure = structure[0]
    dest = REF_DIR / f'{ref["formula"]}_{ref["current_mp_id"]}_MP.cif'
    CifWriter(structure).write_file(str(dest))
    return dest


def canonical_reduced_formula(structure: Structure) -> str:
    return structure.composition.reduced_composition.reduced_formula


def same_composition(a: Structure, b: Structure) -> bool:
    # Compare exact reduced elemental compositions, independent of formula ordering.
    ca = a.composition.reduced_composition
    cb = b.composition.reduced_composition
    return ca == cb


def build_matcher(tol: tuple[float, float, float]) -> StructureMatcher:
    ltol, stol, angle_tol = tol
    return StructureMatcher(
        ltol=ltol,
        stol=stol,
        angle_tol=angle_tol,
        primitive_cell=True,
        scale=True,
        attempt_supercell=True,
        comparator=SpeciesComparator(),
    )


def compare_pair(candidate: Structure, reference: Structure, tol: tuple[float, float, float]):
    if not same_composition(candidate, reference):
        return False, None, None
    matcher = build_matcher(tol)
    try:
        matched = matcher.fit(candidate, reference)
        if not matched:
            return False, None, None
        rms_info = matcher.get_rms_dist(candidate, reference)
        if rms_info is None:
            return True, None, None
        return True, float(rms_info[0]), float(rms_info[1])
    except Exception as exc:
        warnings.warn(f"StructureMatcher failed: {exc}")
        return False, None, None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    if not CANDIDATE_TABLE.exists():
        raise FileNotFoundError(f"Missing {CANDIDATE_TABLE}")
    candidates = pd.read_csv(CANDIDATE_TABLE)
    if candidates.empty:
        raise RuntimeError("Candidate table is empty.")

    # Keep all generated structures, including repeated compositions from
    # different parents. Do not deduplicate: each parent pathway is evaluated.
    api_key = os.environ.get("MP_API_KEY")

    reference_records = []
    reference_structures = {}
    for ref in REFERENCES:
        raw_path = retrieve_reference_cif(ref, api_key)
        raw_structure = load_structure(raw_path)
        expected = Composition(ref["formula"]).reduced_composition
        actual = raw_structure.composition.reduced_composition
        if actual != expected:
            raise ValueError(
                f"Reference ID/formula mismatch for {ref['formula']}: "
                f"{ref['current_mp_id']} CIF has {raw_structure.composition.reduced_formula}"
            )

        # CHGNet-relaxed reference competitor CIFs were generated in the original
        # experiment with the same CHGNet workflow as the candidates.
        relaxed_ref_path = find_cif(
            RELAXED_CIF_DIR, f'MP_competitors_{ref["current_mp_id"]}'
        )
        relaxed_ref_structure = None
        if relaxed_ref_path:
            relaxed_ref_structure = load_structure(relaxed_ref_path)
            if not same_composition(relaxed_ref_structure, raw_structure):
                warnings.warn(
                    f"Relaxed reference composition changed for {ref['formula']}; "
                    "excluding it from like-for-like comparisons."
                )
                relaxed_ref_structure = None

        reference_structures[ref["formula"]] = {
            "raw": raw_structure,
            "raw_path": raw_path,
            "relaxed": relaxed_ref_structure,
            "relaxed_path": relaxed_ref_path if relaxed_ref_structure else None,
        }
        reference_records.append({
            "formula": ref["formula"],
            "old_mp_id": ref["old_mp_id"],
            "current_mp_id": ref["current_mp_id"],
            "raw_reference_cif": str(raw_path),
            "raw_reference_n_sites": len(raw_structure),
            "raw_reference_formula": raw_structure.composition.reduced_formula,
            "chgnet_relaxed_reference_cif": (
                str(relaxed_ref_path) if relaxed_ref_structure else ""
            ),
            "has_chgnet_relaxed_reference": relaxed_ref_structure is not None,
        })

    pd.DataFrame(reference_records).to_csv(
        OUT_DIR / "reference_manifest.csv", index=False
    )

    rows = []
    for _, row in candidates.iterrows():
        candidate_id = str(row.get("candidate_id", row.get("id", "")))
        formula = str(row.get("candidate_formula", ""))
        raw_name = Path(str(row.get("cif_path", ""))).name
        relaxed_name = Path(str(row.get("relaxed_cif", ""))).name

        raw_path = RAW_CANDIDATE_DIR / raw_name if raw_name else None
        relaxed_path = RELAXED_CANDIDATE_DIR / relaxed_name if relaxed_name else None

        structures_to_test = []
        if raw_path and raw_path.exists():
            structures_to_test.append(("as_generated", raw_path, load_structure(raw_path)))
        if relaxed_path and relaxed_path.exists():
            structures_to_test.append(("chgnet_relaxed", relaxed_path, load_structure(relaxed_path)))

        if not structures_to_test:
            print(f"WARNING: no CIF found for {candidate_id}; skipping")
            continue

        for structure_stage, candidate_path, candidate_structure in structures_to_test:
            for ref in REFERENCES:
                ref_formula = ref["formula"]
                ref_data = reference_structures[ref_formula]
                for reference_stage in ("raw_MP", "chgnet_relaxed_MP"):
                    ref_structure = (
                        ref_data["raw"] if reference_stage == "raw_MP"
                        else ref_data["relaxed"]
                    )
                    if ref_structure is None:
                        continue

                    for tol_name, tol in TOLERANCES.items():
                        matched, rms, max_rms = compare_pair(
                            candidate_structure, ref_structure, tol
                        )
                        rows.append({
                            "candidate_id": candidate_id,
                            "candidate_formula_csv": formula,
                            "candidate_formula_from_cif": candidate_structure.composition.reduced_formula,
                            "source_system": row.get("source_system", ""),
                            "source_material_id": row.get("source_material_id", ""),
                            "source_formula": row.get("source_formula", ""),
                            "substitution": row.get("substitution", ""),
                            "candidate_stage": structure_stage,
                            "candidate_cif": str(candidate_path),
                            "reference_formula": ref_formula,
                            "reference_mp_id": ref["current_mp_id"],
                            "reference_stage": reference_stage,
                            "tolerance": tol_name,
                            "ltol": tol[0],
                            "stol_angstrom": tol[1],
                            "angle_tol_deg": tol[2],
                            "same_reduced_composition": same_composition(
                                candidate_structure, ref_structure
                            ),
                            "structure_match": bool(matched),
                            "rms_distance": rms,
                            "max_rms_distance": max_rms,
                            "candidate_n_sites": len(candidate_structure),
                            "reference_n_sites": len(ref_structure),
                        })

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "all_candidate_reference_matches.csv", index=False)

    if results.empty:
        raise RuntimeError("No candidate/reference comparisons were performed.")

    # One row per candidate and reference at standard tolerance, prioritizing
    # the CHGNet-relaxed vs CHGNet-relaxed comparison.
    standard = results[results["tolerance"] == "standard"].copy()
    preferred = standard[
        (standard["candidate_stage"] == "chgnet_relaxed") &
        (standard["reference_stage"] == "chgnet_relaxed_MP")
    ].copy()
    fallback = standard[
        (standard["candidate_stage"] == "chgnet_relaxed") &
        (standard["reference_stage"] == "raw_MP")
    ].copy()

    preferred_keys = set(zip(preferred["candidate_id"], preferred["reference_formula"]))
    fallback = fallback[
        ~fallback.apply(
            lambda r: (r["candidate_id"], r["reference_formula"]) in preferred_keys,
            axis=1,
        )
    ]
    summary = pd.concat([preferred, fallback], ignore_index=True)
    summary = summary.sort_values(
        ["reference_formula", "structure_match", "rms_distance"],
        ascending=[True, False, True],
        na_position="last",
    )
    summary.to_csv(OUT_DIR / "standard_tolerance_rediscovery_summary.csv", index=False)

    # Compact best match per candidate/reference across all stages, retaining
    # the stage labels so the best score is interpretable.
    matched_only = results[
        (results["tolerance"] == "standard") & results["structure_match"]
    ].copy()
    if not matched_only.empty:
        matched_only = matched_only.sort_values(
            ["candidate_id", "reference_formula", "candidate_stage", "reference_stage"]
        )
    matched_only.to_csv(OUT_DIR / "all_standard_tolerance_matches_only.csv", index=False)

    # Candidate-level summary for the three known references.
    candidate_summary = []
    for candidate_id, group in results[results["tolerance"] == "standard"].groupby("candidate_id"):
        candidate_summary.append({
            "candidate_id": candidate_id,
            "candidate_formula": group["candidate_formula_csv"].iloc[0],
            "substitution": group["substitution"].iloc[0],
            "n_reference_pairs_tested": len(group),
            "any_standard_structural_match": bool(group["structure_match"].any()),
            "matched_reference_formulas": ";".join(
                sorted(group.loc[group["structure_match"], "reference_formula"].unique())
            ),
            "matched_composition_reference_formulas": ";".join(
                sorted(group.loc[group["same_reduced_composition"], "reference_formula"].unique())
            ),
        })
    pd.DataFrame(candidate_summary).to_csv(
        OUT_DIR / "candidate_structural_rediscovery_summary.csv", index=False
    )

    print("\nStructural rediscovery analysis complete.")
    print(f"Candidates in input table: {len(candidates)}")
    print(f"Candidate/reference comparisons: {len(results)}")
    n_standard_matches = int(
        results.loc[
            results["tolerance"] == "standard",
            "structure_match"
        ].sum()
    )
    print(f"Standard-tolerance structural matches: {n_standard_matches}")
    print(f"Output directory: {OUT_DIR}")
    print("\nCandidate summary:")
    print(pd.DataFrame(candidate_summary).to_string(index=False))


if __name__ == "__main__":
    main()
