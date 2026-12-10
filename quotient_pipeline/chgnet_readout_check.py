#!/usr/bin/env python3
"""
CHGNet readout, supercell-scaling, description-equivariance, and embedding-map
diagnostics.

Run from the folder containing quotient_encoder.py, for example:

python chgnet_readout_check.py \
    --cif-dir Ag_Sn_Se_Analysis/Discovery_Experiments/substitution_sources \
    --out chgnet_readout_check

Use --only-mp to restrict the input to files named mp-*.cif.

The script:
  1. Tests whether crystal_fea matches the sum or mean of atom_fea.
  2. Tests the feature-norm ratio for a 2x1x1 supercell.
  3. Measures representation-change defects for three readouts.
  4. Produces raw/normalized embedding maps and cell-size correlations.
  5. Logs failures rather than terminating the complete run.
  6. Reports periodic nearest-neighbor diagnostics for each input structure.

No structure is modified to force CHGNet to accept it. Invalid base structures
are excluded from CHGNet feature analyses but retained in the input manifest
and failure report. A failed supercell or transformed structure only removes
that particular comparison, not the original structure.
"""

from __future__ import annotations

import argparse
import json
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quotient_encoder import DESCRIPTION_CHANGES, describe


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def to_numpy(value: Any) -> np.ndarray:
    """Convert numpy-like or torch-like output to a CPU numpy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def safe_float(value: Any) -> float:
    """Convert a scalar to a JSON/CSV-friendly Python float."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a))
    if denom < 1e-12:
        return float("nan")
    return float(np.linalg.norm(a - b) / denom)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(a.ravel(), b.ravel()) / denom)


def record_failure(
    failures: list[dict[str, Any]],
    structure_id: str,
    stage: str,
    exc: BaseException,
    formula: str | None = None,
    n_atoms: int | None = None,
) -> None:
    failures.append({
        "structure": structure_id,
        "stage": stage,
        "formula": formula,
        "n_atoms": n_atoms,
        "exception_type": type(exc).__name__,
        "reason": str(exc),
    })


# ---------------------------------------------------------------------------
# CHGNet feature extraction
# ---------------------------------------------------------------------------

def chgnet_features(model: Any, structure: Any) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (crystal_fea, atom_fea).

    Raises exceptions to the caller so the caller can record the failed
    structure/stage without silently treating invalid features as valid.
    """
    out = model.predict_structure(
        structure,
        task="e",
        return_atom_feas=True,
        return_crystal_feas=True,
    )

    if not isinstance(out, dict):
        raise TypeError(
            "Expected CHGNet predict_structure(..., return_*_feas=True) "
            f"to return a dictionary; received {type(out).__name__}."
        )

    if "crystal_fea" not in out or "atom_fea" not in out:
        raise KeyError(
            "CHGNet output is missing 'crystal_fea' and/or 'atom_fea'. "
            f"Available keys: {list(out.keys())}"
        )

    crystal_fea = to_numpy(out["crystal_fea"]).astype(np.float64).ravel()
    atom_fea = to_numpy(out["atom_fea"]).astype(np.float64)

    # Some versions may return a leading batch dimension.
    if atom_fea.ndim == 3 and atom_fea.shape[0] == 1:
        atom_fea = atom_fea[0]
    if atom_fea.ndim == 1:
        atom_fea = atom_fea.reshape(1, -1)

    if atom_fea.ndim != 2:
        raise ValueError(f"Unexpected atom_fea shape: {atom_fea.shape}")

    if not np.all(np.isfinite(crystal_fea)):
        raise ValueError("crystal_fea contains NaN or infinite values.")
    if not np.all(np.isfinite(atom_fea)):
        raise ValueError("atom_fea contains NaN or infinite values.")

    if atom_fea.shape[0] != len(structure):
        raise ValueError(
            "Atom-feature count does not match structure atom count: "
            f"{atom_fea.shape[0]} vs {len(structure)}."
        )

    if atom_fea.shape[1] != crystal_fea.shape[0]:
        raise ValueError(
            "Atom/crystal feature dimensions differ: "
            f"{atom_fea.shape[1]} vs {crystal_fea.shape[0]}."
        )

    return crystal_fea, atom_fea


# ---------------------------------------------------------------------------
# Structure diagnostics
# ---------------------------------------------------------------------------

def periodic_neighbor_diagnostics(structure: Any, cutoff: float = 6.0) -> dict[str, Any]:
    """
    Count periodic neighbors within cutoff for every site and report the
    minimum periodic neighbor distance.

    This is a diagnostic approximation of the graph-isolation condition;
    CHGNet's graph converter remains the definitive pass/fail check.
    """
    counts: list[int] = []
    nearest: list[float] = []

    for site in structure:
        neighbors = structure.get_neighbors(site, cutoff)
        distances = [float(nn.nn_distance) for nn in neighbors]
        counts.append(len(distances))
        nearest.append(min(distances) if distances else float("nan"))

    isolated = [i for i, count in enumerate(counts) if count == 0]
    finite_nearest = [d for d in nearest if np.isfinite(d)]

    return {
        "diagnostic_cutoff_angstrom": float(cutoff),
        "n_atoms": int(len(structure)),
        "n_isolated_by_pymatgen_diagnostic": int(len(isolated)),
        "isolated_site_indices": ",".join(map(str, isolated)),
        "minimum_periodic_neighbor_distance_angstrom": (
            min(finite_nearest) if finite_nearest else float("nan")
        ),
        "median_nearest_neighbor_distance_angstrom": (
            float(np.median(finite_nearest)) if finite_nearest else float("nan")
        ),
    }


# ---------------------------------------------------------------------------
# Readout definitions and embedding helpers
# ---------------------------------------------------------------------------

def make_readouts(
    crystal_fea: np.ndarray,
    atom_fea: np.ndarray,
    n_atoms: int,
) -> dict[str, np.ndarray]:
    return {
        "raw crystal_fea": crystal_fea,
        "crystal_fea / n_atoms": crystal_fea / max(int(n_atoms), 1),
        "mean of atom features": atom_fea.mean(axis=0),
    }


def reduce_to_2d(X: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    """Use UMAP when available; otherwise use PCA."""
    n_samples = X.shape[0]
    if n_samples < 2:
        raise ValueError("At least two structures are required for a 2D map.")

    try:
        import umap

        n_neighbors = min(15, max(2, n_samples - 1))
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=0.1,
            random_state=seed,
        )
        return reducer.fit_transform(X), "UMAP"
    except ImportError:
        from sklearn.decomposition import PCA

        return PCA(n_components=2).fit_transform(X), "PCA (install umap-learn for UMAP)"


def spearman_value(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = spearmanr(x, y)
    return safe_float(result.statistic if hasattr(result, "statistic") else result[0])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--cif-dir", required=True, help="Directory containing CIF files.")
    parser.add_argument("--out", default="chgnet_readout_check", help="Output directory.")
    parser.add_argument(
        "--only-mp",
        action="store_true",
        help="Use only files named mp-*.cif.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--neighbor-cutoff",
        type=float,
        default=6.0,
        help="Cutoff in angstroms for the periodic-neighbor diagnostic.",
    )
    args = parser.parse_args()

    from chgnet.model import CHGNet
    from pymatgen.core import Structure

    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    cif_dir = Path(args.cif_dir).expanduser()
    if not cif_dir.is_dir():
        raise SystemExit(f"CIF directory does not exist: {cif_dir}")

    files = sorted(cif_dir.glob("*.cif"))
    if args.only_mp:
        files = [f for f in files if f.name.startswith("mp-")]

    if not files:
        raise SystemExit(f"No CIF files found in {cif_dir}")

    failures: list[dict[str, Any]] = []
    input_rows: list[dict[str, Any]] = []
    structures: dict[str, Any] = {}

    print(f"Found {len(files)} CIF files in {cif_dir}")

    # Load all structures and preserve a manifest, including failed parses.
    for cif_path in files:
        structure_id = cif_path.stem
        try:
            structure = Structure.from_file(cif_path)
            structures[structure_id] = structure

            diag = periodic_neighbor_diagnostics(
                structure,
                cutoff=args.neighbor_cutoff,
            )
            input_rows.append({
                "structure": structure_id,
                "filename": str(cif_path),
                "formula": structure.composition.reduced_formula,
                "n_atoms": len(structure),
                "parse_status": "ok",
                **diag,
            })
        except Exception as exc:
            record_failure(
                failures,
                structure_id,
                "cif_parse_or_structure_diagnostics",
                exc,
            )
            input_rows.append({
                "structure": structure_id,
                "filename": str(cif_path),
                "formula": None,
                "n_atoms": None,
                "parse_status": "failed",
                "diagnostic_cutoff_angstrom": args.neighbor_cutoff,
            })
            print(f"[CIF FAILED] {structure_id}: {exc}")

    pd.DataFrame(input_rows).to_csv(
        out_dir / "input_structure_manifest.csv",
        index=False,
    )

    if not structures:
        pd.DataFrame(failures).to_csv(out_dir / "failures.csv", index=False)
        raise SystemExit("No structures could be loaded from the CIF directory.")

    print(f"Successfully parsed {len(structures)} structures")
    print("Loading CHGNet...")
    model = CHGNet.load()
    rng = np.random.default_rng(args.seed)

    # Base feature extraction. Cache results so the original structure is
    # evaluated only once.
    base: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    base_readouts: dict[str, dict[str, np.ndarray]] = {}

    for structure_id, structure in structures.items():
        try:
            cf, af = chgnet_features(model, structure)
            n_atoms = len(structure)
            base[structure_id] = (cf, af, n_atoms)
            base_readouts[structure_id] = make_readouts(cf, af, n_atoms)
        except Exception as exc:
            record_failure(
                failures,
                structure_id,
                "base_feature_extraction",
                exc,
                formula=structure.composition.reduced_formula,
                n_atoms=len(structure),
            )
            print(f"[BASE FEATURE FAILED] {structure_id}: {exc}")

    valid_ids = list(base.keys())
    print(f"\nCHGNet-valid base structures: {len(valid_ids)} / {len(structures)}")

    if len(valid_ids) < 3:
        pd.DataFrame(failures).to_csv(out_dir / "failures.csv", index=False)
        raise SystemExit(
            "Fewer than three valid base structures; cannot perform the "
            "requested embedding analysis."
        )

    pd.DataFrame([
        {
            "structure": structure_id,
            "formula": structures[structure_id].composition.reduced_formula,
            "n_atoms": base[structure_id][2],
            "feature_dimension": base[structure_id][0].shape[0],
            "atom_feature_rows": base[structure_id][1].shape[0],
        }
        for structure_id in valid_ids
    ]).to_csv(out_dir / "chgnet_valid_feature_manifest.csv", index=False)

    # -----------------------------------------------------------------------
    # 1-2. Pooling identity and supercell scaling
    # -----------------------------------------------------------------------
    print("\n[1-2] Testing pooling identity and supercell scaling...")
    pooling_rows: list[dict[str, Any]] = []

    for structure_id in valid_ids:
        structure = structures[structure_id]
        cf, af, n_atoms = base[structure_id]

        row: dict[str, Any] = {
            "structure": structure_id,
            "formula": structure.composition.reduced_formula,
            "n_atoms": n_atoms,
            "feature_dimension": len(cf),
            "rel_err_vs_sum_of_atom_fea": relative_error(cf, af.sum(axis=0)),
            "rel_err_vs_mean_of_atom_fea": relative_error(cf, af.mean(axis=0)),
            "supercell_status": "not_run",
            "norm_ratio_supercell_over_cell": float("nan"),
            "cosine_supercell_vs_cell": float("nan"),
        }

        try:
            supercell = structure.copy()
            supercell.make_supercell([2, 1, 1])
            cf2, _ = chgnet_features(model, supercell)

            row["supercell_status"] = "ok"
            row["supercell_n_atoms"] = len(supercell)
            row["norm_ratio_supercell_over_cell"] = (
                float(np.linalg.norm(cf2) / max(np.linalg.norm(cf), 1e-12))
            )
            row["cosine_supercell_vs_cell"] = cosine_similarity(cf2, cf)
        except Exception as exc:
            row["supercell_status"] = "failed"
            row["supercell_error"] = str(exc)
            record_failure(
                failures,
                structure_id,
                "2x1x1_supercell_feature_extraction",
                exc,
                formula=structure.composition.reduced_formula,
                n_atoms=2 * n_atoms,
            )
            print(f"[SUPERCELL FAILED] {structure_id}: {exc}")

        pooling_rows.append(row)

    pooling = pd.DataFrame(pooling_rows)
    pooling.to_csv(out_dir / "pooling_identity.csv", index=False)

    pooling_columns = [
        "rel_err_vs_sum_of_atom_fea",
        "rel_err_vs_mean_of_atom_fea",
        "norm_ratio_supercell_over_cell",
        "cosine_supercell_vs_cell",
    ]
    print("\nMedian pooling/supercell statistics:")
    print(pooling[pooling_columns].median(numeric_only=True).to_string())

    # -----------------------------------------------------------------------
    # 3. Description-change equivariance defects
    # -----------------------------------------------------------------------
    print("\n[3] Testing description changes...")
    change_names = [str(change) for change in DESCRIPTION_CHANGES]

    # Cache transformed feature outputs. Each failure is local to that
    # structure/change pair.
    changed: dict[str, dict[str, tuple[np.ndarray, np.ndarray] | None]] = {
        structure_id: {} for structure_id in valid_ids
    }

    for structure_id in valid_ids:
        structure = structures[structure_id]

        for change, change_name in zip(DESCRIPTION_CHANGES, change_names):
            try:
                changed_structure = describe(structure, change, rng)
                cf_changed, af_changed = chgnet_features(model, changed_structure)
                changed[structure_id][change_name] = (cf_changed, af_changed)
            except Exception as exc:
                changed[structure_id][change_name] = None
                record_failure(
                    failures,
                    structure_id,
                    f"description_change:{change_name}",
                    exc,
                    formula=structure.composition.reduced_formula,
                    n_atoms=len(structure),
                )
                print(
                    f"[TRANSFORM FAILED] {structure_id} / {change_name}: {exc}"
                )

    defect_rows: list[dict[str, Any]] = []
    defect_values: dict[str, dict[str, float]] = {}

    for readout_name in (
        "raw crystal_fea",
        "crystal_fea / n_atoms",
        "mean of atom features",
    ):
        defect_values[readout_name] = {}

        for change_name in change_names:
            squared_differences: list[float] = []
            baseline_squared_deviations: list[float] = []
            common_ids: list[str] = []

            for structure_id in valid_ids:
                transformed = changed[structure_id].get(change_name)
                if transformed is None:
                    continue

                cf_changed, af_changed = transformed
                n_atoms = base[structure_id][2]

                try:
                    transformed_readouts = make_readouts(
                        cf_changed,
                        af_changed,
                        n_atoms,
                    )
                    z0 = base_readouts[structure_id][readout_name]
                    zc = transformed_readouts[readout_name]

                    if z0.shape != zc.shape:
                        raise ValueError(
                            f"Feature shape changed from {z0.shape} to {zc.shape}"
                        )

                    squared_differences.append(
                        float(np.sum((zc - z0) ** 2))
                    )
                    common_ids.append(structure_id)
                except Exception as exc:
                    record_failure(
                        failures,
                        structure_id,
                        f"defect_calculation:{change_name}:{readout_name}",
                        exc,
                        formula=structures[structure_id].composition.reduced_formula,
                        n_atoms=n_atoms,
                    )

            # The normalization variance is computed on exactly the same
            # base structures used for this change/readout comparison.
            if common_ids:
                Z0_common = np.stack([
                    base_readouts[sid][readout_name]
                    for sid in common_ids
                ])
                baseline_mean = Z0_common.mean(axis=0)
                variance = float(
                    np.mean(np.sum((Z0_common - baseline_mean) ** 2, axis=1))
                )
                numerator = float(np.mean(squared_differences))
                defect_value = (
                    numerator / variance if variance > 1e-12 else float("nan")
                )
            else:
                variance = float("nan")
                defect_value = float("nan")

            defect_values[readout_name][change_name] = defect_value
            defect_rows.append({
                "readout": readout_name,
                "change": change_name,
                "defect": defect_value,
                "n_base_valid": len(valid_ids),
                "n_common_successful": len(common_ids),
                "n_failed_or_excluded": len(valid_ids) - len(common_ids),
                "baseline_variance": variance,
            })

    defect_long = pd.DataFrame(defect_rows)
    defect_long.to_csv(out_dir / "defect_by_readout_long.csv", index=False)

    if not defect_long.empty:
        defect_wide = defect_long.pivot(
            index="change",
            columns="readout",
            values="defect",
        )
        # Keep the order declared by quotient_encoder.py.
        defect_wide = defect_wide.reindex(change_names)
        defect_wide.to_csv(out_dir / "defect_by_readout.csv")

        print("\nEquivariance defect by readout:")
        print(defect_wide.to_string(float_format=lambda value: f"{value:.2e}"))

    # -----------------------------------------------------------------------
    # 4. Embedding maps and correlation with unit-cell size
    # -----------------------------------------------------------------------
    print("\n[4] Computing embedding maps...")
    n_atoms = np.asarray([base[sid][2] for sid in valid_ids], dtype=int)

    readout_names = (
        "raw crystal_fea",
        "crystal_fea / n_atoms",
        "mean of atom features",
    )

    maps: dict[str, np.ndarray] = {}
    correlations: list[dict[str, Any]] = []
    map_method: str | None = None

    for readout_name in readout_names:
        X = np.stack([
            base_readouts[sid][readout_name]
            for sid in valid_ids
        ])

        # Feature-wise standardization, matching the original analysis.
        X_standardized = (
            (X - X.mean(axis=0))
            / (X.std(axis=0) + 1e-12)
        )

        try:
            Y, method = reduce_to_2d(X_standardized, args.seed)
            maps[readout_name] = Y
            map_method = method

            correlations.append({
                "readout": readout_name,
                "rho_axis1_vs_n_atoms": spearman_value(Y[:, 0], n_atoms),
                "rho_axis2_vs_n_atoms": spearman_value(Y[:, 1], n_atoms),
                "rho_norm_vs_n_atoms": spearman_value(
                    np.linalg.norm(X, axis=1),
                    n_atoms,
                ),
                "n_structures": len(valid_ids),
                "method": method,
            })
        except Exception as exc:
            record_failure(
                failures,
                "__all__",
                f"embedding_map:{readout_name}",
                exc,
            )
            print(f"[MAP FAILED] {readout_name}: {exc}")

    corr = pd.DataFrame(correlations)
    corr.to_csv(out_dir / "map_vs_cell_size.csv", index=False)

    if not corr.empty:
        print(f"\n{map_method}: Spearman correlation with atoms per cell")
        print(corr.to_string(index=False, float_format=lambda value: f"{value:+.2f}"))

    # Plot all maps that were successfully generated.
    if maps:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_maps = len(maps)
        fig, axes = plt.subplots(
            1,
            n_maps,
            figsize=(5 * n_maps, 4.5),
            squeeze=False,
        )
        axes = axes.ravel()
        scatter = None

        for ax, (readout_name, coordinates) in zip(axes, maps.items()):
            scatter = ax.scatter(
                coordinates[:, 0],
                coordinates[:, 1],
                c=np.log2(n_atoms),
                cmap="viridis",
                s=38,
                edgecolor="k",
                linewidth=0.3,
            )
            ax.set_title(readout_name)
            ax.set_xticks([])
            ax.set_yticks([])

        if scatter is not None:
            fig.colorbar(
                scatter,
                ax=list(axes),
                label="log2 atoms per cell",
                shrink=0.8,
            )

        fig.suptitle(
            f"CHGNet embedding maps ({map_method or 'available reducer'}), "
            "coloured by cell size"
        )
        fig.savefig(
            out_dir / "maps_by_readout.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)

    # Save coordinates with structure IDs so maps can be inspected/replotted.
    for readout_name, coordinates in maps.items():
        safe_name = (
            readout_name.lower()
            .replace(" ", "_")
            .replace("/", "_")
        )
        map_df = pd.DataFrame({
            "structure": valid_ids,
            "formula": [
                structures[sid].composition.reduced_formula
                for sid in valid_ids
            ],
            "n_atoms": n_atoms,
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
        })
        map_df.to_csv(out_dir / f"map_coordinates_{safe_name}.csv", index=False)

    # -----------------------------------------------------------------------
    # Final reports and summary
    # -----------------------------------------------------------------------
    failures_df = pd.DataFrame(failures)
    failures_df.to_csv(out_dir / "failures.csv", index=False)

    supercell_rows = pooling[
        pooling["supercell_status"] == "ok"
    ]
    successful_transform_counts = {
        change_name: int(sum(
            changed[sid].get(change_name) is not None
            for sid in valid_ids
        ))
        for change_name in change_names
    }

    sum_median = safe_float(
        pooling["rel_err_vs_sum_of_atom_fea"].median()
    )
    mean_median = safe_float(
        pooling["rel_err_vs_mean_of_atom_fea"].median()
    )

    if np.isfinite(sum_median) and sum_median < 1e-4:
        pooling_verdict = "SUM pooling"
    elif np.isfinite(mean_median) and mean_median < 1e-4:
        pooling_verdict = "MEAN pooling"
    else:
        pooling_verdict = (
            "neither a plain sum nor a mean of the returned atom features"
        )

    supercell_change_name = next(
        (name for name in change_names if name.lower() == "supercell"),
        None,
    )

    summary = {
        "input_cif_count": len(files),
        "parsed_structure_count": len(structures),
        "chgnet_valid_base_structure_count": len(valid_ids),
        "base_feature_failure_count": len(structures) - len(valid_ids),
        "failure_record_count": len(failures),
        "chgnet_crystal_feature_pooling_verdict": pooling_verdict,
        "median_rel_err_vs_sum_atom_features": sum_median,
        "median_rel_err_vs_mean_atom_features": mean_median,
        "successful_supercell_count": int(len(supercell_rows)),
        "median_norm_ratio_supercell_over_cell": safe_float(
            supercell_rows["norm_ratio_supercell_over_cell"].median()
        ) if len(supercell_rows) else float("nan"),
        "median_cosine_supercell_vs_cell": safe_float(
            supercell_rows["cosine_supercell_vs_cell"].median()
        ) if len(supercell_rows) else float("nan"),
        "description_changes": change_names,
        "successful_transformed_structure_counts": successful_transform_counts,
        "defect_supercell": (
            defect_values.get("raw crystal_fea", {}).get(supercell_change_name)
            if supercell_change_name is not None
            else None
        ),
        "map_correlations": corr.to_dict(orient="records"),
        "seed": args.seed,
        "neighbor_diagnostic_cutoff_angstrom": args.neighbor_cutoff,
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )

    print("\n" + "=" * 72)
    print("CHGNet readout check complete")
    print("=" * 72)
    print(f"Input CIFs:                    {len(files)}")
    print(f"Parsed structures:             {len(structures)}")
    print(f"CHGNet-valid base structures:  {len(valid_ids)}")
    print(f"Failure records:               {len(failures)}")
    print(f"Crystal feature pooling:       {pooling_verdict}")
    print(f"Successful supercell tests:    {len(supercell_rows)}")
    print(f"Output directory:              {out_dir.resolve()}")
    print("\nMain outputs:")
    for filename in (
        "input_structure_manifest.csv",
        "chgnet_valid_feature_manifest.csv",
        "pooling_identity.csv",
        "defect_by_readout.csv",
        "defect_by_readout_long.csv",
        "map_vs_cell_size.csv",
        "maps_by_readout.png",
        "failures.csv",
        "summary.json",
    ):
        path = out_dir / filename
        if path.exists():
            print(f"  {filename}")

    if failures:
        print(
            "\nWARNING: Some structures or transformations failed. "
            "Inspect failures.csv and the per-comparison sample counts "
            "before comparing results."
        )


if __name__ == "__main__":
    main()
