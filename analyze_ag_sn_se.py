#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ag-Sn-Se Materials Space Analysis

Downloads materials from Materials Project:
    Ag
    Sn
    Se
    Ag-Sn
    Ag-Se
    Sn-Se
    Ag-Sn-Se

Generates:
    1. Complete materials CSV
    2. Ternary composition diagram
    3. UMAP structural/compositional embedding
    4. UMAP colored by energy above hull
    5. UMAP colored by band gap
    6. Crystal structure CIF files

The UMAP uses composition and geometric structural descriptors.
It does NOT use energy above hull or band gap as embedding inputs.
"""

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mp_api.client import MPRester
from pymatgen.io.cif import CifWriter
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import umap

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

API_KEY = os.environ.get("MP_API_KEY")

OUTPUT_DIR = Path("Ag_Sn_Se_Analysis")
CIF_DIR = OUTPUT_DIR / "structures"
PLOT_DIR = OUTPUT_DIR / "plots"

OUTPUT_DIR.mkdir(exist_ok=True)
CIF_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)

CHEMICAL_SYSTEMS = [
    "Ag",
    "Sn",
    "Se",
    "Ag-Sn",
    "Ag-Se",
    "Sn-Se",
    "Ag-Sn-Se",
]

ELEMENTS = ["Ag", "Sn", "Se"]

UMAP_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_RANDOM_STATE = 42


# ============================================================
# HELPERS
# ============================================================

def safe_float(value):
    """Convert a value to float, returning NaN if unavailable."""
    try:
        if value is None:
            return np.nan
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def safe_filename(value):
    """Generate a safe filename."""
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", str(value))


def get_symmetry_number(doc):
    """Extract space group number from Materials Project summary."""
    symmetry = getattr(doc, "symmetry", None)

    if symmetry is None:
        return np.nan

    if isinstance(symmetry, dict):
        return safe_float(symmetry.get("number"))

    return safe_float(getattr(symmetry, "number", None))


# ============================================================
# DOWNLOAD MATERIALS
# ============================================================

def download_materials():

    if not API_KEY:
        raise ValueError(
            "Set your Materials Project API key first:\n"
            "export MP_API_KEY='YOUR_API_KEY'"
        )

    records = {}
    structures = {}

    fields = [
        "material_id",
        "formula_pretty",
        "composition",
        "elements",
        "nelements",
        "energy_above_hull",
        "formation_energy_per_atom",
        "band_gap",
        "is_stable",
        "symmetry",
        "structure",
    ]

    with MPRester(API_KEY) as mpr:

        for chemsys in CHEMICAL_SYSTEMS:

            print(f"\nDownloading {chemsys} ...")

            docs = mpr.materials.summary.search(
                chemsys=chemsys,
                fields=fields,
                all_fields=False,
                chunk_size=1000,
            )

            print(f"Retrieved {len(docs)} entries")

            for doc in docs:

                mid = str(doc.material_id)

                # Avoid duplicate records.
                if mid in records:
                    continue

                structure = getattr(doc, "structure", None)

                if structure is None:
                    continue

                composition = structure.composition

                fractions = {
                    el: composition.get_atomic_fraction(el)
                    for el in ELEMENTS
                }

                volume = structure.volume
                nsites = len(structure)
                lattice = structure.lattice

                # Geometric structural descriptors.
                a, b, c = lattice.abc
                alpha, beta, gamma = lattice.angles

                record = {
                    "material_id": mid,
                    "formula": str(doc.formula_pretty),
                    "chemical_system": chemsys,
                    "elements": "-".join(
                        sorted(str(e) for e in doc.elements)
                    ),
                    "nelements": int(doc.nelements),

                    # Composition.
                    "Ag_fraction": fractions["Ag"],
                    "Sn_fraction": fractions["Sn"],
                    "Se_fraction": fractions["Se"],

                    # Thermodynamic/electronic properties.
                    "energy_above_hull": safe_float(
                        doc.energy_above_hull
                    ),
                    "formation_energy_per_atom": safe_float(
                        doc.formation_energy_per_atom
                    ),
                    "band_gap": safe_float(doc.band_gap),
                    "is_stable": doc.is_stable,

                    # Crystal properties.
                    "spacegroup_number": get_symmetry_number(doc),
                    "nsites": nsites,
                    "volume": volume,
                    "volume_per_atom": volume / nsites,
                    "density": structure.density,

                    "lattice_a": a,
                    "lattice_b": b,
                    "lattice_c": c,

                    "a_over_b": a / b,
                    "a_over_c": a / c,
                    "b_over_c": b / c,

                    "alpha": alpha,
                    "beta": beta,
                    "gamma": gamma,

                    "cos_alpha": np.cos(np.radians(alpha)),
                    "cos_beta": np.cos(np.radians(beta)),
                    "cos_gamma": np.cos(np.radians(gamma)),
                }

                records[mid] = record
                structures[mid] = structure

                # Save crystal structure.
                filename = (
                    safe_filename(f"{mid}_{doc.formula_pretty}")
                    + ".cif"
                )

                CifWriter(structure).write_file(
                    str(CIF_DIR / filename)
                )

    df = pd.DataFrame(records.values())

    df = df.sort_values(
        ["nelements", "formula", "material_id"]
    ).reset_index(drop=True)

    csv_path = OUTPUT_DIR / "ag_sn_se_materials.csv"
    df.to_csv(csv_path, index=False)

    print("\n======================================")
    print("DOWNLOAD COMPLETE")
    print("======================================")
    print(f"Total materials: {len(df)}")
    print(f"CSV: {csv_path}")
    print(f"CIF directory: {CIF_DIR}")

    return df, structures


# ============================================================
# 1. TERNARY COMPOSITION DIAGRAM
# ============================================================

def plot_ternary(df):

    # Only compounds containing all three elements.
    ternary = df[df["nelements"] == 3].copy()

    if len(ternary) == 0:
        print("No ternary compounds found.")
        return

    # Barycentric coordinates:
    #
    # Ag = (0, 0)
    # Sn = (1, 0)
    # Se = (0.5, sqrt(3)/2)

    x = ternary["Sn_fraction"] + (
        0.5 * ternary["Se_fraction"]
    )

    y = (
        np.sqrt(3) / 2
    ) * ternary["Se_fraction"]

    fig, ax = plt.subplots(figsize=(10, 9))

    values = ternary["energy_above_hull"]

    scatter = ax.scatter(
        x,
        y,
        c=values,
        cmap="viridis_r",
        s=90,
        edgecolors="black",
        linewidths=0.5,
        alpha=0.9,
    )

    # Triangle boundary.
    triangle_x = [0, 1, 0.5, 0]
    triangle_y = [0, 0, np.sqrt(3) / 2, 0]

    ax.plot(
        triangle_x,
        triangle_y,
        color="black",
        linewidth=2,
    )

    # Labels.
    ax.text(-0.04, -0.04, "Ag", fontsize=15, weight="bold")
    ax.text(1.02, -0.04, "Sn", fontsize=15, weight="bold")
    ax.text(0.5, 0.90, "Se", fontsize=15, weight="bold",
            ha="center")

    # Label every compound when the dataset is small.
    if len(ternary) <= 35:
        for xi, yi, formula in zip(
            x, y, ternary["formula"]
        ):
            ax.annotate(
                formula,
                (xi, yi),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
            )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Energy above hull (eV/atom)")

    ax.set_title(
        "Ag-Sn-Se Ternary Composition Space",
        fontsize=16,
        weight="bold",
    )

    ax.set_aspect("equal")
    ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "01_ternary_composition.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("Saved ternary composition plot.")


# ============================================================
# 2. CREATE MATERIALS FEATURE MATRIX
# ============================================================

def create_feature_matrix(df):

    # Inputs to the embedding.
    #
    # Intentionally exclude:
    #   energy_above_hull
    #   formation_energy_per_atom
    #   band_gap
    #
    # These are reserved for coloring the embedding.

    feature_columns = [
        "Ag_fraction",
        "Sn_fraction",
        "Se_fraction",

        "nsites",
        "volume_per_atom",
        "density",

        "a_over_b",
        "a_over_c",
        "b_over_c",

        "cos_alpha",
        "cos_beta",
        "cos_gamma",
    ]

    X = df[feature_columns].copy()

    # Log-transform site count.
    X["nsites"] = np.log1p(X["nsites"])

    # Handle missing data.
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X)

    # Standardize.
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, feature_columns


# ============================================================
# 3. COMPUTE UMAP
# ============================================================

def compute_umap(df):

    X, feature_columns = create_feature_matrix(df)

    n_neighbors = min(
        UMAP_NEIGHBORS,
        max(2, len(df) - 1),
    )

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=UMAP_MIN_DIST,
        metric="euclidean",
        random_state=UMAP_RANDOM_STATE,
    )

    embedding = reducer.fit_transform(X)

    df = df.copy()

    df["UMAP1"] = embedding[:, 0]
    df["UMAP2"] = embedding[:, 1]

    df.to_csv(
        OUTPUT_DIR / "ag_sn_se_materials_with_umap.csv",
        index=False,
    )

    print("\nUMAP completed.")
    print("Features used:", feature_columns)

    return df


# ============================================================
# 4. PLOT UMAP
# ============================================================

def plot_umap(
    df,
    color_column,
    title,
    filename,
    color_label,
    cmap="viridis",
):

    fig, ax = plt.subplots(figsize=(11, 9))

    valid = df.dropna(
        subset=["UMAP1", "UMAP2", color_column]
    )

    if len(valid) == 0:
        print(f"No valid data for {color_column}")
        plt.close()
        return

    scatter = ax.scatter(
        valid["UMAP1"],
        valid["UMAP2"],
        c=valid[color_column],
        cmap=cmap,
        s=75,
        edgecolors="black",
        linewidths=0.3,
        alpha=0.85,
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(color_label, fontsize=11)

    ax.set_title(
        title,
        fontsize=16,
        weight="bold",
    )

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")

    ax.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved {filename}")


# ============================================================
# 5. UMAP COLORED BY CHEMICAL SYSTEM
# ============================================================

def plot_chemical_system(df):

    systems = sorted(df["chemical_system"].unique())

    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(11, 9))

    for i, system in enumerate(systems):

        subset = df[df["chemical_system"] == system]

        ax.scatter(
            subset["UMAP1"],
            subset["UMAP2"],
            label=system,
            color=cmap(i % 10),
            s=65,
            edgecolors="black",
            linewidths=0.3,
            alpha=0.8,
        )

    ax.set_title(
        "Ag-Sn-Se Materials: Chemical System Clusters",
        fontsize=16,
        weight="bold",
    )

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")

    ax.legend(
        title="Chemical system",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    ax.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "04_umap_chemical_system.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 6. MATERIAL SUMMARY
# ============================================================

def print_summary(df):

    print("\n======================================")
    print("MATERIALS SUMMARY")
    print("======================================")

    print("\nNumber of materials by chemical system:")

    print(
        df.groupby("chemical_system")
        .size()
        .sort_values(ascending=False)
    )

    print("\nNumber of materials by element count:")

    print(df.groupby("nelements").size())

    print("\nLowest energy-above-hull materials:")

    cols = [
        "material_id",
        "formula",
        "chemical_system",
        "energy_above_hull",
        "band_gap",
    ]

    print(
        df.sort_values("energy_above_hull")[cols]
        .head(20)
        .to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("Starting Ag-Sn-Se materials analysis.")

    # Download.
    df, structures = download_materials()

    if len(df) < 4:
        raise RuntimeError(
            "Insufficient materials for meaningful UMAP."
        )

    # Ternary phase/composition map.
    plot_ternary(df)

    # Structural/compositional embedding.
    df = compute_umap(df)

    # UMAP colored by stability.
    plot_umap(
        df,
        color_column="energy_above_hull",
        title="Ag-Sn-Se Materials Latent Space: Stability",
        filename="02_umap_energy_above_hull.png",
        color_label="Energy above hull (eV/atom)",
        cmap="viridis_r",
    )

    # UMAP colored by band gap.
    plot_umap(
        df,
        color_column="band_gap",
        title="Ag-Sn-Se Materials Latent Space: Band Gap",
        filename="03_umap_band_gap.png",
        color_label="Band gap (eV)",
        cmap="plasma",
    )

    # Chemical-system identity.
    plot_chemical_system(df)

    # Summary.
    print_summary(df)

    print("\n======================================")
    print("ANALYSIS COMPLETE")
    print("======================================")

    print(f"\nOutput directory: {OUTPUT_DIR.resolve()}")
    print(f"Plots: {PLOT_DIR.resolve()}")
    print(f"Structures: {CIF_DIR.resolve()}")


if __name__ == "__main__":
    main()