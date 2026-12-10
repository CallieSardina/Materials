
#!/usr/bin/env python3
"""
Ag-Sn-Se Materials Space Explorer

Downloads Materials Project structures and properties for:
    Ag, Sn, Se, Ag-Sn, Ag-Se, Sn-Se, Ag-Sn-Se

Creates:
    - Complete CSV dataset
    - CIF structure files
    - Ternary composition map
    - Stability landscape
    - Band gap landscape
    - Structural descriptor UMAP
    - Composition-only UMAP
    - Summary statistics

Important:
    UMAPs are exploratory representations, not proof of
    thermodynamic stability or synthesizability.
"""

from pathlib import Path
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm
from mp_api.client import MPRester
from pymatgen.core import Composition

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import umap

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

API_KEY = os.environ.get("MP_API_KEY", "")

OUTPUT = Path("Ag_Sn_Se_Analysis")
CIF_DIR = OUTPUT / "cifs"
PLOT_DIR = OUTPUT / "plots"

for directory in [OUTPUT, CIF_DIR, PLOT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

ELEMENTS = ["Ag", "Sn", "Se"]

CHEMICAL_SYSTEMS = [
    "Ag",
    "Sn",
    "Se",
    "Ag-Sn",
    "Ag-Se",
    "Sn-Se",
    "Ag-Sn-Se",
]

# ============================================================
# 1. DOWNLOAD MATERIALS PROJECT DATA
# ============================================================

def download_materials():
    if not API_KEY:
        raise RuntimeError(
            "Set your Materials Project API key first:\n"
            "export MP_API_KEY='YOUR_API_KEY'"
        )

    records = []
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
        "volume",
        "density",
    ]

    with MPRester(API_KEY) as mpr:
        for system in CHEMICAL_SYSTEMS:
            print(f"\nDownloading {system}...")

            docs = mpr.materials.summary.search(
                chemsys=system,
                fields=fields,
            )

            print(f"  Retrieved {len(docs)} entries")

            for doc in docs:
                mid = str(doc.material_id)

                structure = doc.structure
                structures[mid] = structure

                comp = doc.composition
                amounts = comp.get_el_amt_dict()
                total = sum(amounts.values())

                fractions = {
                    el: amounts.get(el, 0) / total
                    for el in ELEMENTS
                }

                lattice = structure.lattice

                record = {
                    "material_id": mid,
                    "formula": doc.formula_pretty,
                    "chemical_system": system,
                    "nelements": doc.nelements,
                    "n_sites": len(structure),
                    "volume": doc.volume,
                    "volume_per_atom": doc.volume / len(structure),
                    "density": doc.density,
                    "energy_above_hull": doc.energy_above_hull,
                    "formation_energy_per_atom":
                        doc.formation_energy_per_atom,
                    "band_gap": doc.band_gap,
                    "is_stable": doc.is_stable,
                    "spacegroup_number":
                        doc.symmetry.number
                        if doc.symmetry else np.nan,
                    "crystal_system":
                        doc.symmetry.crystal_system
                        if doc.symmetry else None,
                    "a": lattice.a,
                    "b": lattice.b,
                    "c": lattice.c,
                    "alpha": lattice.alpha,
                    "beta": lattice.beta,
                    "gamma": lattice.gamma,
                    "Ag_fraction": fractions["Ag"],
                    "Sn_fraction": fractions["Sn"],
                    "Se_fraction": fractions["Se"],
                }

                records.append(record)

    df = pd.DataFrame(records)

    # Deduplicate materials returned by multiple chemical-system queries.
    df = df.drop_duplicates(subset="material_id")
    df = df.reset_index(drop=True)

    csv_path = OUTPUT / "ag_sn_se_materials.csv"
    df.to_csv(csv_path, index=False)

    print(f"\nSaved {len(df)} unique materials to {csv_path}")

    # Save structures.
    for mid, structure in tqdm(
        structures.items(),
        desc="Saving CIFs",
    ):
        structure.to(filename=str(CIF_DIR / f"{mid}.cif"))

    return df


# ============================================================
# 2. COMPOSITION COORDINATES
# ============================================================

def ternary_coordinates(df):
    """
    Convert Ag-Sn-Se fractions to 2D equilateral-triangle
    coordinates.

    Vertices:
        Ag = (0, 0)
        Sn = (1, 0)
        Se = (0.5, sqrt(3)/2)
    """

    result = df.copy()

    result["ternary_x"] = (
        result["Sn_fraction"]
        + 0.5 * result["Se_fraction"]
    )

    result["ternary_y"] = (
        np.sqrt(3) / 2 * result["Se_fraction"]
    )

    return result


def draw_ternary_axes(ax):
    h = np.sqrt(3) / 2

    ax.plot(
        [0, 1, 0.5, 0],
        [0, 0, h, 0],
        color="black",
        linewidth=1.5,
    )

    ax.text(-0.04, -0.04, "Ag", fontsize=13, weight="bold")
    ax.text(1.02, -0.04, "Sn", fontsize=13, weight="bold")
    ax.text(0.5, h + 0.035, "Se", fontsize=13,
            weight="bold", ha="center")

    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, h + 0.10)
    ax.set_aspect("equal")
    ax.axis("off")


# ============================================================
# 3. COMPOSITION MAP
# ============================================================

def plot_composition(df):
    fig, ax = plt.subplots(figsize=(10, 8))

    draw_ternary_axes(ax)

    scatter = ax.scatter(
        df["ternary_x"],
        df["ternary_y"],
        c=df["energy_above_hull"],
        cmap="viridis_r",
        s=75,
        edgecolor="black",
        linewidth=0.5,
        alpha=0.9,
    )

    cbar = plt.colorbar(scatter, ax=ax, shrink=0.75)
    cbar.set_label("Energy above hull (eV/atom)")

    for _, row in df.iterrows():
        if row["nelements"] == 3:
            ax.annotate(
                row["formula"],
                (row["ternary_x"], row["ternary_y"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
            )

    ax.set_title(
        "Ag-Sn-Se Composition Space",
        fontsize=16,
        weight="bold",
    )

    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / "01_composition_space.png",
        dpi=300,
    )
    plt.close()


# ============================================================
# 4. TERNARY STABILITY MAP
# ============================================================

def plot_ternary_stability(df):
    ternary = df[df["nelements"] == 3].copy()

    if len(ternary) == 0:
        print("No ternary materials available.")
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    draw_ternary_axes(ax)

    scatter = ax.scatter(
        ternary["ternary_x"],
        ternary["ternary_y"],
        c=ternary["energy_above_hull"],
        cmap="magma_r",
        s=180,
        edgecolor="black",
        linewidth=0.8,
    )

    for _, row in ternary.iterrows():
        ax.annotate(
            row["formula"],
            (row["ternary_x"], row["ternary_y"]),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=11,
        )

    cbar = plt.colorbar(scatter, ax=ax, shrink=0.75)
    cbar.set_label("Energy above hull (eV/atom)")

    ax.set_title(
        "Ternary Ag-Sn-Se Stability Landscape",
        fontsize=16,
        weight="bold",
    )

    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / "02_ternary_stability.png",
        dpi=300,
    )
    plt.close()


# ============================================================
# 5. BAND GAP LANDSCAPE
# ============================================================

def plot_band_gap(df):
    fig, ax = plt.subplots(figsize=(10, 8))

    draw_ternary_axes(ax)

    scatter = ax.scatter(
        df["ternary_x"],
        df["ternary_y"],
        c=df["band_gap"],
        cmap="plasma",
        s=85,
        edgecolor="black",
        linewidth=0.4,
    )

    cbar = plt.colorbar(scatter, ax=ax, shrink=0.75)
    cbar.set_label("DFT band gap (eV)")

    ax.set_title(
        "Electronic Property Landscape",
        fontsize=16,
        weight="bold",
    )

    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / "03_band_gap_landscape.png",
        dpi=300,
    )
    plt.close()


# ============================================================
# 6. STRUCTURAL DESCRIPTORS
# ============================================================

def make_structural_features(df):
    """
    Create a basic structural representation.

    These are hand-crafted descriptors, not learned
    crystal-structure embeddings.
    """

    features = [
        "Ag_fraction",
        "Sn_fraction",
        "Se_fraction",
        "n_sites",
        "volume_per_atom",
        "density",
        "a",
        "b",
        "c",
        "alpha",
        "beta",
        "gamma",
    ]

    X = df[features].copy()

    # Normalize lattice dimensions by their geometric mean.
    lattice_cols = ["a", "b", "c"]

    geom_mean = np.cbrt(
        X["a"] * X["b"] * X["c"]
    )

    for col in lattice_cols:
        X[col + "_normalized"] = X[col] / geom_mean

    X = X.drop(columns=lattice_cols)

    return X


# ============================================================
# 7. UMAP EMBEDDINGS
# ============================================================

def run_umap(df, features, name, title):
    X = df[features].copy()

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )

    X_scaled = pipeline.fit_transform(X)

    reducer = umap.UMAP(
        n_neighbors=min(10, len(df) - 1),
        min_dist=0.15,
        n_components=2,
        metric="euclidean",
        random_state=42,
    )

    embedding = reducer.fit_transform(X_scaled)

    df[f"{name}_UMAP1"] = embedding[:, 0]
    df[f"{name}_UMAP2"] = embedding[:, 1]

    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=df["energy_above_hull"],
        cmap="viridis_r",
        s=75,
        edgecolor="black",
        linewidth=0.4,
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Energy above hull (eV/atom)")

    for _, row in df.iterrows():
        if row["nelements"] == 3:
            ax.annotate(
                row["formula"],
                (
                    row[f"{name}_UMAP1"],
                    row[f"{name}_UMAP2"],
                ),
                fontsize=9,
            )

    ax.set_title(title, fontsize=15, weight="bold")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")

    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / f"{name}_umap.png",
        dpi=300,
    )
    plt.close()

    return df


# ============================================================
# 8. SUMMARY
# ============================================================

def print_summary(df):
    print("\n" + "=" * 60)
    print("AG-SN-SE DATASET SUMMARY")
    print("=" * 60)

    print(f"\nTotal unique materials: {len(df)}")

    print("\nNumber of elements:")
    print(df["nelements"].value_counts().sort_index())

    print("\nChemical systems:")
    print(df["chemical_system"].value_counts())

    print("\nStability:")
    print(
        "Stable (E_hull <= 0.001):",
        (df["energy_above_hull"] <= 0.001).sum(),
    )

    print(
        "Near hull (E_hull <= 0.05):",
        (df["energy_above_hull"] <= 0.05).sum(),
    )

    print(
        "Within 0.10 eV/atom:",
        (df["energy_above_hull"] <= 0.10).sum(),
    )

    print("\nTernary compounds:")
    ternary = df[df["nelements"] == 3]

    print(
        ternary[
            [
                "formula",
                "material_id",
                "energy_above_hull",
                "band_gap",
                "spacegroup_number",
            ]
        ].to_string(index=False)
    )

    print("\nBand gap statistics:")
    print(df["band_gap"].describe())


# ============================================================
# MAIN
# ============================================================

def main():
    df = download_materials()

    df = ternary_coordinates(df)

    # Composition visualizations.
    plot_composition(df)
    plot_ternary_stability(df)
    plot_band_gap(df)

    # Structural descriptor UMAP.
    structural_features = [
        "Ag_fraction",
        "Sn_fraction",
        "Se_fraction",
        "n_sites",
        "volume_per_atom",
        "density",
        "a",
        "b",
        "c",
        "alpha",
        "beta",
        "gamma",
    ]

    df = run_umap(
        df,
        structural_features,
        "structural",
        "Structural Descriptor Space",
    )

    # Composition-only UMAP.
    df = run_umap(
        df,
        [
            "Ag_fraction",
            "Sn_fraction",
            "Se_fraction",
        ],
        "composition",
        "Composition Space",
    )

    df.to_csv(
        OUTPUT / "ag_sn_se_materials_with_umap.csv",
        index=False,
    )

    print_summary(df)

    print("\nFinished.")
    print(f"Plots: {PLOT_DIR}")
    print(f"Structures: {CIF_DIR}")


if __name__ == "__main__":
    main()
