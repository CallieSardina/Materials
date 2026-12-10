
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ag-Sn-Se Materials Landscape Visualization

Input:
    Ag_Sn_Se_Analysis/ag_sn_se_materials_with_umap.csv

Output:
    Ag_Sn_Se_Analysis/plots_extended/

Figures:
    1. Full ternary composition map
    2. Ternary-only stability map
    3. 3D composition space
    4. Space group distribution
    5. Stability vs. composition
    6. UMAP separated by material type
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D

BASE = Path("Ag_Sn_Se_Analysis")
OUT = BASE / "plots_extended"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    BASE / "ag_sn_se_materials_with_umap.csv"
)

# ------------------------------------------------------------
# COLORS AND CATEGORIES
# ------------------------------------------------------------

COLORS = {
    1: "tab:green",
    2: "tab:orange",
    3: "tab:blue",
}

LABELS = {
    1: "Elemental",
    2: "Binary",
    3: "Ternary",
}

# ------------------------------------------------------------
# TERNARY COORDINATES
# ------------------------------------------------------------

def ternary_coordinates(data):

    ag = data["Ag_fraction"].to_numpy()
    sn = data["Sn_fraction"].to_numpy()
    se = data["Se_fraction"].to_numpy()

    x = sn + 0.5 * se
    y = np.sqrt(3) / 2 * se

    return x, y


def draw_triangle(ax):

    ax.plot(
        [0, 1, 0.5, 0],
        [0, 0, np.sqrt(3)/2, 0],
        color="black",
        linewidth=1.8,
    )

    ax.text(-0.04, -0.04, "Ag",
            fontsize=13, weight="bold")

    ax.text(1.02, -0.04, "Sn",
            fontsize=13, weight="bold")

    ax.text(0.5, 0.90, "Se",
            fontsize=13, weight="bold",
            ha="center")

    ax.set_aspect("equal")
    ax.axis("off")


# ============================================================
# 1. FULL TERNARY COMPOSITION MAP
# ============================================================

def plot_full_ternary():

    fig, ax = plt.subplots(figsize=(10, 9))

    draw_triangle(ax)

    for n in [1, 2, 3]:

        subset = df[df["nelements"] == n]

        if len(subset) == 0:
            continue

        x, y = ternary_coordinates(subset)

        sc = ax.scatter(
            x,
            y,
            c=subset["energy_above_hull"],
            cmap="viridis_r",
            vmin=0,
            vmax=max(0.1, df["energy_above_hull"].quantile(0.95)),
            s=100 if n == 3 else 55,
            marker={1: "s", 2: "^", 3: "o"}[n],
            edgecolors=COLORS[n],
            linewidths=1.5,
            label=LABELS[n],
            zorder=4 if n == 3 else 2,
        )

        if n == 3:
            for xi, yi, formula in zip(
                x, y, subset["formula"]
            ):
                ax.annotate(
                    formula,
                    (xi, yi),
                    xytext=(6, 6),
                    textcoords="offset points",
                    fontsize=9,
                    weight="bold",
                )

    cbar = plt.colorbar(sc, ax=ax, shrink=0.75)
    cbar.set_label("Energy above hull (eV/atom)")

    ax.legend(loc="upper right")
    ax.set_title(
        "Ag-Sn-Se: Complete Composition Space",
        fontsize=16,
        weight="bold",
    )

    plt.tight_layout()
    plt.savefig(OUT / "01_full_ternary.png", dpi=300)
    plt.close()


# ============================================================
# 2. TERNARY-ONLY STABILITY MAP
# ============================================================

def plot_ternary_stability():

    subset = df[df["nelements"] == 3].copy()

    fig, ax = plt.subplots(figsize=(10, 9))

    draw_triangle(ax)

    if len(subset):

        x, y = ternary_coordinates(subset)

        sc = ax.scatter(
            x,
            y,
            c=subset["energy_above_hull"],
            cmap="viridis_r",
            vmin=0,
            vmax=max(
                0.05,
                subset["energy_above_hull"].max()
            ),
            s=180,
            edgecolors="black",
            linewidths=1.2,
        )

        for xi, yi, formula, ehull in zip(
            x, y, subset["formula"],
            subset["energy_above_hull"]
        ):
            ax.annotate(
                f"{formula}\n{ehull:.3f} eV/atom",
                (xi, yi),
                xytext=(7, 7),
                textcoords="offset points",
                fontsize=9,
            )

        plt.colorbar(
            sc,
            ax=ax,
            label="Energy above hull (eV/atom)",
        )

    ax.set_title(
        "Known Ag-Sn-Se Ternary Phases",
        fontsize=16,
        weight="bold",
    )

    plt.tight_layout()
    plt.savefig(OUT / "02_ternary_stability.png", dpi=300)
    plt.close()


# ============================================================
# 3. THREE-DIMENSIONAL COMPOSITION SPACE
# ============================================================

def plot_3d_composition():

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")

    for n in [1, 2, 3]:

        subset = df[df["nelements"] == n]

        ax.scatter(
            subset["Ag_fraction"],
            subset["Sn_fraction"],
            subset["Se_fraction"],
            c=subset["energy_above_hull"],
            cmap="viridis_r",
            vmin=0,
            vmax=max(
                0.1,
                df["energy_above_hull"].quantile(0.95)
            ),
            s=100 if n == 3 else 45,
            marker={1: "s", 2: "^", 3: "o"}[n],
            edgecolors=COLORS[n],
            linewidths=1.2,
            label=LABELS[n],
        )

    for _, row in df[df["nelements"] == 3].iterrows():

        ax.text(
            row["Ag_fraction"],
            row["Sn_fraction"],
            row["Se_fraction"],
            row["formula"],
            fontsize=9,
        )

    ax.set_xlabel("Ag fraction")
    ax.set_ylabel("Sn fraction")
    ax.set_zlabel("Se fraction")

    ax.set_title(
        "Ag-Sn-Se Three-Dimensional Composition Space"
    )

    ax.legend()

    plt.tight_layout()
    plt.savefig(OUT / "03_3d_composition.png", dpi=300)
    plt.close()


# ============================================================
# 4. SPACE GROUP DISTRIBUTION
# ============================================================

def plot_spacegroups():

    subset = df.dropna(
        subset=["spacegroup_number"]
    )

    counts = (
        subset["spacegroup_number"]
        .astype(int)
        .value_counts()
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    ax.barh(
        counts.index.astype(str),
        counts.values,
    )

    ax.set_xlabel("Number of materials")
    ax.set_ylabel("Space group number")

    ax.set_title(
        "Crystallographic Diversity of Ag-Sn-Se Materials"
    )

    plt.tight_layout()
    plt.savefig(OUT / "04_spacegroups.png", dpi=300)
    plt.close()


# ============================================================
# 5. STABILITY VS. COMPOSITION
# ============================================================

def plot_stability_composition():

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    columns = [
        ("Ag_fraction", "Ag fraction"),
        ("Sn_fraction", "Sn fraction"),
        ("Se_fraction", "Se fraction"),
    ]

    for ax, (column, label) in zip(axes, columns):

        for n in [1, 2, 3]:

            subset = df[df["nelements"] == n]

            ax.scatter(
                subset[column],
                subset["energy_above_hull"],
                c=COLORS[n],
                marker={1: "s", 2: "^", 3: "o"}[n],
                s=65,
                label=LABELS[n],
                alpha=0.8,
                edgecolors="black",
                linewidths=0.3,
            )

        ax.set_xlabel(label)
        ax.set_ylabel("Energy above hull (eV/atom)")
        ax.grid(alpha=0.2)

    axes[0].legend()

    fig.suptitle(
        "Thermodynamic Stability Across Composition",
        fontsize=15,
        weight="bold",
    )

    plt.tight_layout()
    plt.savefig(OUT / "05_stability_composition.png", dpi=300)
    plt.close()


# ============================================================
# 6. UMAP BY MATERIAL TYPE
# ============================================================

def plot_umap_types():

    fig, ax = plt.subplots(figsize=(10, 9))

    for n in [1, 2, 3]:

        subset = df[df["nelements"] == n]

        ax.scatter(
            subset["UMAP1"],
            subset["UMAP2"],
            c=COLORS[n],
            marker={1: "s", 2: "^", 3: "o"}[n],
            s=90,
            edgecolors="black",
            linewidths=0.5,
            label=LABELS[n],
            alpha=0.85,
        )

        if n == 3:
            for _, row in subset.iterrows():
                ax.annotate(
                    row["formula"],
                    (row["UMAP1"], row["UMAP2"]),
                    xytext=(5, 5),
                    textcoords="offset points",
                )

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")

    ax.set_title(
        "Materials Embedding: Elemental vs Binary vs Ternary"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(OUT / "06_umap_material_types.png", dpi=300)
    plt.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("Generating extended Ag-Sn-Se visualizations...")

    plot_full_ternary()
    plot_ternary_stability()
    plot_3d_composition()
    plot_spacegroups()
    plot_stability_composition()
    plot_umap_types()

    print("\nAll figures saved to:", OUT.resolve())
