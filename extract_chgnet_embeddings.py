
#!/usr/bin/env python3
"""
Extract pretrained CHGNet crystal embeddings for Ag-Sn-Se materials.

Input:
    Ag_Sn_Se_Analysis/ag_sn_se_materials.csv
    Ag_Sn_Se_Analysis/cifs/*.cif

Outputs:
    chgnet_embeddings.npy
    chgnet_embeddings.csv
    chgnet_materials_with_embeddings.csv
    chgnet_umap_energy.png
    chgnet_umap_bandgap.png
    chgnet_umap_composition.png
    chgnet_umap_chemical_system.png
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import umap

from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from pymatgen.core import Structure
from chgnet.model.model import CHGNet

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path("Ag_Sn_Se_Analysis")

CSV_FILE = BASE / "ag_sn_se_materials.csv"
CIF_DIR = BASE / "cifs"

OUTPUT = BASE / "CHGNet"
PLOT_DIR = OUTPUT / "plots"

OUTPUT.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "0.3.0"

RANDOM_STATE = 42
N_NEIGHBORS = 10
MIN_DIST = 0.15

# ============================================================
# LOAD MATERIALS
# ============================================================

def load_materials():

    if not CSV_FILE.exists():
        raise FileNotFoundError(CSV_FILE)

    df = pd.read_csv(CSV_FILE)

    required = ["material_id", "formula"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    print(f"Loaded {len(df)} materials")

    return df


# ============================================================
# LOAD PRETRAINED MODEL
# ============================================================

def load_model():

    print("\nLoading pretrained CHGNet...")
    print(f"Model version: {MODEL_NAME}")

    model = CHGNet.load(
        model_name=MODEL_NAME,
        verbose=True,
    )

    model.eval()

    return model


# ============================================================
# EXTRACT CRYSTAL EMBEDDING
# ============================================================

def extract_crystal_feature(prediction):

    """
    Extract the crystal-level representation returned by CHGNet.

    The documented API uses return_crystal_feas=True.
    """

    if not isinstance(prediction, dict):
        raise TypeError(
            f"Expected prediction dictionary, got {type(prediction)}"
        )

    # Expected CHGNet crystal feature key.
    possible_keys = [
        "crystal_fea",
        "crystal_features",
        "crystal_fea_out",
    ]

    for key in possible_keys:

        if key in prediction:

            feature = prediction[key]

            if isinstance(feature, torch.Tensor):
                feature = feature.detach().cpu().numpy()

            feature = np.asarray(feature)

            return feature.reshape(-1)

    # Print available outputs to help diagnose version differences.
    diagnostics = {}

    for key, value in prediction.items():

        if isinstance(value, torch.Tensor):
            diagnostics[key] = tuple(value.shape)
        else:
            diagnostics[key] = type(value).__name__

    raise KeyError(
        "Could not identify CHGNet crystal embedding.\n"
        f"Returned outputs: {diagnostics}\n"
        "Inspect the installed CHGNet version/API."
    )


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def generate_embeddings(df, model):

    embeddings = []
    metadata = []

    failures = []

    print("\nExtracting crystal embeddings...")

    for _, row in tqdm(df.iterrows(), total=len(df)):

        material_id = str(row["material_id"])
        cif_path = CIF_DIR / f"{material_id}.cif"

        if not cif_path.exists():

            failures.append({
                "material_id": material_id,
                "reason": "CIF file missing",
            })

            continue

        try:

            structure = Structure.from_file(str(cif_path))

            # Request the pretrained crystal-level representation.
            with torch.no_grad():

                prediction = model.predict_structure(
                    structure,
                    task="e",
                    return_crystal_feas=True,
                )

            feature = extract_crystal_feature(prediction)

            if not np.all(np.isfinite(feature)):
                raise ValueError("Embedding contains NaN or Inf")

            embeddings.append(feature)

            metadata.append(row.to_dict())

        except Exception as exc:

            failures.append({
                "material_id": material_id,
                "reason": str(exc),
            })

            print(
                f"\nFailed: {material_id}: {exc}"
            )

    if not embeddings:
        raise RuntimeError("No embeddings were successfully extracted.")

    embeddings = np.vstack(embeddings)

    metadata = pd.DataFrame(metadata)

    print("\nEmbedding extraction complete.")
    print("Number of structures:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape[1])
    print("Failed structures:", len(failures))

    # Save embedding matrix.
    np.save(
        OUTPUT / "chgnet_embeddings.npy",
        embeddings,
    )

    # Save material metadata.
    metadata.to_csv(
        OUTPUT / "chgnet_material_metadata.csv",
        index=False,
    )

    # Save failures.
    if failures:

        pd.DataFrame(failures).to_csv(
            OUTPUT / "chgnet_failures.csv",
            index=False,
        )

    return embeddings, metadata


# ============================================================
# UMAP
# ============================================================

def generate_umap(embeddings):

    print("\nGenerating CHGNet UMAP...")

    X = StandardScaler().fit_transform(embeddings)

    n_neighbors = min(
        N_NEIGHBORS,
        len(X) - 1,
    )

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=MIN_DIST,
        metric="cosine",
        random_state=RANDOM_STATE,
    )

    embedding_2d = reducer.fit_transform(X)

    return embedding_2d


# ============================================================
# PLOTTING
# ============================================================

def plot_continuous(
    coordinates,
    metadata,
    column,
    filename,
    title,
    cmap="viridis",
):

    values = pd.to_numeric(
        metadata[column],
        errors="coerce",
    )

    valid = values.notna()

    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(
        coordinates[valid, 0],
        coordinates[valid, 1],
        c=values[valid],
        cmap=cmap,
        s=90,
        edgecolors="black",
        linewidths=0.45,
        alpha=0.9,
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(column)

    # Label ternary compounds.
    for i, row in metadata.iterrows():

        if (
            row.get("nelements") == 3
            and np.all(np.isfinite(coordinates[i]))
        ):

            ax.annotate(
                str(row["formula"]),
                coordinates[i],
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
            )

    ax.set_title(title, fontsize=15, weight="bold")
    ax.set_xlabel("CHGNet UMAP 1")
    ax.set_ylabel("CHGNet UMAP 2")

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_categorical(
    coordinates,
    metadata,
    column,
    filename,
    title,
):

    categories = metadata[column].fillna("Unknown").astype(str)

    unique_categories = sorted(categories.unique())

    fig, ax = plt.subplots(figsize=(11, 8))

    cmap = plt.get_cmap("tab20")

    for i, category in enumerate(unique_categories):

        mask = categories == category

        ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            color=cmap(i % 20),
            label=category,
            s=85,
            edgecolors="black",
            linewidths=0.4,
            alpha=0.9,
        )

    ax.set_title(title, fontsize=15, weight="bold")
    ax.set_xlabel("CHGNet UMAP 1")
    ax.set_ylabel("CHGNet UMAP 2")

    ax.legend(
        title=column,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_materials()

    model = load_model()

    embeddings, metadata = generate_embeddings(
        df,
        model,
    )

    coordinates = generate_umap(embeddings)

    metadata["CHGNet_UMAP1"] = coordinates[:, 0]
    metadata["CHGNet_UMAP2"] = coordinates[:, 1]

    # Save individual embedding dimensions in a CSV.
    embedding_df = pd.DataFrame(
        embeddings,
        columns=[
            f"CHGNet_{i}"
            for i in range(embeddings.shape[1])
        ],
    )

    embedding_df.insert(
        0,
        "material_id",
        metadata["material_id"].values,
    )

    embedding_df.to_csv(
        OUTPUT / "chgnet_embeddings.csv",
        index=False,
    )

    # Save combined dataset.
    metadata.to_csv(
        OUTPUT / "chgnet_materials_with_embeddings.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PLOTS
    # --------------------------------------------------------

    if "energy_above_hull" in metadata.columns:

        plot_continuous(
            coordinates,
            metadata,
            "energy_above_hull",
            "chgnet_umap_energy.png",
            "CHGNet Crystal Latent Space: Energy Above Hull",
            cmap="viridis_r",
        )

    if "band_gap" in metadata.columns:

        plot_continuous(
            coordinates,
            metadata,
            "band_gap",
            "chgnet_umap_bandgap.png",
            "CHGNet Crystal Latent Space: Band Gap",
            cmap="plasma",
        )

    if "Ag_fraction" in metadata.columns:

        plot_continuous(
            coordinates,
            metadata,
            "Ag_fraction",
            "chgnet_umap_ag.png",
            "CHGNet Crystal Latent Space: Ag Fraction",
            cmap="viridis",
        )

    if "Sn_fraction" in metadata.columns:

        plot_continuous(
            coordinates,
            metadata,
            "Sn_fraction",
            "chgnet_umap_sn.png",
            "CHGNet Crystal Latent Space: Sn Fraction",
            cmap="viridis",
        )

    if "Se_fraction" in metadata.columns:

        plot_continuous(
            coordinates,
            metadata,
            "Se_fraction",
            "chgnet_umap_se.png",
            "CHGNet Crystal Latent Space: Se Fraction",
            cmap="viridis",
        )

    if "chemical_system" in metadata.columns:

        plot_categorical(
            coordinates,
            metadata,
            "chemical_system",
            "chgnet_umap_chemical_system.png",
            "CHGNet Crystal Latent Space: Chemical System",
        )

    if "crystal_system" in metadata.columns:

        plot_categorical(
            coordinates,
            metadata,
            "crystal_system",
            "chgnet_umap_crystal_system.png",
            "CHGNet Crystal Latent Space: Crystal System",
        )

    print("\n" + "=" * 60)
    print("CHGNET EMBEDDING ANALYSIS COMPLETE")
    print("=" * 60)

    print("Embedding matrix:", embeddings.shape)
    print("Output directory:", OUTPUT)
    print("Plots:", PLOT_DIR)

    print("\nGenerated files:")

    for path in sorted(OUTPUT.glob("*")):
        if path.is_file():
            print(" ", path)

    print("\nPlots:")

    for path in sorted(PLOT_DIR.glob("*.png")):
        print(" ", path)


if __name__ == "__main__":
    main()
