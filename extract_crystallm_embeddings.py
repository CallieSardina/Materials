
#!/usr/bin/env python3
"""
Extract per-crystal contextual embeddings from pretrained CrystaLLM.

Model:
    Official Antunes et al. CrystaLLM small checkpoint.

Representation:
    CIF text -> CrystaLLM tokenizer -> GPT transformer
    -> final contextual hidden states -> mean pooling.

Outputs:
    Ag_Sn_Se_Analysis/CrystaLLM/
        crystallm_embeddings.npy
        crystallm_embeddings.csv
        crystallm_materials_with_embeddings.csv
        crystallm_failures.csv
        plots/
            crystallm_umap_energy.png
            crystallm_umap_bandgap.png
            crystallm_umap_ag.png
            crystallm_umap_sn.png
            crystallm_umap_se.png
            crystallm_umap_chemical_system.png
            crystallm_umap_crystal_system.png
"""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import umap

from tqdm import tqdm
from sklearn.preprocessing import normalize

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

CRYSTALLM_REPO = ROOT / "CrystaLLM"

sys.path.insert(0, str(CRYSTALLM_REPO))

from crystallm import (
    CIFTokenizer,
    GPTConfig,
    GPT,
    extract_formula_units,
    replace_data_formula_with_nonreduced_formula,
    semisymmetrize_cif,
    add_atomic_props_block,
    round_numbers,
)

BASE = ROOT / "Ag_Sn_Se_Analysis"

CSV_FILE = BASE / "ag_sn_se_materials.csv"
CIF_DIR = BASE / "cifs"

OUTPUT = BASE / "CrystaLLM"
PLOT_DIR = OUTPUT / "plots"

MODEL_DIR = CRYSTALLM_REPO / "crystallm_v1_small"

OUTPUT.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

N_NEIGHBORS = 10
MIN_DIST = 0.15

# Mean-pooling contextual token states is the default.
# This is a derived whole-crystal representation, not an
# official CrystaLLM crystal-level output.
POOLING = "mean"

# Use overlapping windows if a CIF exceeds the model's
# maximum context length.
WINDOW_OVERLAP = 128

warnings.filterwarnings("ignore")


# ============================================================
# LOAD DATA
# ============================================================

def load_metadata():

    if not CSV_FILE.exists():
        raise FileNotFoundError(CSV_FILE)

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model checkpoint directory missing: {MODEL_DIR}\n"
            "Download crystallm_v1_small.tar.gz and extract it."
        )

    df = pd.read_csv(CSV_FILE)

    print(f"Loaded {len(df)} materials.")

    return df


# ============================================================
# LOAD PRETRAINED MODEL
# ============================================================

def load_model():

    checkpoint_path = MODEL_DIR / "ckpt.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)
    print("Loading pretrained CrystaLLM...")

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

    model_config = GPTConfig(
        **checkpoint["model_args"]
    )

    model = GPT(model_config)

    state_dict = checkpoint["model"]

    # Remove torch.compile prefixes, if present.
    unwanted_prefix = "_orig_mod."

    for key, value in list(state_dict.items()):

        if key.startswith(unwanted_prefix):

            state_dict[
                key[len(unwanted_prefix):]
            ] = state_dict.pop(key)

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    print("Model loaded.")
    print("Transformer layers:", model.config.n_layer)
    print("Hidden dimension:", model.config.n_embd)
    print("Maximum sequence length:", model.config.block_size)
    print("Vocabulary size:", model.config.vocab_size)

    return model, device


# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer(model):

    tokenizer = CIFTokenizer()

    tokenizer_vocab_size = len(tokenizer.token_to_id)

    if tokenizer_vocab_size != model.config.vocab_size:

        raise ValueError(
            "Tokenizer vocabulary does not match model checkpoint.\n"
            f"Tokenizer: {tokenizer_vocab_size}\n"
            f"Model: {model.config.vocab_size}"
        )

    print("CrystaLLM tokenizer loaded.")
    print("Vocabulary size:", tokenizer_vocab_size)

    return tokenizer


# ============================================================
# CIF PREPROCESSING
# ============================================================

def preprocess_cif(cif_path):

    """
    Apply the same major CIF standardization operations
    used by the original CrystaLLM training pipeline.

    This is important because the model learned from
    standardized and augmented CIF text.
    """

    with open(cif_path, "r") as f:
        cif = f.read()

    # Validate formula-unit information.
    extract_formula_units(cif)

    # Standardize formula naming.
    cif = replace_data_formula_with_nonreduced_formula(cif)

    # Standardize symmetry representation.
    cif = semisymmetrize_cif(cif)

    # Add atomic-property information.
    cif = add_atomic_props_block(
        cif,
        oxi=False,
    )

    # Match training preprocessing precision.
    cif = round_numbers(
        cif,
        decimal_places=4,
    )

    return cif


# ============================================================
# TOKENIZE CIF
# ============================================================

def tokenize_cif(cif, tokenizer):

    tokens = tokenizer.tokenize_cif(cif)

    token_ids = tokenizer.encode(tokens)

    if len(token_ids) == 0:
        raise ValueError("CIF produced zero tokens.")

    return torch.tensor(
        token_ids,
        dtype=torch.long,
    )


# ============================================================
# EXTRACT CONTEXTUAL TRANSFORMER STATES
# ============================================================

@torch.no_grad()
def encode_chunk(model, token_ids, device):

    """
    Run the actual CrystaLLM transformer.

    Returns:
        contextual_states: [sequence_length, hidden_dimension]

    The representation is extracted after the final
    transformer block and final layer normalization.
    """

    token_ids = token_ids.unsqueeze(0).to(device)

    batch_size, sequence_length = token_ids.shape

    if sequence_length > model.config.block_size:

        raise ValueError(
            "Sequence exceeds model context length."
        )

    positions = torch.arange(
        0,
        sequence_length,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    # Token and positional embeddings.
    token_embeddings = model.transformer.wte(token_ids)

    position_embeddings = model.transformer.wpe(positions)

    x = model.transformer.drop(
        token_embeddings + position_embeddings
    )

    # Transformer blocks.
    for block in model.transformer.h:
        x = block(x)

    # Final normalization.
    x = model.transformer.ln_f(x)

    # [1, sequence_length, hidden_dimension]
    return x.squeeze(0)


# ============================================================
# WHOLE-CRYSTAL EMBEDDING
# ============================================================

def pool_hidden_states(hidden_states):

    """
    Mean-pool contextual token representations.

    Each crystal receives one fixed-dimensional vector,
    regardless of CIF sequence length.
    """

    if POOLING == "mean":

        return hidden_states.mean(dim=0)

    elif POOLING == "last":

        return hidden_states[-1]

    else:

        raise ValueError(
            f"Unsupported pooling method: {POOLING}"
        )


@torch.no_grad()
def embed_crystal(
    cif_path,
    model,
    tokenizer,
    device,
):

    cif = preprocess_cif(cif_path)

    token_ids = tokenize_cif(
        cif,
        tokenizer,
    )

    block_size = model.config.block_size

    n_tokens = len(token_ids)

    # --------------------------------------------------------
    # Short CIF: one forward pass.
    # --------------------------------------------------------

    if n_tokens <= block_size:

        hidden = encode_chunk(
            model,
            token_ids,
            device,
        )

        embedding = pool_hidden_states(hidden)

        return (
            embedding.cpu().numpy(),
            n_tokens,
            False,
        )

    # --------------------------------------------------------
    # Long CIF: overlapping context windows.
    # --------------------------------------------------------

    stride = max(
        1,
        block_size - WINDOW_OVERLAP,
    )

    starts = list(
        range(0, n_tokens, stride)
    )

    pooled_chunks = []
    chunk_weights = []

    for start in starts:

        end = min(
            start + block_size,
            n_tokens,
        )

        chunk = token_ids[start:end]

        if len(chunk) == 0:
            continue

        hidden = encode_chunk(
            model,
            chunk,
            device,
        )

        pooled = pool_hidden_states(hidden)

        pooled_chunks.append(
            pooled.cpu().numpy()
        )

        chunk_weights.append(len(chunk))

        if end == n_tokens:
            break

    chunk_weights = np.asarray(
        chunk_weights,
        dtype=float,
    )

    chunk_weights /= chunk_weights.sum()

    embedding = np.average(
        np.vstack(pooled_chunks),
        axis=0,
        weights=chunk_weights,
    )

    return embedding, n_tokens, True


# ============================================================
# EMBED ALL MATERIALS
# ============================================================

def generate_embeddings(
    df,
    model,
    tokenizer,
    device,
):

    embeddings = []
    metadata = []
    failures = []

    print("\nExtracting CrystaLLM representations...")

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
    ):

        material_id = str(row["material_id"])

        cif_path = CIF_DIR / f"{material_id}.cif"

        if not cif_path.exists():

            failures.append({
                "material_id": material_id,
                "reason": "CIF file missing",
            })

            continue

        try:

            embedding, n_tokens, used_windows = embed_crystal(
                cif_path,
                model,
                tokenizer,
                device,
            )

            if not np.all(np.isfinite(embedding)):
                raise ValueError("Embedding contains NaN or Inf.")

            embeddings.append(embedding)

            record = row.to_dict()

            record["n_tokens"] = n_tokens
            record["used_windows"] = used_windows

            metadata.append(record)

        except Exception as exc:

            failures.append({
                "material_id": material_id,
                "reason": str(exc),
            })

            print(
                f"\nFailed {material_id}: {exc}"
            )

    if len(embeddings) == 0:
        raise RuntimeError(
            "No structures were successfully embedded."
        )

    embeddings = np.vstack(embeddings)

    metadata = pd.DataFrame(metadata)

    print("\nEmbedding extraction complete.")
    print("Structures:", len(embeddings))
    print("Dimensions:", embeddings.shape[1])
    print("Failures:", len(failures))

    np.save(
        OUTPUT / "crystallm_embeddings.npy",
        embeddings,
    )

    if failures:

        pd.DataFrame(failures).to_csv(
            OUTPUT / "crystallm_failures.csv",
            index=False,
        )

    return embeddings, metadata


# ============================================================
# UMAP
# ============================================================

def generate_umap(embeddings):

    print("\nGenerating UMAP...")

    # Normalize vectors before cosine-distance UMAP.
    X = normalize(
        embeddings,
        norm="l2",
    )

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

    coordinates = reducer.fit_transform(X)

    return coordinates


# ============================================================
# CONTINUOUS PROPERTY PLOTS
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

    valid = values.notna().to_numpy()

    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(
        coordinates[valid, 0],
        coordinates[valid, 1],
        c=values.to_numpy()[valid],
        cmap=cmap,
        s=90,
        edgecolors="black",
        linewidths=0.4,
        alpha=0.9,
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(column)

    for i, row in metadata.iterrows():

        if (
            row.get("nelements") == 3
            and valid[i]
        ):

            ax.annotate(
                str(row["formula"]),
                coordinates[i],
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
            )

    ax.set_title(
        title,
        fontsize=15,
        weight="bold",
    )

    ax.set_xlabel("CrystaLLM UMAP 1")
    ax.set_ylabel("CrystaLLM UMAP 2")

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# CATEGORICAL PLOTS
# ============================================================

def plot_categorical(
    coordinates,
    metadata,
    column,
    filename,
    title,
):

    categories = (
        metadata[column]
        .fillna("Unknown")
        .astype(str)
    )

    unique_categories = sorted(
        categories.unique()
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    cmap = plt.get_cmap("tab20")

    for i, category in enumerate(unique_categories):

        mask = (
            categories == category
        ).to_numpy()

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

    ax.set_title(
        title,
        fontsize=15,
        weight="bold",
    )

    ax.set_xlabel("CrystaLLM UMAP 1")
    ax.set_ylabel("CrystaLLM UMAP 2")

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

    df = load_metadata()

    model, device = load_model()

    tokenizer = load_tokenizer(model)

    embeddings, metadata = generate_embeddings(
        df,
        model,
        tokenizer,
        device,
    )

    coordinates = generate_umap(embeddings)

    metadata["CrystaLLM_UMAP1"] = coordinates[:, 0]
    metadata["CrystaLLM_UMAP2"] = coordinates[:, 1]

    # --------------------------------------------------------
    # SAVE EMBEDDING MATRIX
    # --------------------------------------------------------

    embedding_df = pd.DataFrame(
        embeddings,
        columns=[
            f"CrystaLLM_{i}"
            for i in range(embeddings.shape[1])
        ],
    )

    embedding_df.insert(
        0,
        "material_id",
        metadata["material_id"].values,
    )

    embedding_df.to_csv(
        OUTPUT / "crystallm_embeddings.csv",
        index=False,
    )

    metadata.to_csv(
        OUTPUT / "crystallm_materials_with_embeddings.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PROPERTY PLOTS
    # --------------------------------------------------------

    continuous_properties = [
        (
            "energy_above_hull",
            "crystallm_umap_energy.png",
            "CrystaLLM Latent Space: Energy Above Hull",
            "viridis_r",
        ),
        (
            "band_gap",
            "crystallm_umap_bandgap.png",
            "CrystaLLM Latent Space: Band Gap",
            "plasma",
        ),
        (
            "Ag_fraction",
            "crystallm_umap_ag.png",
            "CrystaLLM Latent Space: Ag Fraction",
            "viridis",
        ),
        (
            "Sn_fraction",
            "crystallm_umap_sn.png",
            "CrystaLLM Latent Space: Sn Fraction",
            "viridis",
        ),
        (
            "Se_fraction",
            "crystallm_umap_se.png",
            "CrystaLLM Latent Space: Se Fraction",
            "viridis",
        ),
    ]

    for column, filename, title, cmap in continuous_properties:

        if column in metadata.columns:

            plot_continuous(
                coordinates,
                metadata,
                column,
                filename,
                title,
                cmap,
            )

    # --------------------------------------------------------
    # CATEGORICAL PLOTS
    # --------------------------------------------------------

    categorical_properties = [
        (
            "chemical_system",
            "crystallm_umap_chemical_system.png",
            "CrystaLLM Latent Space: Chemical System",
        ),
        (
            "crystal_system",
            "crystallm_umap_crystal_system.png",
            "CrystaLLM Latent Space: Crystal System",
        ),
    ]

    for column, filename, title in categorical_properties:

        if column in metadata.columns:

            plot_categorical(
                coordinates,
                metadata,
                column,
                filename,
                title,
            )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("CRYSTALLM EMBEDDING ANALYSIS COMPLETE")
    print("=" * 60)

    print("Embedding matrix:", embeddings.shape)
    print("Successfully embedded:", len(metadata))
    print("Output directory:", OUTPUT)
    print("Plots:", PLOT_DIR)

    print("\nGenerated plots:")

    for path in sorted(PLOT_DIR.glob("*.png")):
        print(path.name)


if __name__ == "__main__":
    main()
