
#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path("Ag_Sn_Se_Analysis")
df = pd.read_csv(BASE / "ag_sn_se_materials_with_umap.csv")

print("\n========== DATASET OVERVIEW ==========\n")

print("Total materials:", len(df))
print("\nChemical systems:")
print(df.groupby("chemical_system").size())

print("\nElement counts:")
print(df.groupby("nelements").size())

print("\n========== THERMODYNAMIC STABILITY ==========\n")

print("Stable (E_hull <= 0.001 eV/atom):",
      (df.energy_above_hull <= 0.001).sum())

print("Near hull (E_hull <= 0.05 eV/atom):",
      (df.energy_above_hull <= 0.05).sum())

print("Within 0.10 eV/atom:",
      (df.energy_above_hull <= 0.10).sum())

print("\n========== TERNARY COMPOUNDS ==========\n")

ternary = df[df.nelements == 3].copy()

print("Ternary materials:", len(ternary))

print("\nLowest energy-above-hull ternary materials:")

cols = [
    "formula",
    "material_id",
    "Ag_fraction",
    "Sn_fraction",
    "Se_fraction",
    "energy_above_hull",
    "band_gap",
    "spacegroup_number",
]

print(
    ternary.sort_values("energy_above_hull")[cols]
    .head(30).to_string(index=False)
)

print("\n========== STRUCTURAL DIVERSITY ==========\n")

print("Unique space groups:", df.spacegroup_number.nunique())
print("\nMost common space groups:")
print(df.spacegroup_number.value_counts().head(15))

print("\n========== BAND GAPS ==========\n")

print(df.band_gap.describe())

print("\n========== COMPOSITIONAL COVERAGE ==========\n")

print("Ag fraction range:",
      df.Ag_fraction.min(), df.Ag_fraction.max())

print("Sn fraction range:",
      df.Sn_fraction.min(), df.Sn_fraction.max())

print("Se fraction range:",
      df.Se_fraction.min(), df.Se_fraction.max())

print("\n========== OUTPUT ==========\n")

print("Materials with missing hull energies:",
      df.energy_above_hull.isna().sum())

print("Materials with missing band gaps:",
      df.band_gap.isna().sum())

print("\nDiagnostic complete.")
