"""
qtools: Materials Project download (cached), ML relaxation and convex-hull utilities
shared by stages 1, 4 and 5.
"""
from __future__ import annotations

import itertools
import os
import pickle
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

FOCUS_ELEMENTS = ("Ag", "Cu", "Ge", "Sn", "Pb", "Se", "Te")
FOCUS_TERNARIES = [f"{a}-{b}-{c}" for a, b, c in itertools.product(("Ag", "Cu"), ("Ge", "Sn", "Pb"), ("Se", "Te"))]


def chemical_systems(elements=None, ternaries=None, max_order=3):
    """All chemical systems (elements, binaries, ternaries) spanned by `ternaries`
    (default: the 12 focus systems), or every system of order <= max_order over `elements`."""
    systems = set()
    if elements:
        els = sorted(set(elements))
        for k in range(1, max_order + 1):
            for c in itertools.combinations(els, k):
                systems.add("-".join(sorted(c)))
    for t in (ternaries if ternaries is not None else ([] if elements else FOCUS_TERNARIES)):
        els = t.split("-")
        for k in (1, 2, 3):
            for c in itertools.combinations(els, k):
                systems.add("-".join(sorted(c)))
    return sorted(systems, key=lambda x: (x.count("-"), x))


def norm_sys(name: str) -> str:
    """Canonical chemical-system name: elements sorted alphabetically (Ag-Se-Sn)."""
    return "-".join(sorted(name.split("-")))


def mp_download(systems, cache: Path, max_ehull=None, api_key=None):
    """Download structures and properties for `systems`; cached as a pickle."""
    systems = [norm_sys(x) for x in systems]
    cache = Path(cache)
    if cache.exists():
        with open(cache, "rb") as f:
            data = pickle.load(f)
        missing = [s for s in systems if s not in data["systems"]]
        if not missing:
            return _filter(data["records"], systems, max_ehull)
    else:
        data, missing = {"systems": [], "records": []}, list(systems)
    from mp_api.client import MPRester
    from pymatgen.core import Structure
    key = api_key or os.environ.get("MP_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set MP_API_KEY")
    fields = ["material_id", "formula_pretty", "chemsys", "nelements", "structure", "energy_above_hull",
              "formation_energy_per_atom", "band_gap", "theoretical", "symmetry"]
    seen = {r["material_id"] for r in data["records"]}
    with MPRester(key, use_document_model=False) as mpr:
        for sysname in missing:
            docs = mpr.materials.summary.search(chemsys=sysname, fields=fields, deprecated=False)
            for d in docs:
                mid = str(d.get("material_id"))
                if mid in seen or d.get("structure") is None:
                    continue
                st = d["structure"]
                st = st if isinstance(st, Structure) else Structure.from_dict(st)
                sym = d.get("symmetry") or {}
                data["records"].append({
                    "material_id": mid, "formula": st.composition.reduced_formula,
                    "chemsys": norm_sys("-".join(el.symbol for el in st.composition.elements)),
                    "nelements": int(d.get("nelements") or len(st.composition.elements)),
                    "structure": st, "energy_above_hull": d.get("energy_above_hull"),
                    "formation_energy_per_atom": d.get("formation_energy_per_atom"),
                    "band_gap": d.get("band_gap"), "theoretical": d.get("theoretical"),
                    "spacegroup": (sym.get("number") if isinstance(sym, dict) else getattr(sym, "number", None))})
                seen.add(mid)
            data["systems"].append(sysname)
            print(f"  {sysname}: {len(docs)} entries")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(data, f)
    return _filter(data["records"], systems, max_ehull)


def _filter(records, systems, max_ehull):
    keep = {norm_sys(x) for x in systems}
    out = [r for r in records if r["chemsys"] in keep]
    if max_ehull is not None:
        out = [r for r in out if r["energy_above_hull"] is None or r["energy_above_hull"] <= max_ehull]
    return out


# --------------------------------------------------------------------------
# Relaxation
# --------------------------------------------------------------------------
def load_calculator(name="mattersim", device="auto", checkpoint="MatterSim-v1.0.0-5M.pth"):
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "mattersim":
        from mattersim.forcefield import MatterSimCalculator
        return MatterSimCalculator(load_path=checkpoint, device=device)
    if name == "chgnet":
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
        return CHGNetCalculator(CHGNet.load(), use_device=device)
    raise ValueError(name)


def relax(structure, calc, fmax=0.05, steps=500, optimizer="FIRE"):
    from ase.optimize import BFGS, FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    try:
        from ase.filters import FrechetCellFilter as CellFilter
    except ImportError:
        from ase.constraints import ExpCellFilter as CellFilter
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    filt = CellFilter(atoms)
    opt = {"FIRE": FIRE, "BFGS": BFGS}[optimizer](filt, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    f = filt.get_forces()
    e = float(atoms.get_potential_energy()) / len(atoms)
    return AseAtomsAdaptor.get_structure(atoms), e, {
        "steps": int(opt.nsteps), "final_fmax": float(np.sqrt((f ** 2).sum(1)).max()),
        "converged": bool(np.sqrt((f ** 2).sum(1)).max() <= fmax)}


def single_point(structure, calc):
    from pymatgen.io.ase import AseAtomsAdaptor
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    return float(atoms.get_potential_energy()) / len(atoms)


# --------------------------------------------------------------------------
# Hulls
# --------------------------------------------------------------------------
def e_above_hull(entries_for_hull, entries_to_score):
    """PDEntry lists in; energy above the hull of the first list for each entry of the second."""
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    pd_ = PhaseDiagram(list(entries_for_hull))
    return np.array([pd_.get_decomp_and_e_above_hull(e, allow_negative=True)[1] for e in entries_to_score])


def pdentry(structure, energy_per_atom, name):
    from pymatgen.analysis.phase_diagram import PDEntry
    return PDEntry(structure.composition, energy_per_atom * len(structure), name=str(name))
