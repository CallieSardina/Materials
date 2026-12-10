#!/usr/bin/env python3
"""
Stage 5: ground truth.

Subcommands
  dft-prepare   5.1  VASP inputs with ONE consistent functional for candidates, known ternaries
                     and all reference phases (elements, binaries) of the chemical system, so
                     formation energies and hull distances are internally consistent.
  dft-analyze   5.1  parse finished runs, build the DFT hull, report energy above hull and
                     stabilization vs elements + binaries; compare with MP and ML values.
  disorder      5.2  random Ag/Sn arrangements of AgSnSe2 on the rock-salt lattice: ML energies
                     relative to ordered structures, a disorder temperature estimate, and where
                     the disordered configurations sit in the quotient space.
  xrd           5.3  simulated powder patterns for a candidate and its competing phases; with a
                     measured pattern, similarity scores and a non-negative multi-phase fit.

Examples
  python stage5_ground_truth.py dft-prepare --structures cands/*.cif known/*.cif --chemsys Ag-Sn-Se \
      --functional pbe --out dft_pbe
  python stage5_ground_truth.py dft-analyze --runs dft_pbe --ml-csv ml_values.csv --out dft_results
  python stage5_ground_truth.py disorder --rocksalt-cif SnSe_Fm-3m.cif --ordered-cifs AgSnSe2_R-3m.cif \
      AgSnSe2_P4mmm.cif --n-configs 40 --relaxer mattersim --out disorder
  python stage5_ground_truth.py xrd --cifs Ag4Sn3Se8.cif Ag2SnSe3.cif SnSe2.cif Ag8SnSe6.cif \
      --measured sample.xy --out xrd
"""
from __future__ import annotations

import argparse
import itertools
import json
import glob
from pathlib import Path

import numpy as np
import pandas as pd

KB = 8.617333e-5  # eV/K


def expand(paths, *, recursive=True, label="CIF input"):
    """Resolve CIF files from explicit files, directories, and shell-style globs.

    This deliberately rejects missing paths and non-CIF files rather than passing
    directory names (e.g. ``cands``) to pymatgen as if they were structure files.
    """
    out = []
    missing = []
    for raw in paths or []:
        token = str(raw)
        # Expand wildcard patterns even when the shell did not expand them.
        if any(ch in token for ch in "*?["):
            matches = [Path(x).expanduser() for x in glob.glob(str(Path(token).expanduser()), recursive=True)]
            if not matches:
                missing.append(token)
                continue
            for match in matches:
                if match.is_dir():
                    out.extend(match.rglob("*.cif") if recursive else match.glob("*.cif"))
                elif match.is_file() and match.suffix.lower() == ".cif":
                    out.append(match)
                else:
                    missing.append(str(match))
            continue

        p = Path(token).expanduser()
        if p.is_dir():
            out.extend(p.rglob("*.cif") if recursive else p.glob("*.cif"))
        elif p.is_file() and p.suffix.lower() == ".cif":
            out.append(p)
        else:
            missing.append(token)

    # Deduplicate while preserving deterministic order.
    unique = sorted({x.resolve() for x in out if x.is_file()})
    if missing:
        raise SystemExit(
            f"{label}: these paths do not exist or are not CIF files: {missing}\n"
            f"Current working directory: {Path.cwd()}\n"
            "Pass an existing .cif file, a directory containing CIFs, or a glob such as 'cands/*.cif'."
        )
    if not unique:
        raise SystemExit(
            f"{label}: no .cif files were found for inputs {list(paths or [])}.\n"
            f"Current working directory: {Path.cwd()}\n"
            "Check the directory name and whether it contains CIF files."
        )
    return unique


# --------------------------------------------------------------------------
# 5.1 DFT
# --------------------------------------------------------------------------
def cmd_dft_prepare(a):
    from pymatgen.core import Structure
    from pymatgen.io.vasp.sets import MPRelaxSet, MPScanRelaxSet
    from qtools import mp_download
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    structure_files = expand(a.structures, label="dft-prepare --structures")
    print(f"Found {len(structure_files)} candidate/known CIF structures")
    items = [(f.stem, Structure.from_file(str(f)), "target") for f in structure_files]
    if a.chemsys:
        els = a.chemsys.split("-")
        systems = ["-".join(sorted(c)) for k in (1, 2) for c in itertools.combinations(els, k)]
        recs = mp_download(systems, out / "mp_cache.pkl", max_ehull=a.reference_ehull)
        items += [(f"ref_{r['material_id']}_{r['formula']}", r["structure"], "reference") for r in recs]
    Set = MPRelaxSet if a.functional == "pbe" else MPScanRelaxSet
    manifest = []
    for name, s, role in items:
        d = out / name
        vis = Set(s)
        try:
            vis.write_input(d)
            pot = "POTCAR"
        except Exception:  # POTCARs not configured for pymatgen: write a POTCAR.spec instead
            vis.write_input(d, potcar_spec=True)
            pot = "POTCAR.spec"
        manifest.append({"name": name, "role": role, "formula": s.composition.reduced_formula, "atoms": len(s),
                         "functional": a.functional, "potcar": pot})
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    (out / "run_all.sh").write_text("#!/bin/bash\nset -euo pipefail\n# Edit module loads / MPI launcher / VASP binary for styx.\n"
                                    "ROOT=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
                                    "for d in \"$ROOT\"/*/; do\n"
                                    "  [ -d \"$d\" ] || continue\n"
                                    "  (cd \"$d\" && mpirun vasp_std > vasp.out)\ndone\n")
    n_ref = sum(m["role"] == "reference" for m in manifest)
    print(f"Wrote {len(manifest)} {a.functional.upper()} input sets ({n_ref} reference phases) to {out}")
    if any(m["potcar"] == "POTCAR.spec" for m in manifest):
        print("POTCARs not found by pymatgen (set PMG_VASP_PSP_DIR); POTCAR.spec files list the required potentials.")


def cmd_dft_analyze(a):
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.io.vasp import Vasprun
    runs = sorted(Path(a.runs).glob("*/vasprun.xml"))
    if not runs:
        run_root = Path(a.runs).expanduser()
        raise SystemExit(
            f"No */vasprun.xml under {run_root.resolve()}.\n"
            "This stage only analyzes completed VASP calculations. First run dft-prepare, "
            "then execute the generated VASP jobs and confirm each calculation writes vasprun.xml."
        )
    entries, info = [], []
    for vr_path in runs:
        try:
            vr = Vasprun(str(vr_path), parse_dos=False, parse_eigen=False, parse_potcar_file=False)
            e = vr.get_computed_entry(inc_structure=True, entry_id=vr_path.parent.name)
            entries.append(e)
            info.append({"name": vr_path.parent.name, "converged": vr.converged, "formula": e.composition.reduced_formula})
        except Exception as exc:
            info.append({"name": vr_path.parent.name, "converged": False, "error": repr(exc)[:200]})
    if a.compatibility:
        from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
        entries = MaterialsProject2020Compatibility().process_entries(entries)
    if not entries:
        raise SystemExit(
            f"Found {len(runs)} vasprun.xml file(s), but none produced a usable computed entry. "
            "Inspect the VASP outputs and convergence/errors before building the phase diagram."
        )
    pdg = PhaseDiagram(entries)
    binaries = [e for e in entries if len(e.composition.elements) < 3]
    pd_bin = PhaseDiagram(binaries) if binaries else None
    rows = []
    for e in entries:
        r = {"name": e.entry_id, "formula": e.composition.reduced_formula,
             "dft_e_above_hull_meV": 1000 * pdg.get_e_above_hull(e),
             "dft_formation_energy_eV_per_atom": pdg.get_form_energy_per_atom(e)}
        if pd_bin is not None and len(e.composition.elements) == 3:
            r["dft_vs_binaries_meV"] = 1000 * pd_bin.get_decomp_and_e_above_hull(e, allow_negative=True)[1]
        rows.append(r)
    df = pd.DataFrame(rows).merge(pd.DataFrame(info), on=["name", "formula"], how="left")
    if a.ml_csv:
        df = df.merge(pd.read_csv(a.ml_csv), on="formula", how="left")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "dft_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.sort_values("dft_e_above_hull_meV").to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    if (~df.converged.fillna(False)).any():
        print("\nWARNING: some runs did not converge; see the 'converged' column.")


# --------------------------------------------------------------------------
# 5.2 disorder
# --------------------------------------------------------------------------
def rocksalt_supercell(rocksalt_cif, a_latt, size):
    from pymatgen.core import Lattice, Structure
    if rocksalt_cif:
        cif_path = Path(rocksalt_cif).expanduser()
        if not cif_path.is_file():
            raise SystemExit(
                f"--rocksalt-cif file not found: {cif_path}\n"
                f"Current working directory: {Path.cwd()}\n"
                "Provide the correct CIF path, or omit --rocksalt-cif to use the ideal Fm-3m "
                "rock-salt reference generated from --lattice."
            )
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        s = SpacegroupAnalyzer(Structure.from_file(str(cif_path)), symprec=0.1).get_conventional_standard_structure()
    else:
        s = Structure.from_spacegroup("Fm-3m", Lattice.cubic(a_latt), ["Sn", "Se"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s.make_supercell([size] * 3)
    return s


def cation_shells(s, cation_idx, n_shells=3):
    d = s.distance_matrix[np.ix_(cation_idx, cation_idx)]
    vals = np.unique(np.round(d[d > 1e-6], 3))[:n_shells]
    return [np.argwhere(np.isclose(np.round(d, 3), v)) for v in vals]


def correlations(sigma, shells):
    return np.array([np.mean(sigma[p[:, 0]] * sigma[p[:, 1]]) for p in shells])


def cmd_disorder(a):
    from pymatgen.core import Structure
    from quotient_encoder import QuotientEncoder
    rng = np.random.default_rng(a.seed)
    base = rocksalt_supercell(a.rocksalt_cif, a.lattice, a.size)
    cations = np.array([i for i, sp in enumerate(base.species) if sp.symbol != "Se"])
    shells = cation_shells(base, cations)
    configs = []
    for k in range(a.n_configs * 5):  # oversample, then keep the requested number (half the most SQS-like)
        sigma = np.ones(len(cations)); sigma[rng.choice(len(cations), len(cations) // 2, replace=False)] = -1
        s = base.copy()
        for c, sg in zip(cations, sigma):
            s.replace(int(c), "Ag" if sg < 0 else "Sn")
        configs.append({"structure": s, "pair_correlations": correlations(sigma, shells)})
    for c in configs:
        c["sqs_score"] = float(np.sum(c["pair_correlations"] ** 2))
    configs.sort(key=lambda c: c["sqs_score"])
    keep = configs[:a.n_configs // 2] + [configs[i] for i in rng.choice(np.arange(a.n_configs // 2, len(configs)),
                                                                        a.n_configs - a.n_configs // 2, replace=False)]
    for i, c in enumerate(keep):
        c["kind"] = "SQS-like" if i < a.n_configs // 2 else "random"
    ordered_files = expand(a.ordered_cifs, label="disorder --ordered-cifs") if a.ordered_cifs else []
    ordered = [{"structure": Structure.from_file(str(f)), "kind": f"ordered:{f.stem}"} for f in ordered_files]
    allc = ordered + keep
    if a.relaxer != "none":
        from qtools import load_calculator, relax
        calc = load_calculator(a.relaxer, a.device)
        for c in allc:
            c["relaxed"], c["e"], _ = relax(c["structure"], calc, steps=a.steps)
    enc = QuotientEncoder("O3")
    Z = np.array([enc.embed(c.get("relaxed", c["structure"])) for c in allc])
    rows = []
    e_ord = min((c["e"] for c in ordered if "e" in c), default=None)
    for c, z in zip(allc, Z):
        r = {"kind": c["kind"], "atoms": len(c["structure"]),
             "pair_corr_shell1": float(c["pair_correlations"][0]) if "pair_correlations" in c else np.nan,
             "sqs_score": c.get("sqs_score", np.nan)}
        if "e" in c:
            r["energy_eV_per_atom"] = c["e"]
            if e_ord is not None:
                r["dE_vs_best_ordered_meV_per_atom"] = 1000 * (c["e"] - e_ord)
        if ordered:
            r["quotient_distance_to_nearest_ordered"] = float(min(np.linalg.norm(z - Z[j]) for j in range(len(ordered))))
        rows.append(r)
    df = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "disorder.csv", index=False)
    summary = {"configs": len(keep), "supercell_atoms": len(base)}
    if "dE_vs_best_ordered_meV_per_atom" in df:
        dis = df[~df.kind.str.startswith("ordered")]
        s_conf = 0.5 * KB * np.log(2)  # ideal mixing on the cation half of the atoms, per atom
        dE = dis["dE_vs_best_ordered_meV_per_atom"] / 1000
        summary.update({"dE_median_meV_per_atom": float(1000 * dE.median()), "dE_min_meV_per_atom": float(1000 * dE.min()),
                        "disorder_temperature_estimate_K": float(dE.median() / s_conf),
                        "note": "T* = dE / (0.5 kB ln 2): temperature above which ideal mixing entropy outweighs the "
                                "ordering energy; an upper-bound style estimate (ignores short-range order and vibrations)."})
    if ordered:
        dis = df[~df.kind.str.startswith("ordered")]
        D_ord = np.linalg.norm(Z[:len(ordered), None] - Z[None, :len(ordered)], axis=-1)
        summary["quotient_distance_disordered_to_ordered_median"] = float(dis.quotient_distance_to_nearest_ordered.median())
        summary["quotient_distance_between_ordered"] = D_ord[np.triu_indices(len(ordered), 1)].tolist()
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


# --------------------------------------------------------------------------
# 5.3 XRD
# --------------------------------------------------------------------------
def profile(pattern, grid, fwhm):
    sig = fwhm / 2.3548
    y = np.zeros_like(grid)
    for x, h in zip(pattern.x, pattern.y):
        y += h * np.exp(-0.5 * ((grid - x) / sig) ** 2)
    return y / (y.max() + 1e-12)


def cmd_xrd(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.core import Structure
    from scipy.optimize import nnls
    calc = XRDCalculator(wavelength=a.wavelength)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = expand(a.cifs, label="xrd --cifs")
    print(f"Simulating XRD for {len(files)} CIF phase(s)")
    pats = {f.stem: calc.get_pattern(Structure.from_file(str(f)), two_theta_range=(a.tmin, a.tmax)) for f in files}
    for name, p in pats.items():
        pd.DataFrame({"two_theta": p.x, "intensity": p.y, "hkl": [str(h[0]["hkl"]) for h in p.hkls]}).to_csv(out / f"{name}_peaks.csv", index=False)
    if a.measured:
        measured_path = Path(a.measured).expanduser()
        if not measured_path.is_file():
            raise SystemExit(f"Measured XRD file not found: {measured_path.resolve()}")
        meas = np.loadtxt(measured_path, comments=("#", "'", "!"))
        if meas.ndim != 2 or meas.shape[1] < 2:
            raise SystemExit("Measured XRD input must contain at least two columns: 2theta and intensity.")
        grid, y = meas[:, 0], meas[:, 1]
        m = (grid >= a.tmin) & (grid <= a.tmax); grid, y = grid[m], y[m]
        if grid.size == 0:
            raise SystemExit("Measured XRD file has no points inside the requested 2theta range.")
        y = np.clip(y - np.percentile(y, 5), 0, None)
        ymax = float(y.max())
        if not np.isfinite(ymax) or ymax <= 0:
            raise SystemExit("Measured XRD intensities are all zero/non-finite in the selected range.")
        y /= ymax
    else:
        grid, y = np.linspace(a.tmin, a.tmax, 4000), None
    P = np.array([profile(p, grid, a.fwhm) for p in pats.values()])
    fig, ax = plt.subplots(len(pats) + (y is not None), 1, figsize=(10, 1.6 * (len(pats) + 1)), sharex=True)
    ax = np.atleast_1d(ax)
    k = 0
    if y is not None:
        cos = P @ y / (np.linalg.norm(P, axis=1) * np.linalg.norm(y))
        A = np.vstack([P, np.ones_like(grid), (grid - grid.mean()) / np.ptp(grid)]).T
        w, _ = nnls(A, y)
        fit = A @ w
        rwp = float(np.sqrt(((y - fit) ** 2).sum() / (y ** 2).sum()))
        res = pd.DataFrame({"phase": list(pats), "cosine_similarity": cos, "nnls_scale": w[:len(pats)]})
        res["scale_fraction"] = res.nnls_scale / res.nnls_scale.sum()
        res.sort_values("cosine_similarity", ascending=False).to_csv(out / "phase_match.csv", index=False)
        print(res.sort_values("cosine_similarity", ascending=False).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"multi-phase fit R_wp = {rwp:.3f} (scale fractions are not weight fractions)")
        ax[0].plot(grid, y, "k", lw=0.8, label="measured"); ax[0].plot(grid, fit, "r", lw=0.8, label="fit")
        ax[0].legend(frameon=False, fontsize=8); k = 1
    for i, (name, p) in enumerate(pats.items()):
        ax[k + i].vlines(p.x, 0, p.y / 100, color="#347CC4", lw=1)
        ax[k + i].plot(grid, P[i], color="#074E6A", lw=0.6, alpha=0.6)
        ax[k + i].text(0.01, 0.75, name, transform=ax[k + i].transAxes, fontsize=9)
        ax[k + i].set_yticks([])
    ax[-1].set_xlabel(f"2θ (degrees, λ = {a.wavelength})")
    fig.tight_layout(); fig.savefig(out / "xrd.png", dpi=160)
    print(f"Simulated patterns and plot written to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dft-prepare"); p.add_argument("--structures", nargs="+", required=True)
    p.add_argument("--chemsys", default=None, help="add MP element/binary references for this system")
    p.add_argument("--reference-ehull", type=float, default=0.05)
    p.add_argument("--functional", choices=["pbe", "r2scan"], default="pbe"); p.add_argument("--out", default="dft_inputs")
    q = sub.add_parser("dft-analyze"); q.add_argument("--runs", required=True)
    q.add_argument("--compatibility", action="store_true", help="apply MP2020 corrections (PBE runs only)")
    q.add_argument("--ml-csv", default=None, help="CSV keyed by formula with ML/MP values to compare"); q.add_argument("--out", default="dft_results")
    d = sub.add_parser("disorder"); d.add_argument("--rocksalt-cif", default=None)
    d.add_argument("--lattice", type=float, default=5.8, help="rock-salt lattice constant if no CIF (A)")
    d.add_argument("--size", type=int, default=2); d.add_argument("--n-configs", type=int, default=30)
    d.add_argument("--ordered-cifs", nargs="*"); d.add_argument("--relaxer", default="mattersim", choices=["mattersim", "chgnet", "none"])
    d.add_argument("--steps", type=int, default=300); d.add_argument("--device", default="auto")
    d.add_argument("--seed", type=int, default=0); d.add_argument("--out", default="disorder")
    x = sub.add_parser("xrd"); x.add_argument("--cifs", nargs="+", required=True); x.add_argument("--measured", default=None)
    x.add_argument("--wavelength", default="CuKa"); x.add_argument("--tmin", type=float, default=10.0); x.add_argument("--tmax", type=float, default=80.0)
    x.add_argument("--fwhm", type=float, default=0.15); x.add_argument("--out", default="xrd")
    a = ap.parse_args()
    {"dft-prepare": cmd_dft_prepare, "dft-analyze": cmd_dft_analyze, "disorder": cmd_disorder, "xrd": cmd_xrd}[a.cmd](a)


if __name__ == "__main__":
    main()
