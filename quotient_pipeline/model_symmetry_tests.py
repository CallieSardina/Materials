#!/usr/bin/env python3
"""
Symmetry tests for pretrained crystal models: CHGNet, MatterSim and CrystaLLM.

Runs the same experiments as quotient_encoder.py on each model's internal
representations, layer by layer, so you can see where (and whether) a model
reaches the quotient by description symmetries:

  1. Equivariance defect per layer (the paper's normalized displacement, with the
     trivial representation, since these readouts should be invariant):
         defect_l(T) = E_x ||z_l(Tx) - z_l(x)||^2 / E_x ||z_l(x) - E z_l||^2
     for T in {rotation, origin shift, atom order, cell basis, supercell, all combined}.
     Graph models also get a node-level defect for the changes whose atom mapping is
     known (rotation, origin shift, atom order).
  2. Information retained: distances between different crystals compared with the
     model's own description noise. Pairs closer than that noise cannot be told apart.
  3. Handedness: change under the inversion image, for chiral vs achiral crystals.
  4. Orbits: do per-atom features take one value per Wyckoff orbit?

Models (pick with --models):
  quotient   reference encoder from quotient_encoder.py (no extra dependencies)
  file       file-level features (cell parameters, atom count, CIF length): a
             deliberately non-invariant baseline
  chgnet     pip install chgnet
  mattersim  pip install mattersim
  crystallm  the CrystaLLM repository installed as the `crystallm` package, plus a
             checkpoint (--crystallm-ckpt). Two variants run: CIFs written with
             symmetry (symprec=0.1, CrystaLLM's own preprocessing, which canonicalizes
             the setting) and raw CIFs as given.

Layer capture for CHGNet and MatterSim uses forward hooks on every child of every
torch ModuleList, keeping outputs that are per-atom feature matrices
(first dimension = number of atoms). This avoids depending on internal attribute
names, which differ between versions. Bond- and angle-level outputs are skipped
automatically because their first dimension differs.

If your CrystaLLM setup differs (tokenizer, preprocessing or pooling), pass
--crystallm-embed-fn path/to/file.py:function. The function receives a pymatgen
Structure and must return {layer_name: 1-D numpy array}.

Example:
  python model_symmetry_tests.py \\
      --cif-dir Ag_Sn_Se_Analysis/Discovery_Experiments/relaxed_cifs \\
      --models quotient,file,chgnet,mattersim,crystallm \\
      --crystallm-ckpt /path/to/your/crystallm/ckpt.pt --device cuda
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import re
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from quotient_encoder import (DESCRIPTION_CHANGES, SOHNCKE, QuotientEncoder, count_distinct_rows,
                              describe, description_features, load_structures, orbit_count)

warnings.filterwarnings("ignore")
NODE_LEVEL_CHANGES = ("rotation", "origin shift", "atom order")


# --------------------------------------------------------------------------
# Generic torch hook capture
# --------------------------------------------------------------------------
class AtomLayerCapture:
    """Forward hooks on every child of every nn.ModuleList. Keeps outputs (or the first
    element of a tuple/list output) that are 2-D tensors with one row per atom."""

    def __init__(self, module):
        import torch
        self.torch = torch
        self.handles, self.records, self.n_atoms, self.counter = [], {}, None, 0
        for list_name, mod in module.named_modules():
            if isinstance(mod, torch.nn.ModuleList):
                for idx, child in enumerate(mod):
                    name = f"{list_name}.{idx}" if list_name else str(idx)
                    self.handles.append(child.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(_module, _inputs, output):
            cands = output if isinstance(output, (tuple, list)) else [output]
            for t in cands:
                if isinstance(t, self.torch.Tensor) and t.ndim == 2 and t.shape[0] == self.n_atoms:
                    if name not in self.records:
                        self.counter += 1
                    self.records[name] = (self.records.get(name, (self.counter, None))[0],
                                          t.detach().float().cpu().numpy().copy())
                    break
        return fn

    def run(self, n_atoms, fn):
        self.records, self.n_atoms, self.counter = {}, n_atoms, 0
        fn()
        ordered = sorted(self.records.items(), key=lambda kv: kv[1][0])  # execution order
        return OrderedDict((k, v[1]) for k, v in ordered)

    def close(self):
        for h in self.handles:
            h.remove()


def find_torch_module(obj, depth=0):
    import torch
    if isinstance(obj, torch.nn.Module):
        return obj
    if depth > 3:
        return None
    for attr in ("potential", "model", "net", "module"):
        if hasattr(obj, attr):
            found = find_torch_module(getattr(obj, attr), depth + 1)
            if found is not None:
                return found
    for v in getattr(obj, "__dict__", {}).values():
        if isinstance(v, torch.nn.Module):
            return v
    return None


def pooled(layers: "OrderedDict[str, np.ndarray]"):
    """Per-atom layers -> structure-level vectors by mean over atoms (invariant to atom
    order and to supercells, so any remaining defect comes from the model itself)."""
    return OrderedDict((k, v.mean(0)) for k, v in layers.items())


# --------------------------------------------------------------------------
# Model wrappers: run(structure) -> (OrderedDict layer -> vector, node features or None)
# --------------------------------------------------------------------------
class QuotientModel:
    name = "Quotient encoder (reference)"

    def __init__(self, group="SO3"):
        self.enc = QuotientEncoder(group)

    def run(self, s):
        z, h = self.enc.embed(s, return_nodes=True)
        layers = OrderedDict((k, v.mean(0)) for k, v in self.enc.last_layers.items())
        layers["readout"] = z
        return layers, h


class FileFeatureModel:
    name = "File-level features (baseline)"

    def run(self, s):
        return OrderedDict([("file features", description_features(s))]), None


class CHGNetModel:
    name = "CHGNet"

    def __init__(self, device="cpu"):
        from chgnet.model import CHGNet
        self.model = CHGNet.load()
        try:
            self.model = self.model.to(device)
        except Exception:
            pass
        self.model.eval()
        self.cap = AtomLayerCapture(self.model)

    def run(self, s):
        out = {}

        def fwd():
            out.update(self.model.predict_structure(s, task="e", return_atom_feas=True,
                                                    return_crystal_feas=True))
        layers = self.cap.run(len(s), fwd)
        vecs = pooled(layers)
        if "crystal_fea" in out:
            vecs["crystal_fea (model readout)"] = np.asarray(out["crystal_fea"]).ravel()
        nodes = np.asarray(out["atom_fea"]) if "atom_fea" in out else (next(reversed(layers.values())) if layers else None)
        return vecs, nodes


class MatterSimModel:
    name = "MatterSim"

    def __init__(self, checkpoint="MatterSim-v1.0.0-5M.pth", device="cpu"):
        import torch
        from mattersim.forcefield import MatterSimCalculator
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.calc = MatterSimCalculator(load_path=checkpoint, device=device)
        module = find_torch_module(self.calc)
        if module is None:
            raise RuntimeError("Could not find the torch module inside MatterSimCalculator; "
                               "set MatterSimModel.module by hand.")
        self.cap = AtomLayerCapture(module)

    def run(self, s):
        from pymatgen.io.ase import AseAtomsAdaptor
        atoms = AseAtomsAdaptor.get_atoms(s)
        atoms.calc = self.calc
        layers = self.cap.run(len(s), lambda: atoms.get_potential_energy())
        if not layers:
            raise RuntimeError("No per-atom layer outputs captured from MatterSim; check AtomLayerCapture.")
        return pooled(layers), next(reversed(layers.values()))


class CrystaLLMModel:
    """Hidden states of every transformer block, pooled over tokens. Long CIFs are split
    into context-size windows and pooled vectors are averaged, weighted by window length."""

    def __init__(self, ckpt, device="cpu", canonical=True, pooling="mean", symprec=0.1):
        import torch
        from crystallm import GPT, GPTConfig, CIFTokenizer
        self.torch, self.device, self.canonical, self.pooling, self.symprec = torch, device, canonical, pooling, symprec
        ck = torch.load(ckpt, map_location=device)
        model = GPT(GPTConfig(**ck["model_args"]))
        state = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
        model.load_state_dict(state)
        self.model = model.to(device).eval()
        self.block_size = ck["model_args"].get("block_size", 1024)
        self.tok = CIFTokenizer()
        self.name = f"CrystaLLM ({'symmetrized CIF' if canonical else 'raw CIF'}, {pooling} pooling)"
        self.blocks = list(self.model.transformer.h)
        self._hidden = {}
        self.handles = [b.register_forward_hook(self._hook(f"block {i}")) for i, b in enumerate(self.blocks)]
        self.handles.append(self.model.transformer.drop.register_forward_hook(self._hook("token + position embedding")))

    def _hook(self, name):
        def fn(_m, _i, out):
            self._hidden[name] = out.detach().float().cpu().numpy()[0]  # (T, C)
        return fn

    def cif_text(self, s):
        from pymatgen.io.cif import CifWriter
        text = str(CifWriter(s, symprec=self.symprec if self.canonical else None))
        try:  # CrystaLLM's own preprocessing helpers, if available in this version
            import crystallm
            for fname in ("replace_data_formula_with_nonreduced_formula", "semisymmetrize_cif",
                          "add_atomic_props_block", "round_numbers"):
                f = getattr(crystallm, fname, None)
                if f is not None:
                    try:
                        text = f(text)
                    except Exception:
                        pass
        except ImportError:
            pass
        return re.sub(r"(\d+\.\d{4})\d+", r"\1", text)  # 4 decimals, as in CrystaLLM training data

    def run(self, s):
        ids = self.tok.encode(self.tok.tokenize_cif(self.cif_text(s)))
        acc, total = OrderedDict(), 0
        for start in range(0, len(ids), self.block_size):
            chunk = ids[start:start + self.block_size]
            self._hidden = {}
            with self.torch.no_grad():
                self.model(self.torch.tensor([chunk], device=self.device))
            for name in ["token + position embedding"] + [f"block {i}" for i in range(len(self.blocks))]:
                h = self._hidden[name]
                v = h.mean(0) if self.pooling == "mean" else h[-1]
                acc[name] = acc.get(name, 0) + v * len(chunk)
            total += len(chunk)
        return OrderedDict((k, v / total) for k, v in acc.items()), None


class CustomEmbedModel:
    def __init__(self, spec, name="CrystaLLM (custom embedding function)"):
        path, fn = spec.split(":")
        mod_spec = importlib.util.spec_from_file_location("custom_embed", path)
        mod = importlib.util.module_from_spec(mod_spec); mod_spec.loader.exec_module(mod)
        self.fn, self.name = getattr(mod, fn), name

    def run(self, s):
        return OrderedDict(self.fn(s)), None


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def build_variants(structs, seed):
    """Same description changes for every model."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    rng = np.random.default_rng(seed)
    variants = {}
    for k, s in structs.items():
        v = {"original": (s, None)}
        for kind in DESCRIPTION_CHANGES:
            if kind in NODE_LEVEL_CHANGES:  # keep the atom mapping for node-level defects
                if kind == "atom order":
                    perm = rng.permutation(len(s))
                    from pymatgen.core import Structure
                    v[kind] = (Structure(s.lattice, [s.species[i] for i in perm], s.frac_coords[perm]), perm)
                else:
                    v[kind] = (describe(s, kind, rng), np.arange(len(s)))
            else:
                v[kind] = (describe(s, kind, rng), None)
        sga = SpacegroupAnalyzer(s, symprec=0.1)
        ref = sga.get_refined_structure()
        v["refined"] = (ref, None)
        v["refined mirror"] = (describe(ref, "mirror", rng), None)
        variants[k] = {"variants": v, "sg": sga.get_space_group_number(),
                       "spacegroup": sga.get_space_group_symbol(),
                       "orbits_full": orbit_count(ref), "orbits_proper": orbit_count(ref, proper_only=True)}
    return variants


def evaluate(model, variants, matched_pairs, out_dir):
    names = list(variants)
    emb = {k: {} for k in names}
    nodes = {k: {} for k in names}
    failures = []
    for k in names:
        for vname, (s, _) in variants[k]["variants"].items():
            try:
                layers, h = model.run(s)
                emb[k][vname], nodes[k][vname] = layers, h
            except Exception as exc:
                failures.append({"structure": k, "variant": vname, "error": repr(exc)[:300]})
    if failures:
        pd.DataFrame(failures).to_csv(out_dir / "failures.csv", index=False)
        print(f"  {len(failures)} forward passes failed; see failures.csv")
    ok = [k for k in names if all(v in emb[k] for v in variants[k]["variants"])]
    if not ok:
        raise RuntimeError(f"{model.name}: no structure ran successfully")
    layer_names = list(emb[ok[0]]["original"].keys())

    # 1. layerwise defect ------------------------------------------------
    rows = []
    for li, layer in enumerate(layer_names):
        Z0 = np.array([emb[k]["original"][layer] for k in ok])
        var = np.mean(np.sum((Z0 - Z0.mean(0)) ** 2, axis=1)) + 1e-30
        for change in DESCRIPTION_CHANGES:
            Zc = np.array([emb[k][change][layer] for k in ok])
            rows.append({"layer_index": li, "layer": layer, "change": change, "level": "structure",
                         "defect": float(np.mean(np.sum((Zc - Z0) ** 2, axis=1)) / var)})
    if nodes[ok[0]]["original"] is not None:
        H0 = np.concatenate([nodes[k]["original"] for k in ok])
        hvar = np.mean(np.sum((H0 - H0.mean(0)) ** 2, axis=1)) + 1e-30
        for change in NODE_LEVEL_CHANGES:
            diffs = []
            for k in ok:
                h0, hc = nodes[k]["original"], nodes[k][change]
                perm = variants[k]["variants"][change][1]
                diffs.append(np.sum((hc - h0[perm]) ** 2, axis=1))
            rows.append({"layer_index": len(layer_names) - 1, "layer": "final per-atom features", "change": change,
                         "level": "node", "defect": float(np.mean(np.concatenate(diffs)) / hvar)})
    defect = pd.DataFrame(rows)
    defect.to_csv(out_dir / "layerwise_defect.csv", index=False)

    # 2-4 on the final layer ---------------------------------------------
    final = layer_names[-1]
    Z0 = np.array([emb[k]["original"][final] for k in ok])
    D = np.linalg.norm(Z0[:, None] - Z0[None], axis=-1)
    scale = np.median(D[np.triu_indices(len(ok), 1)]) + 1e-30
    noise = max(np.linalg.norm(emb[k][c][final] - emb[k]["original"][final]) for k in ok for c in DESCRIPTION_CHANGES) / scale
    idx = {k: i for i, k in enumerate(ok)}
    distinct = [D[idx[a], idx[b]] / scale for a, b in itertools.combinations(ok, 2) if frozenset((a, b)) not in matched_pairs]
    distinct = np.array(distinct)

    chir = []
    for k in ok:
        z_ref, z_mir = emb[k]["refined"][final], emb[k]["refined mirror"][final]
        chir.append({"structure": k, "spacegroup": variants[k]["spacegroup"], "chiral": variants[k]["sg"] in SOHNCKE,
                     "mirror_change": float(np.linalg.norm(z_mir - z_ref) / scale)})
    chir = pd.DataFrame(chir)
    chir.to_csv(out_dir / "chirality.csv", index=False)

    orb = []
    if nodes[ok[0]]["refined"] is not None:
        for k in ok:
            n_distinct = count_distinct_rows(np.asarray(nodes[k]["refined"]), rel_tol=1e-4)
            orb.append({"structure": k, "orbits_full_group": variants[k]["orbits_full"],
                        "orbits_proper_subgroup": variants[k]["orbits_proper"], "distinct_node_features": n_distinct})
        pd.DataFrame(orb).to_csv(out_dir / "orbits.csv", index=False)
    orb = pd.DataFrame(orb)

    final_defect = defect[(defect.level == "structure") & (defect.layer == final)]
    summary = {
        "model": model.name,
        "structures_evaluated": len(ok),
        "final_layer": final,
        "max_final_defect_over_description_changes": float(final_defect.defect.max()),
        "worst_description_change": final_defect.sort_values("defect").iloc[-1].change,
        "description_noise_rel": float(noise),
        "min_distance_between_distinct_crystals_rel": float(distinct.min()),
        "distinct_pairs_within_description_noise": int((distinct <= noise).sum()),
        "distinct_pairs_total": int(len(distinct)),
        "mirror_change_chiral_min": float(chir[chir.chiral].mirror_change.min()) if chir.chiral.any() else None,
        "mirror_change_chiral_max": float(chir[chir.chiral].mirror_change.max()) if chir.chiral.any() else None,
        "mirror_change_achiral_max": float(chir[~chir.chiral].mirror_change.max()),
    }
    if len(orb):
        summary["nodes_match_full_group_orbits"] = float((orb.orbits_full_group == orb.distinct_node_features).mean())
        summary["nodes_match_proper_subgroup_orbits"] = float((orb.orbits_proper_subgroup == orb.distinct_node_features).mean())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return defect, summary


def plot(all_defects, summaries, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(all_defects)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False)
    colors = dict(zip(DESCRIPTION_CHANGES, ["#347CC4", "#3E9C8C", "#7E6BB0", "#D39B5A", "#FD6148", "#074E6A"]))
    for ax, (name, d) in zip(axes[0], all_defects.items()):
        d = d[d.level == "structure"]
        for change in DESCRIPTION_CHANGES:
            g = d[d.change == change].sort_values("layer_index")
            ax.plot(g.layer_index, np.maximum(g.defect, 1e-22), marker="o", ms=4, color=colors[change], label=change)
        layers = d.drop_duplicates("layer_index").sort_values("layer_index")
        ax.set_xticks(layers.layer_index)
        ax.set_xticklabels([l if len(l) <= 18 else l[:16] + "…" for l in layers.layer], rotation=45, ha="right", fontsize=7)
        ax.set_xlim(layers.layer_index.min() - 0.5, layers.layer_index.max() + 0.5)
        ax.set_yscale("log"); ax.set_ylim(1e-22, 10)
        ax.set_title(name, fontsize=10)
        ax.axhspan(1e-22, 1e-10, color="#EEEEEE", zorder=0)
        ax.text(0.02, 0.03, "numerical noise (float32 ≈ 1e-12)", transform=ax.transAxes, fontsize=7, color="#888888")
    axes[0][0].set_ylabel("Equivariance defect\n(normalized displacement)")
    axes[0][-1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cif-dir", required=True)
    ap.add_argument("--out", default="model_symmetry_results")
    ap.add_argument("--models", default="quotient,file,chgnet,mattersim,crystallm")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mattersim-model", default="MatterSim-v1.0.0-5M.pth")
    ap.add_argument("--crystallm-ckpt", default=None)
    ap.add_argument("--crystallm-pooling", choices=["mean", "last"], default="mean")
    ap.add_argument("--crystallm-embed-fn", default=None, help="path.py:function returning {layer: vector}")
    ap.add_argument("--max-structures", type=int, default=None, help="quick test on a subset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from pymatgen.analysis.structure_matcher import StructureMatcher
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cif_dir = Path(args.cif_dir).expanduser().resolve()
    n_cif = len(list(cif_dir.glob("*.cif"))) if cif_dir.is_dir() else 0
    if n_cif == 0:
        raise SystemExit(f"No .cif files found in {cif_dir} "
                         f"({'directory does not exist' if not cif_dir.is_dir() else 'directory is empty of .cif files'}). "
                         "Point --cif-dir at the folder of relaxed CIFs, e.g. "
                         "Ag_Sn_Se_Analysis/Discovery_Experiments/relaxed_cifs")
    structs = load_structures(cif_dir)
    if not structs:
        raise SystemExit(f"Found {n_cif} .cif files in {cif_dir}, but none contain only Ag, Sn and Se. "
                         "Edit SPECIES in quotient_encoder.py for other chemical systems.")
    print(f"Reading CIFs from {cif_dir} ({n_cif} files, {len(structs)} usable)")
    if args.max_structures:
        structs = dict(list(structs.items())[:args.max_structures])
    print(f"{len(structs)} structures; building description variants ...")
    variants = build_variants(structs, args.seed)
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    matched = {frozenset((a, b)) for a, b in itertools.combinations(structs, 2)
               if structs[a].composition.reduced_formula == structs[b].composition.reduced_formula
               and sm.fit(structs[a], structs[b])}

    builders = {
        "quotient": lambda: [QuotientModel("SO3")],
        "file": lambda: [FileFeatureModel()],
        "chgnet": lambda: [CHGNetModel(args.device)],
        "mattersim": lambda: [MatterSimModel(args.mattersim_model, args.device)],
        "crystallm": lambda: ([CustomEmbedModel(args.crystallm_embed_fn)] if args.crystallm_embed_fn else
                              [CrystaLLMModel(args.crystallm_ckpt, args.device, canonical=True, pooling=args.crystallm_pooling),
                               CrystaLLMModel(args.crystallm_ckpt, args.device, canonical=False, pooling=args.crystallm_pooling)]),
    }
    all_defects, summaries = OrderedDict(), []
    for key in [m.strip() for m in args.models.split(",") if m.strip()]:
        if key == "crystallm" and not (args.crystallm_ckpt or args.crystallm_embed_fn):
            print("Skipping crystallm: pass --crystallm-ckpt or --crystallm-embed-fn")
            continue
        if key == "crystallm" and args.crystallm_ckpt and not args.crystallm_embed_fn \
                and not Path(args.crystallm_ckpt).expanduser().is_file():
            print(f"Skipping crystallm: checkpoint not found at {Path(args.crystallm_ckpt).expanduser().resolve()}. "
                  "Use the .pt file you used for the earlier CrystaLLM embeddings.")
            continue
        try:
            models = builders[key]()
        except Exception as exc:
            print(f"Skipping {key}: could not load ({exc})")
            continue
        for model in models:
            print(f"\nEvaluating {model.name} ...")
            mdir = out / re.sub(r"[^A-Za-z0-9]+", "_", model.name).strip("_")
            mdir.mkdir(exist_ok=True)
            try:
                defect, summary = evaluate(model, variants, matched, mdir)
            except Exception as exc:
                print(f"  FAILED: {exc}")
                continue
            all_defects[model.name] = defect
            summaries.append(summary)
            print(json.dumps(summary, indent=2))

    if summaries:
        pd.DataFrame(summaries).to_csv(out / "summary_all_models.csv", index=False)
        plot(all_defects, summaries, out / "layerwise_defect.png")
        print(f"\nWrote {out / 'summary_all_models.csv'} and {out / 'layerwise_defect.png'}")


if __name__ == "__main__":
    main()
