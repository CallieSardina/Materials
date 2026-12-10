"""Vision domain: per-layer CLS features of a frozen vision transformer on CelebA, with the 40
binary attributes as tasks.

    # torchvision download (Google Drive; can be rate-limited) or --source hf (Hugging Face mirror)
    python scripts/extract_celeba.py --model openai/clip-vit-base-patch16 --source hf --max_train 40000 --out features/celeba_clip
    python scripts/extract_celeba.py --smoke --out features/smoke_celeba
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from hf_utils import device, dtype_of
from talq.data.external import save_features
from talq.losses import TaskSpec

ATTRS = ["5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes", "Bald", "Bangs", "Big_Lips", "Big_Nose",
         "Black_Hair", "Blond_Hair", "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby", "Double_Chin", "Eyeglasses",
         "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones", "Male", "Mouth_Slightly_Open", "Mustache",
         "Narrow_Eyes", "No_Beard", "Oval_Face", "Pale_Skin", "Pointy_Nose", "Receding_Hairline", "Rosy_Cheeks",
         "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair", "Wearing_Earrings", "Wearing_Hat", "Wearing_Lipstick",
         "Wearing_Necklace", "Wearing_Necktie", "Young"]


def load_backbone(name, smoke, dtype):
    if smoke:
        from transformers import ViTConfig, ViTModel
        m = ViTModel(ViTConfig(hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64,
                               image_size=32, patch_size=8))
        return m.eval(), None
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(name)
    m = AutoModel.from_pretrained(name, torch_dtype=dtype_of(dtype))
    if hasattr(m, "vision_model"):  # CLIP / SigLIP: keep the image tower
        m = m.vision_model
    return m.eval().to(device()), proc


def iter_celeba(source, root, split, limit):
    """Yields (PIL image, attribute vector in {0,1}^40)."""
    if source == "torchvision":
        from torchvision.datasets import CelebA
        ds = CelebA(root, split={0: "train", 1: "valid", 2: "test"}[split], target_type="attr", download=True)
        for i in range(min(limit, len(ds)) if limit else len(ds)):
            img, a = ds[i]
            yield img, a.numpy()
    else:
        from datasets import load_dataset
        ds = load_dataset("flwrlabs/celeba", split={0: "train", 1: "valid", 2: "test"}[split])
        cols = [c for c in ds.column_names if c in ATTRS]
        assert len(cols) == 40, f"unexpected columns: {ds.column_names}"
        for i in range(min(limit, len(ds)) if limit else len(ds)):
            row = ds[i]
            yield row["image"], np.array([int(bool(row[c])) for c in ATTRS])


@torch.no_grad()
def encode(model, proc, images, smoke):
    if smoke:
        x = torch.stack([torch.tensor(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1) for im in images])
    else:
        x = proc(images=images, return_tensors="pt")["pixel_values"].to(device(), dtype=next(model.parameters()).dtype)
    out = model(pixel_values=x, output_hidden_states=True)
    return [h[:, 0].float().cpu().numpy().astype(np.float16) for h in out.hidden_states]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--source", default="hf", choices=["hf", "torchvision"])
    ap.add_argument("--root", default="data/celeba")
    ap.add_argument("--max_train", type=int, default=40000)
    ap.add_argument("--max_eval", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    model, proc = load_backbone(args.model, args.smoke, args.dtype)
    feats, Y, split = None, [], []
    for s, limit in ((0, args.max_train), (1, args.max_eval), (2, args.max_eval)):
        if args.smoke:
            from PIL import Image
            rng = np.random.default_rng(s)
            gen = ((Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)), rng.integers(0, 2, 40))
                   for _ in range(200))
        else:
            gen = iter_celeba(args.source, args.root, s, limit)
        batch, labs = [], []
        for img, a in gen:
            batch.append(img.convert("RGB"))
            labs.append(a)
            if len(batch) == args.batch_size:
                f = encode(model, proc, batch, args.smoke)
                feats = [[x] for x in f] if feats is None else [c + [x] for c, x in zip(feats, f)]
                Y += labs
                split += [s] * len(labs)
                batch, labs = [], []
        if batch:
            f = encode(model, proc, batch, args.smoke)
            feats = [[x] for x in f] if feats is None else [c + [x] for c, x in zip(feats, f)]
            Y += labs
            split += [s] * len(labs)
        print("split", s, "done:", len(split), flush=True)
    feats = [np.concatenate(c) for c in feats]
    Y = np.array(Y)
    tasks = [TaskSpec.make(a, "class", 2) for a in ATTRS]
    save_features(args.out, feats, {a: Y[:, j] for j, a in enumerate(ATTRS)}, np.array(split), tasks,
                  {"backbone": "smoke-random-vit" if args.smoke else args.model, "domain": "vision"})
    print("wrote", args.out, [f.shape for f in feats])


if __name__ == "__main__":
    main()
