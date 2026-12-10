#!/usr/bin/env bash
# Real-data pipeline, one domain at a time: (1) extract per-layer features of a frozen backbone
# once on GPU, (2) train/evaluate quotient adapters and baselines on the cached features.
# Usage:  bash scripts/run_real_gpu.sh [language|molecules|vision|materials|all]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p features results/logs
DOMAIN="${1:-all}"
NS="100 300 1000 3000 all"

language() {
  python scripts/extract_llm.py --model meta-llama/Llama-3.2-1B --n 20000 --pool mean --out features/llm_llama1b
  python experiments/real_adapter.py --features features/llm_llama1b --out llm_llama1b --ns $NS \
      --depth_proj 256 --view_dim 64 --steps 3000 | tee results/logs/real_llm.log
}

molecules() {
  python scripts/extract_qm9.py --model ibm/MoLFormer-XL-both-10pct --trust_remote_code --out features/qm9_molformer
  python experiments/real_adapter.py --features features/qm9_molformer --out qm9_molformer --ns $NS \
      --view_dim 64 --steps 3000 | tee results/logs/real_qm9.log
}

vision() {
  python scripts/extract_celeba.py --model openai/clip-vit-base-patch16 --source hf --max_train 40000 \
      --out features/celeba_clip
  # 40 tasks x 13 layers is large: start with a representative attribute subset and every other layer
  python experiments/real_adapter.py --features features/celeba_clip --out celeba_clip --ns $NS \
      --tasks Male Smiling Young Eyeglasses Wearing_Hat Blond_Hair Bald Heavy_Makeup Attractive Wavy_Hair \
      --layers 0 2 4 6 8 10 12 --view_dim 64 --steps 3000 | tee results/logs/real_celeba.log
}

materials() {
  # Replace the paths and task list with your own embeddings and property CSV.
  python scripts/pack_features.py --layers emb/structural.npy emb/composition.npy emb/chgnet.npy \
      --targets props.csv --tasks band_gap:regress formation_energy:regress --out features/materials
  python experiments/real_adapter.py --features features/materials --out materials --ns $NS \
      --view_dim 32 --steps 3000 | tee results/logs/real_materials.log
}

case "$DOMAIN" in
  language) language ;;
  molecules) molecules ;;
  vision) vision ;;
  materials) materials ;;
  all) language; molecules; vision ;;
  *) echo "unknown domain $DOMAIN"; exit 1 ;;
esac
