from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sparsification import select_global_topk_packs, apply_pack_mask, select_balanced_layer_aware_packs


def main():
    vec = torch.arange(1, 33).float()
    pack_size = 8
    layer_ranges = [("layer1", 0, 16), ("layer2", 16, 32)]
    global_idx = select_global_topk_packs(vec, pack_size, keep_ratio=0.25)
    balanced_idx = select_balanced_layer_aware_packs(vec, layer_ranges, pack_size, keep_ratio=0.25)
    print("Global Top-k selected packs:", global_idx)
    print("Balanced selected packs:", balanced_idx)
    print("Sparse vector:", apply_pack_mask(vec, global_idx, pack_size))


if __name__ == "__main__":
    main()
