"""Exporte les cartes de probabilité d'images choisies, pour chaque étage d'ablation.

C'est l'étape qui alimente `build_figure3_preds.py` : une fois les modèles entraînés,
ce script écrit `<out>/<A0..A4>/<stem>.png` (niveaux de gris, 255 = cible), et le
renderer trace les contours rouge/vert/jaune/bleu exactement comme la figure du papier.

L'inférence reprend le pipeline d'entraînement (résolution native, pad reflect multiple
de 32) puis recadre sur la zone valide — donc pas de décalage avec les métriques.

Usage :
    python scripts/dump_probs.py --runs runs/NUDT --stems 000353,000732,000936 \
        --dataset NUDT-SIRST --out preds/
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from In_dataset import PadCollate, PAD_MULTIPLE, TinyObjDataset  # noqa: E402
from In_train_daw import ABLATIONS, build_from_cfg  # noqa: E402

STAGES = {
    "A0": dict(ablate="ODWR_A0"),
    "A1": dict(ablate="ODWR_A1"),
    "A2": dict(ablate="ODWR_A2"),
    "A3": dict(ablate="ODWR_A3"),
    "A4": dict(ablate="ODWR_A4"),
}


def build(stage: str, width: str):
    cfg = dict(ABLATIONS[STAGES[stage]["ablate"]])
    cfg.update(width=width, attn_budget=1024, attn_dim=64, attn_heads=4,
               win=8, wt_level=2, ms_fuse_on=False, xa_v="memory")
    return build_from_cfg(cfg)


@torch.no_grad()
def dump(stage: str, ckpt: Path, stems: set[str], dataset: str, split: str,
         out_dir: Path, width: str, device: torch.device) -> dict[str, float]:
    model = build(stage, width).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state.get("model", state), strict=False)
    model.eval()

    ds = TinyObjDataset(data_root=str(ROOT / "datasets"), splits_dir=str(ROOT / "splits_std"),
                        dataset=dataset, split=split, crop=0, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=PadCollate(PAD_MULTIPLE))
    (out_dir / stage).mkdir(parents=True, exist_ok=True)
    n = 0
    for bt in loader:
        stem = bt["stem"][0]
        if stem not in stems:
            continue
        prob = torch.softmax(model(bt["image"].to(device))["logits"].float(), dim=1)[0, 1]
        v = bt["valid"][0, 0].cpu().numpy()
        rows = np.any(v > 0, axis=1)
        cols = np.any(v > 0, axis=0)
        p = prob.cpu().numpy()[: int(rows.sum()), : int(cols.sum())]
        Image.fromarray(np.clip(p * 255.0, 0, 255).astype(np.uint8)).save(
            out_dir / stage / f"{stem}.png")
        n += 1
    print(f"  {stage}: {n} cartes -> {out_dir / stage}")
    return read_iou(ckpt, dataset, split, stems)


def read_iou(ckpt: Path, dataset: str, split: str, stems: set[str]) -> dict[str, float]:
    """IoU par image du même run (métriques officielles), pour l'afficher dans la figure."""
    p = ckpt.parent.parent / "eval" / f"per_image_{dataset}_{split}.json"
    if not p.is_file():
        return {}
    rows = json.loads(p.read_text(encoding="utf-8"))
    return {r["name"]: float(r["IoU"]) for r in rows if r["name"] in stems}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="racine des runs (contient ODWR_<stage>_<ds>_s<seed>)")
    ap.add_argument("--stems", required=True, help="noms d'images séparés par des virgules")
    ap.add_argument("--dataset", default="NUDT-SIRST")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stages", default="A0,A1,A2,A3,A4")
    ap.add_argument("--width", default="aligned")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="preds")
    ap.add_argument("--csv", default="", help="écrit le tableau des IoU (format attendu par le renderer)")
    args = ap.parse_args()

    stems = {s.strip() for s in args.stems.split(",") if s.strip()}
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu"
                          else "cpu")
    out_dir = Path(args.out)
    total = 0
    ious: dict[str, dict[str, float]] = {}
    for stage in args.stages.split(","):
        stage = stage.strip()
        run = Path(args.runs) / f"ODWR_{stage}_{args.dataset}_s{args.seed}"
        ckpts = sorted(run.glob("*/last.pt"))
        if not ckpts:
            print(f"  {stage}: checkpoint introuvable dans {run} — ignoré")
            continue
        ious[stage] = dump(stage, ckpts[-1], stems, args.dataset, args.split, out_dir,
                           args.width, device)
        total += len(ious[stage])
    print(f"Total: {total} cartes")

    if args.csv and ious:
        order = sorted(stems)
        stages = [s for s in args.stages.split(",") if s.strip() in ious]
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image"] + [f"iou_{s}" for s in stages])
            for n in order:
                w.writerow([n] + [f"{ious[s].get(n, float('nan')):.4f}" for s in stages])
        print(f"CSV -> {args.csv}")


if __name__ == "__main__":
    main()
