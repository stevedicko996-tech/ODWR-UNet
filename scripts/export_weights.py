"""Exporte les poids utiles (state_dict du modele seul) dans `weights/`.

Les `last.pt` d'entrainement contiennent aussi l'optimiseur, le scheduler et l'EMA
(~60 Mo chacun), dont on n'a pas besoin pour rejouer l'inference ou la figure 3.
Ce script ne garde que le modele + les metadonnees, ce qui divise le poids par trois
et permet de versionner les cinq etages dans le depot.

Usage : python scripts/export_weights.py [--runs runs/NUDT] [--dataset NUDT-SIRST]
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
STAGES = ["A0", "A1", "A2", "A3", "A4", "HWD"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/NUDT")
    ap.add_argument("--dataset", default="NUDT-SIRST")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="weights")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'etage':6}{'Mo':>7}  sha256            fichier")
    for stage in STAGES:
        ckpts = sorted((ROOT / args.runs).glob(
            f"ODWR_{stage}_{args.dataset}_s{args.seed}/*/last.pt"))
        if not ckpts:
            continue
        ck = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
        slim = {
            "model": ck["model"],
            "stage": stage,
            "dataset": args.dataset,
            "seed": args.seed,
            "epoch": ck.get("epoch"),
            "best_iou": ck.get("best_iou"),
            "note": "state_dict seul (optimiseur/scheduler/EMA retires) — cf. README",
        }
        dst = out / f"ODWR_{stage}_{args.dataset}_s{args.seed}.pt"
        torch.save(slim, dst)
        print(f"{stage:6}{dst.stat().st_size / 1e6:7.1f}  {sha256(dst)}  {dst.name}")


if __name__ == "__main__":
    main()
