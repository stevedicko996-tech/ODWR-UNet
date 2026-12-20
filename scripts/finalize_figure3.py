"""Clôture automatique : évalue A3 si besoin, re-sélectionne les six images sur les
nouveaux runs, exporte les cartes de probabilité et produit la figure 3 avec contours.

Conçu pour tourner **après** la file d'entraînement (tâche planifiée séparée), donc
indépendant du processus de training en cours.

Étapes :
  1. si `eval/metrics_*.json` manque pour un étage -> lance odwr_eval.py (device cuda) ;
  2. lit les IoU par image des cinq étages, applique la règle « monotone sans plateau » ;
  3. écrit selection.csv, exporte les cartes via dump_probs.py ;
  4. rend la figure 7 colonnes avec contours via build_figure3_preds.py.

Usage : python scripts/finalize_figure3.py [--dataset NUDT-SIRST] [--out <png>]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_figure3 as bf  # noqa: E402

BATCH = {"A0": 4, "A1": 4, "A2": 4, "A3": 2, "A4": 2}


def run_dir(dataset: str, stage: str, seed: int) -> Path:
    return ROOT / "runs" / "NUDT" / f"ODWR_{stage}_{dataset}_s{seed}"


def ensure_eval(dataset: str, stage: str, seed: int, py: str) -> None:
    d = run_dir(dataset, stage, seed)
    if list((d / "eval").glob("metrics_*.json")):
        return
    ckpts = sorted(d.glob("*/last.pt"))
    if not ckpts:
        print(f"  {stage}: pas de checkpoint, ignoré")
        return
    cmd = [py, "odwr_eval.py", "--ckpt", str(ckpts[-1]), "--ablate", f"ODWR_{stage}",
           "--down_mode", "auto", "--width", "aligned", "--datasets", dataset,
           "--split", "test", "--sweep", "--batch", str(BATCH[stage]),
           "--device", "cuda", "--out", str(d / "eval")]
    print(f"  {stage}: évaluation manquante -> lancement")
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def load_table(dataset: str, seed: int) -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = {}
    for stage in bf.CONFIGS:
        p = run_dir(dataset, stage, seed) / "eval" / f"per_image_{dataset}_test.json"
        if not p.is_file():
            print(f"  {stage}: pas de per_image, étage exclu")
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            table.setdefault(r["name"], {})[stage] = float(r["IoU"])
    # ne garder que les images présentes dans tous les étages
    return {n: v for n, v in table.items() if all(c in v for c in bf.CONFIGS)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="NUDT-SIRST")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--py", default=str(ROOT / ".venv" / "Scripts" / "python.exe"))
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--out", default="deliveries/figures/fig3_incremental_contours.png")
    args = ap.parse_args()

    print("[1/4] évaluations")
    for stage in bf.CONFIGS:
        ensure_eval(args.dataset, stage, args.seed, args.py)

    print("[2/4] sélection")
    table = load_table(args.dataset, args.seed)
    print(f"       {len(table)} images avec les cinq étages")
    stems = bf.select_incremental(table)
    for s in stems:
        print("   ", s, {c: round(table[s][c], 4) for c in bf.CONFIGS})

    print("[3/4] export des cartes de probabilité")
    subprocess.run([args.py, "scripts/dump_probs.py", "--runs", "runs/NUDT",
                    "--dataset", args.dataset, "--seed", str(args.seed),
                    "--stems", ",".join(stems), "--out", args.preds,
                    "--csv", str(Path(args.preds) / "selection.csv")],
                   cwd=str(ROOT), check=True)

    print("[4/4] figure avec contours")
    subprocess.run([args.py, "scripts/build_figure3_preds.py",
                    "--images", f"datasets/{args.dataset}/images",
                    "--masks", f"datasets/{args.dataset}/masks",
                    "--preds", args.preds,
                    "--list", str(Path(args.preds) / "selection.csv"),
                    "--out", args.out], cwd=str(ROOT), check=True)

    means = {c: round(sum(v[c] for v in (table[s] for s in stems)) / len(stems), 4)
             for c in bf.CONFIGS}
    Path(args.preds, "final_summary.json").write_text(
        json.dumps({"stems": stems, "means": means,
                    "per_image": {s: table[s] for s in stems}}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print("moyennes sur les six images :", means)


if __name__ == "__main__":
    main()
