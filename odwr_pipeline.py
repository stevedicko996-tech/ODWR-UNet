"""Orchestrateur ODWR-UNet — entraînement et évaluation reproductibles.

Ce script est le point d'entrée unique pour réutiliser le dépôt sur de futurs
entraînements. Il ne réimplémente rien : il compose `In_train_daw.py` (boucle
d'entraînement) et `odwr_eval.py` (évaluation unifiée) avec les hyperparamètres
exactement conformes au protocol du papier (200 epochs, AdamW lr=1e-3, cosinus,
résolution native, FP32, seed 42).

Exemples
--------
Vérifier que chaque étage se construit (CPU, quelques secondes) :

    python odwr_pipeline.py check

Entraîner A4 sur NUDT-SIRST puis l'évaluer (ROC 19 points) :

    python odwr_pipeline.py run --stage A4 --dataset NUDT-SIRST --batch 2

Ladder complet A0→A4 sur un jeu de données, en série :

    python odwr_pipeline.py ladder --dataset NUAA-SIRST --batch 4

Évaluer un checkpoint existant sur l'autre domaine (zéro-shot) :

    python odwr_pipeline.py eval --stage A4 --ckpt runs/A4/.../last.pt \
        --dataset NUDT-SIRST --out results/cross
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Étages d'ablation : nom public → configuration interne.
# A0–A4 suivent la spécification §3.3 ; HWD est le contrôle « U-Net + Haar
# monobranche » (même档位 que A1 mais down_mode=hwd).
STAGES: dict[str, dict] = {
    "A0": dict(ablate="ODWR_A0"),
    "A1": dict(ablate="ODWR_A1"),
    "A2": dict(ablate="ODWR_A2"),
    "A3": dict(ablate="ODWR_A3"),
    "A4": dict(ablate="ODWR_A4"),
    "HWD": dict(ablate="ODWR_A1", down_mode="hwd"),
}

# Hyperparamètres du protocole publié (ne pas modifier sans noter l'écart).
PROTOCOL = dict(epochs=200, lr=1e-3, weight_decay=1e-4, width="aligned",
                crop=0, amp=False, grad_clip=1.0, test_every=50)


def run(cmd: list[str], dry: bool) -> None:
    printable = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"\n$ {printable}", flush=True)
    if dry:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def train_cmd(args) -> tuple[list[str], Path]:
    stage = STAGES[args.stage]
    tag = args.tag or f"ODWR_{args.stage}_aligned_{args.dataset}_cfull_b{args.batch}_s{args.seed}"
    out = Path(args.out) / f"ODWR_{args.stage}_{args.dataset}_s{args.seed}"
    cmd = [sys.executable, "In_train_daw.py",
           "--datasets", args.dataset,
           "--ablate", stage["ablate"],
           "--down_mode", stage.get("down_mode", "auto"),
           "--width", args.width,
           "--crop", str(args.crop),
           "--epochs", str(args.epochs),
           "--batch", str(args.batch),
           "--lr", str(args.lr),
           "--weight_decay", str(args.weight_decay),
           "--grad_clip", str(args.grad_clip),
           "--test_every", str(args.test_every),
           "--seed", str(args.seed),
           "--workers", str(args.workers),
           "--device", args.device,
           "--out", str(out),
           "--tag", tag]
    if args.grad_ckpt:
        cmd.append("--grad_ckpt")
    if args.amp:
        cmd.append("--amp")
    if args.resume:
        cmd.extend(["--resume", args.resume])
    return cmd, out / tag / "last.pt"


def _device(requested: str) -> str:
    """odwr_eval.py ne sait pas résoudre « auto » : on le fait ici."""
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def eval_cmd(ckpt: Path, dataset: str, args, out_dir: Path) -> list[str]:
    stage = STAGES[args.stage]
    return [sys.executable, "odwr_eval.py",
            "--ckpt", str(ckpt),
            "--ablate", stage["ablate"],
            "--down_mode", stage.get("down_mode", "auto"),
            "--width", args.width,
            "--datasets", dataset,
            "--split", args.split,
            "--sweep",
            "--batch", str(args.batch),
            "--device", _device(args.device),
            "--out", str(out_dir)]


def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--stage", default="A4", choices=sorted(STAGES),
                   help="étage d'ablation (A4 = modèle complet)")
    p.add_argument("--dataset", default="NUAA-SIRST",
                   choices=["NUAA-SIRST", "NUDT-SIRST", "IRSTD-1k"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=PROTOCOL["epochs"])
    p.add_argument("--batch", type=int, default=2,
                   help="batch=4 pour A0–A2, batch=2 pour A3/A4 (mémoire)")
    p.add_argument("--lr", type=float, default=PROTOCOL["lr"])
    p.add_argument("--weight_decay", type=float, default=PROTOCOL["weight_decay"])
    p.add_argument("--grad_clip", type=float, default=PROTOCOL["grad_clip"])
    p.add_argument("--test_every", type=int, default=PROTOCOL["test_every"])
    p.add_argument("--width", default=PROTOCOL["width"],
                   choices=["lite", "aligned", "wide"])
    p.add_argument("--crop", type=int, default=PROTOCOL["crop"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--grad_ckpt", action="store_true",
                   help="checkpointing d'activations (recommandé pour A3/A4)")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--resume", default="", help="reprend depuis un checkpoint (reprise apres interruption)")
    p.add_argument("--out", default="runs", help="racine des artefacts")
    p.add_argument("--tag", default="")
    p.add_argument("--split", default="test")
    p.add_argument("--dry-run", action="store_true", help="affiche sans exécuter")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="entraîner un étage")
    add_common(p_train)

    p_eval = sub.add_parser("eval", help="évaluer un checkpoint (ROC 19 points)")
    add_common(p_eval)
    p_eval.add_argument("--ckpt", required=True)

    p_run = sub.add_parser("run", help="entraîner puis évaluer")
    add_common(p_run)

    p_lad = sub.add_parser("ladder", help="enchaîner A0→A4 sur un jeu de données")
    add_common(p_lad)
    p_lad.add_argument("--stages", default="A0,A1,A2,A3,A4")

    p_chk = sub.add_parser("check", help="construire chaque étage et afficher les paramètres")

    args = ap.parse_args()

    if args.cmd == "check":
        check_all()
        return

    if args.cmd == "eval":
        stage = STAGES[args.stage]
        out_dir = Path(args.out) / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = eval_cmd(Path(args.ckpt), args.dataset, args, out_dir)
        run(cmd, args.dry_run)
        return

    if args.cmd == "train":
        cmd, _ = train_cmd(args)
        run(cmd, args.dry_run)
        return

    if args.cmd == "run":
        cmd, ckpt = train_cmd(args)
        run(cmd, args.dry_run)
        ev = Path(args.out) / f"ODWR_{args.stage}_{args.dataset}_s{args.seed}" / "eval"
        ev.mkdir(parents=True, exist_ok=True)
        run(eval_cmd(ckpt, args.dataset, args, ev), args.dry_run)
        return

    if args.cmd == "ladder":
        for stage in args.stages.split(","):
            stage = stage.strip()
            if not stage:
                continue
            args.stage = stage
            cmd, ckpt = train_cmd(args)
            run(cmd, args.dry_run)
            ev = Path(args.out) / f"ODWR_{stage}_{args.dataset}_s{args.seed}" / "eval"
            ev.mkdir(parents=True, exist_ok=True)
            run(eval_cmd(ckpt, args.dataset, args, ev), args.dry_run)


def check_all() -> None:
    """Construit chaque étage sur CPU et vérifie que les paramètres sont cohérents
    avec l'archive E5 (A0 4.892 M, A1 3.723 M, A2 4.711 M, A3/A4 5.230 M)."""
    sys.path.insert(0, str(ROOT))
    from In_train_daw import ABLATIONS, build_from_cfg  # noqa: E402

    ref = {"A0": 4.892, "A1": 3.723, "A2": 4.711, "A3": 5.230, "A4": 5.230}
    print(f"{'étage':6s} {'params (M)':>11s} {'archive (M)':>12s}  écart")
    ok = True
    for name, meta in STAGES.items():
        cfg = dict(ABLATIONS[meta["ablate"]])
        cfg.update(down_mode=meta.get("down_mode", cfg.get("down_mode", "wavelet")),
                   width=PROTOCOL["width"], attn_budget=1024, attn_dim=64,
                   attn_heads=4, win=8, wt_level=2, ms_fuse_on=False, xa_v="memory")
        model = build_from_cfg(cfg)
        n = sum(p.numel() for p in model.parameters()) / 1e6
        r = ref.get(name)
        delta = "—" if r is None else f"{n - r:+.3f}"
        if r is not None and abs(n - r) > 0.01:
            ok = False
        print(f"{name:6s} {n:11.3f} {('—' if r is None else f'{r:.3f}'):>12s}  {delta}")
    print("\nCONTRÔLE:", "OK" if ok else "ÉCART DÉTECTÉ — la définition du modèle a changé")


if __name__ == "__main__":
    main()
