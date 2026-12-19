"""
Figure 3 — six scènes à plus fort IoU, même mise en page que dans l'article.

Colonnes : Input | GT | A0 | A1 | A2 | A3 | A4
  - en-tête de colonne avec l'IoU moyen de la configuration
  - IoU de l'image dans le coin bas-droit de chaque case de prédiction
  - contours : vert = GT, rouge = prédiction (seuil 0.5),
               jaune = cible manquée (FN), bleu = fausse alarme (FP)

Entrées attendues (arborescence libre, découverte automatique) :
  --images   dossier des images d'entrée (PNG/JPG), nom = <stem>
  --masks    dossier des masques GT (PNG), nom = <stem>
  --preds    dossier contenant un sous-dossier par configuration (A0..A4),
             avec une carte de probabilité PNG (0-255, 255 = cible) par image.
             Un sous-dossier « A4 » est obligatoire (c'est la config classée).
  --list     CSV produit par rank_top6.py (colonne « image »)

Usage :
  python make_figure3_top6.py --images ... --masks ... --preds ... \
      --list top6_ranking.csv --top 6 --out figure3_top6.png

Si --list est absent, le classement est refait à partir de --e2 (rank_top6).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREEN = (0.13, 0.77, 0.31)
RED = (0.85, 0.10, 0.10)
YELLOW = (0.95, 0.85, 0.05)
BLUE = (0.12, 0.45, 0.90)


def find_file(root: Path, stem: str) -> Path | None:
    if root is None:
        return None
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy"):
        p = root / f"{stem}{ext}"
        if p.exists():
            return p
    hits = [p for p in root.rglob(f"{stem}.*") if p.suffix.lower() in
            (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".npy")]
    return hits[0] if hits else None


def read_gray(p: Path) -> np.ndarray:
    if p.suffix.lower() == ".npy":
        a = np.load(p)
        a = np.squeeze(a).astype(np.float32)
        return a
    im = Image.open(p).convert("L")
    return np.asarray(im).astype(np.float32) / 255.0


def contour(ax, mask: np.ndarray, color, lw=0.9):
    if mask is None or mask.sum() == 0:
        return
    ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def panel(fig_img, ax, iou=None):
    ax.imshow(fig_img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.8); s.set_color("black")
    if iou is not None:
        ax.text(0.985, 0.035, f"{iou:.3f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.5, color="black",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--preds", required=True, help="contient A0/A1/A2/A3/A4")
    ap.add_argument("--list", default=None, help="CSV de rank_top6.py")
    ap.add_argument("--names", default=None, help="noms séparés par des virgules")
    ap.add_argument("--cfgs", default="A0,A1,A2,A3,A4")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", default="deliveries/figures/fig3_mixed90_contours.png")
    args = ap.parse_args()

    cfgs = [c.strip() for c in args.cfgs.split(",") if c.strip()]

    # 1) noms retenus
    if args.names:
        names = [n.strip() for n in args.names.split(",") if n.strip()][:args.top]
        iou_tab: dict[str, dict[str, float]] = {c: {} for c in cfgs}
    elif args.list:
        iou_tab = {c: {} for c in cfgs}
        with open(args.list, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        names = [r["image"] for r in rows[:args.top]]
        for r in rows:
            for c in cfgs:
                k = f"iou_{c}"
                if k in r and r[k] not in ("", "nan"):
                    iou_tab[c][r["image"]] = float(r[k])
    else:
        raise SystemExit("fournir --list (CSV) ou --names")

    imgs_dir, masks_dir = Path(args.images), Path(args.masks)
    preds_dir = Path(args.preds)

    # 2) moyennes affichées dans les en-têtes (sur toutes les lignes du CSV si dispo)
    means: dict[str, float] = {}
    if args.list:
        with open(args.list, encoding="utf-8") as f:
            allrows = list(csv.DictReader(f))
        for c in cfgs:
            vals = [float(r[f"iou_{c}"]) for r in allrows
                    if f"iou_{c}" in r and r[f"iou_{c}"] not in ("", "nan")]
            if vals:
                means[c] = float(np.mean(vals))

    nrow, ncol = len(names), 2 + len(cfgs)
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.86, 1.62 * nrow + 0.9), dpi=100)
    axes = np.atleast_2d(axes)
    if axes.shape != (nrow, ncol):
        axes = axes.reshape(nrow, ncol)

    missing = []
    for i, stem in enumerate(names):
        ip = find_file(imgs_dir, stem)
        mp = find_file(masks_dir, stem)
        if ip is None or mp is None:
            missing.append((stem, "image" if ip is None else "masque"))
            continue
        img = read_gray(ip)
        gt = (read_gray(mp) > 0.5)

        panel(img, axes[i, 0])
        panel(gt.astype(np.float32), axes[i, 1])

        for j, c in enumerate(cfgs, start=2):
            pp = find_file(preds_dir / c, stem)
            if pp is None:
                missing.append((stem, f"prédiction {c}"))
                panel(img, axes[i, j])
                continue
            pr = read_gray(pp)
            if pr.max() > 1.0:
                pr = pr / 255.0
            pred = pr >= args.thr
            panel(img, axes[i, j], iou=iou_tab.get(c, {}).get(stem))
            contour(axes[i, j], gt, GREEN, 0.9)
            contour(axes[i, j], pred, RED, 0.9)
            contour(axes[i, j], gt & ~pred, YELLOW, 1.6)
            contour(axes[i, j], pred & ~gt, BLUE, 1.6)

        axes[i, 0].set_ylabel(stem, fontsize=7, rotation=90, va="center")

    axes[0, 0].set_title("Input", fontsize=9, fontweight="bold")
    axes[0, 1].set_title("GT", fontsize=9, fontweight="bold")
    for j, c in enumerate(cfgs, start=2):
        t = c if c not in means else f"{c}\nmean {means[c]:.3f}"
        axes[0, j].set_title(t, fontsize=9, fontweight="bold")

    handles = [
        plt.Line2D([], [], color=GREEN, lw=1.4, label="GT contour"),
        plt.Line2D([], [], color=RED, lw=1.4, label=f"prediction (thr {args.thr:g})"),
        plt.Line2D([], [], color=YELLOW, lw=1.8, label="missed target"),
        plt.Line2D([], [], color=BLUE, lw=1.8, label="false alarm"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(args.out, dpi=100, bbox_inches="tight")
    print(f"figure : {args.out}")

    if missing:
        print("\n[ATTENTION] éléments manquants (cases laissées sans contour) :")
        for stem, what in missing[:20]:
            print(f"  {stem}: {what}")
        print(f"  total {len(missing)} manquants")


if __name__ == "__main__":
    main()
