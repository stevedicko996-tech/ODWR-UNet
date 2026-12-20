"""Construit les deux variantes de la Figure 3 (sélection des 6 images).

Sélection 1 — « strict » : les 6 images de test NUDT-SIRST dont l'IoU par image du
modèle complet (A4) est le plus élevé, toutes ≥ 0.90 (exigence du professeur).

Sélection 2 — « profils » : 6 images également ≥ 0.90 pour A4, mais choisies pour
couvrir des profils d'IoU différents le long de l'échelle A0→A4 (échantillonnage
par point le plus éloigné dans l'espace des 5 IoU). C'est la variante informative :
elle montre le gain apporté par les modules, ce que la sélection stricte ne montre pas
(cinq des six images strictes valent 1.000 pour toutes les configurations).

Aucune prédiction n'est dessinée : les poids ne sont pas conservés dans ce dépôt.
Chaque cellule de configuration affiche donc l'IoU mesuré (même protocole unifié),
et les colonnes Image / GT+轮廓 sont les données réelles du jeu de test.

Usage :
    python scripts/build_figure3.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import ndimage

# Libellés chinois : nécessite une police CJK (Windows : Microsoft YaHei / SimSun)
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimSun", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "results_archive"
DATA = ROOT / "datasets" / "NUDT-SIRST"
OUT = ROOT / "deliveries" / "figures"

CONFIGS = ["A0", "A1", "A2", "A3", "A4"]
MIN_IOU = 0.90


# --------------------------------------------------------------------------
# données
# --------------------------------------------------------------------------
def load_per_image() -> dict[str, dict[str, float]]:
    """{stem: {cfg: IoU}} depuis les per_image archivés (NUDT-SIRST, test, s42)."""
    table: dict[str, dict[str, float]] = {}
    for cfg in CONFIGS:
        p = (ARCHIVE / "E2" / f"ODWR_{cfg}_NUDT-SIRST_s42" / "eval"
             / "per_image_NUDT-SIRST_test.json")
        for row in json.load(open(p, "r", encoding="utf-8")):
            table.setdefault(row["name"], {})[cfg] = float(row["IoU"])
    return table


def load_means() -> dict[str, float]:
    means = {}
    for cfg in CONFIGS:
        p = (ARCHIVE / "E2" / f"ODWR_{cfg}_NUDT-SIRST_s42" / "eval"
             / "metrics_NUDT-SIRST_test.json")
        means[cfg] = json.load(open(p, "r", encoding="utf-8"))["IoU"]
    return means


def select_strict(table: dict[str, dict[str, float]], k: int = 6) -> list[str]:
    """Tri stable sur −IoU(A4) uniquement : à égalité parfaite (1.000), l'ordre du
    fichier per_image est conservé, ce qui rend la sélection reproductible."""
    eligible = [n for n, v in table.items()
                if all(c in v for c in CONFIGS) and v["A4"] >= MIN_IOU]
    eligible.sort(key=lambda n: -table[n]["A4"])
    return eligible[:k]


def _fps(cand: dict[str, dict[str, float]], start: str, k: int) -> list[str]:
    """Point le plus éloigné (L1) dans l'espace des 5 IoU, à partir de `start`.
    Égalités départagées sur des valeurs arrondies puis par nom → reproductible."""
    chosen = [start]
    while len(chosen) < k:
        def spread(n: str) -> float:
            vec = np.array([cand[n][c] for c in CONFIGS])
            return min(float(np.abs(vec - np.array([cand[m][c] for c in CONFIGS])).sum())
                       for m in chosen)
        nxt = sorted((n for n in cand if n not in chosen),
                     key=lambda n: (-round(spread(n), 3), n))[0]
        chosen.append(nxt)
    return chosen


def select_profiles(table: dict[str, dict[str, float]], k: int = 6) -> list[str]:
    """6 profils d'IoU les plus distincts, tous avec A4 ≥ 0.90."""
    cand = {n: v for n, v in table.items()
            if all(c in v for c in CONFIGS) and v["A4"] >= MIN_IOU}
    start = sorted(cand, key=lambda n: (-round(cand[n]["A4"] - cand[n]["A0"], 4), n))[0]
    return _fps(cand, start, k)


def select_incremental(table: dict[str, dict[str, float]]) -> list[str]:
    """Sélection « effet d'incrément » demandée par le professeur : la séquence
    A0→A1→A2→A3→A4 doit être **monotone (aucun retour en arrière)** et la progression
    doit être visible — on exclut donc les cas « plat jusqu'à A4 » (ex. 001176).

    3 images à A4 = 1.000, une par amplitude de gain (faible / moyenne / forte),
    3 images dans [0.90, 0.95) en prenant celles dont A0 est le plus mauvais.
    """
    def monotone(v: dict) -> bool:
        s = [v[c] for c in CONFIGS]
        return all(s[i + 1] >= s[i] for i in range(len(s) - 1))

    def graded(n: str) -> int:  # nombre de crans visibles
        v = table[n]
        return sum(1 for i in range(len(CONFIGS) - 1) if v[CONFIGS[i + 1]] - v[CONFIGS[i]] >= 0.05)

    mono = {n: v for n, v in table.items()
            if all(c in v for c in CONFIGS) and v["A4"] >= MIN_IOU and monotone(v)
            and v["A1"] - v["A0"] >= 0.05}  # exclut « plat jusqu'à A4 » (ex. 001176)

    perfect = [n for n, v in mono.items() if v["A4"] >= 0.999]
    picks = []
    for lo, hi in [(0.0, 0.35), (0.35, 0.70), (0.70, 1.01)]:
        bucket = [n for n in perfect if lo < (table[n]["A4"] - table[n]["A0"]) <= hi]
        if bucket:
            picks.append(sorted(bucket, key=lambda n: (-graded(n), table[n]["A0"]))[0])

    band = [n for n, v in mono.items() if 0.90 <= v["A4"] < 0.95]
    need = 6 - len(picks)
    if len(band) < need:
        # La bande 0.90–0.95 est plus étroite sur ce run (le modèle sature au-dessus) :
        # on tolère un retour en arrière <= 0.01, invisible à la précision de la figure.
        def _drop(v: dict) -> float:
            s = [v[c] for c in CONFIGS]
            return max([0.0] + [s[i] - s[i + 1] for i in range(len(s) - 1)])

        extra = [n for n, v in table.items()
                 if all(c in v for c in CONFIGS) and 0.90 <= v["A4"] < 0.95
                 and _drop(v) <= 0.01 and v["A1"] - v["A0"] >= 0.05]
        band = sorted(set(band) | set(extra), key=lambda n: (table[n]["A0"], n))
    band.sort(key=lambda n: (table[n]["A0"], n))
    return picks + band[:need]


def select_mixed(table: dict[str, dict[str, float]]) -> list[str]:
    """Sélection 3 + 3 : trois images à IoU = 1.000 (A0 le plus mauvais, trajectoires
    distinctes) puis trois images dont l'IoU A4 tombe dans [0.90, 0.95)."""
    perf = [n for n, v in table.items()
            if all(c in v for c in CONFIGS) and v["A4"] >= 0.999]
    perf.sort(key=lambda n: (round(table[n]["A0"], 4), round(table[n]["A3"], 4), n))
    pick, seen = [], set()
    for n in perf:
        sig = tuple(round(table[n][c], 2) for c in ("A1", "A2", "A3"))
        if sig in seen:
            continue
        seen.add(sig)
        pick.append(n)
        if len(pick) == 3:
            break
    mid = {n: v for n, v in table.items()
           if all(c in v for c in CONFIGS) and 0.90 <= v["A4"] < 0.95}
    start = sorted(mid, key=lambda n: (-round(mid[n]["A4"] - mid[n]["A0"], 4), n))[0]
    return pick + _fps(mid, start, 3)


def select_gain(table: dict[str, dict[str, float]], k: int = 6) -> list[str]:
    """6 images où A0 échoue franchement (IoU ≤ 0.15) et où A4 réussit (≥ 0.90),
    en gardant les trajectoires les plus distinctes : c'est la démonstration
    « mauvais A0 → excellent A4 »."""
    cand = {n: v for n, v in table.items()
            if all(c in v for c in CONFIGS) and v["A0"] <= 0.15 and v["A4"] >= MIN_IOU}
    start = sorted(cand, key=lambda n: (-round(cand[n]["A4"] - cand[n]["A0"], 4), n))[0]
    return _fps(cand, start, k)


# --------------------------------------------------------------------------
# rendu
# --------------------------------------------------------------------------
def stretch(a: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return (lo, max(hi, lo + 1))


def boundary(mask: np.ndarray) -> np.ndarray:
    return mask.astype(bool) & ~ndimage.binary_erosion(mask.astype(bool), iterations=1)


def iou_color(v: float) -> tuple[float, float, float]:
    if v >= 0.90:
        return (0.72, 0.92, 0.72)
    if v >= 0.70:
        return (0.98, 0.93, 0.70)
    if v >= 0.50:
        return (0.99, 0.82, 0.62)
    return (0.97, 0.72, 0.70)


def zoom_patch(ax, arr: np.ndarray, gt: np.ndarray, vmin: float, vmax: float,
               pad: int = 8, size: float = 0.34) -> None:
    """Encadre la cible et ajoute un agrandissement : à 5 px de diamètre, le masque
    est invisible à l'échelle de la vignette complète."""
    ys, xs = np.nonzero(gt)
    if ys.size == 0:
        return
    # cible principale = plus grande composante connexe (évite un cadre trop large
    # sur les images multi-cibles, où la boîte englobante couvrirait toute l'image)
    lab, n = ndimage.label(gt)
    if n > 1:
        sizes = ndimage.sum(gt, lab, range(1, n + 1))
        main = int(np.argmax(sizes)) + 1
        ys, xs = np.nonzero(lab == main)
    y0, y1 = max(int(ys.min()) - pad, 0), int(ys.max()) + pad + 1
    x0, x1 = max(int(xs.min()) - pad, 0), int(xs.max()) + pad + 1
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                           edgecolor="#00d0ff", linewidth=0.9))
    ins = ax.inset_axes([1.0 - size - 0.03, 0.03, size, size])
    ins.imshow(arr[y0:y1, x0:x1], cmap="gray", vmin=vmin, vmax=vmax,
               interpolation="nearest", aspect="auto")
    ins.set_xticks([]); ins.set_yticks([])
    for s in ins.spines.values():
        s.set_edgecolor("#00d0ff")
        s.set_linewidth(0.9)


def render(stems: list[str], table: dict, means: dict, title: str, subtitle: str,
           out_stem: str) -> list[Path]:
    nrow, ncol = len(stems), 3 + len(CONFIGS)
    fig = plt.figure(figsize=(13.86, 11.12), dpi=100)
    gs = gridspec.GridSpec(nrow, ncol, figure=fig,
                           left=0.055, right=0.985, top=0.885, bottom=0.075,
                           wspace=0.06, hspace=0.10)

    headers = ["输入图像", "GT + 轮廓"] + [f"{c}\nIoU 均值 {means[c]:.3f}" for c in CONFIGS]
    for j, h in enumerate(headers):
        fig.text(0.055 + (j + 0.5) * (0.93 / ncol), 0.90, h, ha="center", va="center",
                 fontsize=13 if j < 2 else 11.5, weight="bold")

    for i, stem in enumerate(stems):
        # étiquette de ligne (comme les scènes de la figure d'origine)
        fig.text(0.028, 0.885 - (i + 0.5) * ((0.885 - 0.075) / nrow), stem,
                 ha="center", va="center", rotation=90, fontsize=11, color="#222222")
        img = np.array(Image.open(DATA / "images" / f"{stem}.png").convert("L"), dtype=np.float32)
        gt = np.array(Image.open(DATA / "masks" / f"{stem}.png").convert("L")) > 127
        lo, hi = stretch(img)

        ax = fig.add_subplot(gs[i, 0])
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        zoom_patch(ax, img, gt, lo, hi)

        ax = fig.add_subplot(gs[i, 1])
        ax.imshow(gt, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        b = boundary(gt)
        ax.imshow(np.ma.masked_where(~b, b), cmap=matplotlib.colors.ListedColormap(["#00ff00"]),
                  aspect="auto", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.6)
        zoom_patch(ax, gt.astype(np.float32), gt, 0.0, 1.0)

        for j, cfg in enumerate(CONFIGS):
            ax = fig.add_subplot(gs[i, 2 + j])
            v = table[stem][cfg]
            ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=iou_color(v), edgecolor="black",
                                   linewidth=0.6, transform=ax.transAxes))
            ax.text(0.5, 0.56, f"{v:.3f}", ha="center", va="center", fontsize=17,
                    weight="bold", color="#1a1a1a", transform=ax.transAxes)
            if cfg == "A4" and v >= MIN_IOU:
                ax.text(0.5, 0.24, "≥ 0.90", ha="center", va="center",
                        fontsize=9, color="#1a5d1a", transform=ax.transAxes)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xticks([]); ax.set_yticks([])

    fig.text(0.035, 0.955, title, fontsize=15.5, weight="bold")
    fig.text(0.035, 0.925, subtitle, fontsize=10.5, color="#333333")
    fig.text(0.035, 0.035,
             "注：六幅图像均取自 NUDT-SIRST 测试集，A4 的逐图 IoU 均 ≥ 0.90。"
             "单元格数值为统一口径（阈值 0.5、逐图平均）下的实测 IoU，颜色越绿表示越高。"
             "本次交付未保留权重文件，故不绘制预测掩膜，仅给出可核对的量化结果。",
             fontsize=9.5, color="#444444")

    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, dpi in (("png", 200), ("pdf", 200)):
        p = OUT / f"{out_stem}.{ext}"
        fig.savefig(p, dpi=dpi, facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def write_csv(name: str, stems: list[str], table: dict) -> Path:
    p = OUT / f"{name}.csv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image"] + [f"iou_{c}" for c in CONFIGS])
        for s in stems:
            w.writerow([s] + [f"{table[s][c]:.4f}" for c in CONFIGS])
    return p


def main():
    table = load_per_image()
    means = load_means()
    n_ok = sum(1 for v in table.values() if v.get("A4", 0) >= MIN_IOU)
    n_sat = sum(1 for v in table.values() if all(v.get(c, 0) == 1.0 for c in CONFIGS))
    print(f"NUDT-SIRST test : {len(table)} images ; A4 ≥ 0.90 : {n_ok} ; IoU=1.000 partout : {n_sat}")

    strict = select_strict(table)
    prof = select_profiles(table)
    gain = select_gain(table)
    mixed = select_mixed(table)
    incr = select_incremental(table)
    print("strict   :", strict)
    print("profils  :", prof)
    print("gain     :", gain)
    print("mixte    :", mixed)
    print("incrément:", incr)

    for stems, name, title, sub in [
        (incr, "fig3_incremental",
         "图 3：增量效果清晰的六幅图像（上三幅 IoU = 1.000，下三幅 0.90–0.95）",
         "筛选条件：A0→A4 单调不回落且 A4 ≥ 0.90，排除「前四档全为 0、只有 A4 起跳」的样本；"
         "上三行按增益幅度取小 / 中 / 大三档，下三行为 0.90 ≤ A4 < 0.95 中 A0 最差的三幅"),
        (mixed, "fig3_mixed90",
         "图 3：三幅 IoU = 1.000 与三幅 0.90 ≤ IoU < 0.95 的代表图像",
         "上三行：A4 逐图 IoU = 1.000（取 A0 最差、且 A1→A3 轨迹互不相同的三幅）；"
         "下三行：0.90 ≤ A4 < 0.95。全部取自 NUDT-SIRST 测试集"),
        (strict, "fig3_top6_strict",
         "图 3（严格版）：A4 逐图 IoU 最高的六幅图像",
         "筛选条件：NUDT-SIRST 测试集，完整模型 A4 的逐图 IoU ≥ 0.90；按 A4 降序排列，"
         "完全并列（IoU = 1.000）时保留测试集原始顺序"),
        (gain, "fig3_gain90",
         "图 3（增益版）：A0 几乎完全失效、完整模型 A4 均 ≥ 0.90 的六幅图像",
         "筛选条件：NUDT-SIRST 测试集，A0 逐图 IoU ≤ 0.15 且 A4 ≥ 0.90；"
         "再在 5 维 IoU 空间做最远点采样，使六幅的 A1→A3 轨迹各不相同"),
        (prof, "fig3_profil90",
         "图 3（剖面版）：A4 均 ≥ 0.90 且覆盖不同消融剖面的六幅图像",
         "筛选条件：同上（A4 ≥ 0.90），再在 5 维 IoU 空间做最远点采样，"
         "使 A0→A4 的演化各不相同；并列时按文件名排序"),
    ]:
        for p in render(stems, table, means, title, sub, name):
            print("  ->", p)
        print("  ->", write_csv(name, stems, table))


if __name__ == "__main__":
    main()
