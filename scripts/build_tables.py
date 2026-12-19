"""Rejoue les tableaux 1-4 (+ reproductibilité s43) depuis les métriques archivées.

Principe : ce script ne fabrique aucun chiffre. Il relit `results_archive/E*/...`
(les JSON produits par `odwr_eval.py` lors des campagnes réelles), recalcule les
tableaux, puis vérifie que les valeurs obtenues sont identiques à celles des CSV
archivés. `--verify` échoue si un écart dépasse la tolérance.

Usage :
    python scripts/build_tables.py            # écrit deliveries/tables/*.{csv,md}
    python scripts/build_tables.py --verify   # compare avec results_archive/tables/
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "results_archive"
OUT = ROOT / "deliveries" / "tables"

DATASETS = ["NUAA-SIRST", "NUDT-SIRST"]
CONFIGS = ["A0", "A1", "A2", "A3", "A4"]
UPMODES = ["bilinear", "deconv", "pixelshuffle"]


# --------------------------------------------------------------------------
# lecture
# --------------------------------------------------------------------------
def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_metrics(cfg: str, ds: str, seed: int = 42) -> dict:
    """Métriques d'un run d'ablation : E2/ODWR_<cfg>_<ds>_s<seed>/eval/metrics_<ds>_test.json"""
    p = ARCHIVE / "E2" / f"ODWR_{cfg}_{ds}_s{seed}" / "eval" / f"metrics_{ds}_test.json"
    return read_json(p)


def upmode_metrics(mode: str, ds: str = "NUAA-SIRST") -> dict:
    p = (ARCHIVE / "E2" / f"ODWR_A4_UPMODE_{mode}_{ds}_s42" / "eval"
         / f"metrics_{ds}_test.json")
    return read_json(p)


def cross_metrics(cfg: str, direction: str, target: str) -> dict:
    p = ARCHIVE / "E4" / f"ODWR_{cfg}_{direction}" / f"metrics_{target}_test.json"
    return read_json(p)


def checkerboard_energy(tag: str) -> float:
    p = ARCHIVE / "E3" / f"checkerboard_{tag}_NUAA-SIRST.json"
    return read_json(p)["aggregate"]["combined_mean"]


# --------------------------------------------------------------------------
# tableaux
# --------------------------------------------------------------------------
def table1() -> list[dict]:
    rows = []
    for cfg in CONFIGS:
        for ds in DATASETS:
            m = run_metrics(cfg, ds)
            rows.append({"config": f"ODWR_{cfg}", "dataset": ds, "n_seeds": 1,
                         "IoU": round(m["IoU"], 4), "IoU_std": 0.0,
                         "Pd": round(m["Pd"], 4), "Fa_ppm": round(m["Fa_ppm"], 1)})
    return rows


def table2() -> list[dict]:
    # haar = le run A4 nominal (up_mode par défaut de la config complète)
    haar = {ds: run_metrics("A4", ds) for ds in DATASETS}
    rows = [{"up_mode": "haar", "dataset": ds,
             "IoU": round(haar[ds]["IoU"], 6), "Pd": round(haar[ds]["Pd"], 6),
             "Fa_ppm": round(haar[ds]["Fa_ppm"], 2),
             "checkerboard_energy": (fmt_e(checkerboard_energy("ODWR_A4"))
                                     if ds == "NUAA-SIRST" else "—")}
            for ds in DATASETS]
    for mode in UPMODES:
        m = upmode_metrics(mode)
        rows.append({"up_mode": mode, "dataset": "NUAA-SIRST",
                     "IoU": round(m["IoU"], 6), "Pd": round(m["Pd"], 6),
                     "Fa_ppm": round(m["Fa_ppm"], 2),
                     "checkerboard_energy": fmt_e(
                         checkerboard_energy(f"ODWR_A4_UPMODE_{mode}"))})
    return rows


def table3() -> list[dict]:
    """Tableau principal : recopié de l'archive (baselines entraînées hors de ce dépôt),
    avec vérification que les lignes ODWR-UNet et U-Net+HWD collent aux métriques E1/E2."""
    p = ARCHIVE / "tables" / "table3_main.csv"
    with open(p, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    a4 = {ds: run_metrics("A4", ds) for ds in DATASETS}
    for ds in DATASETS:
        r = next(x for x in rows if x["Method"] == "ODWR-UNet" and x["Dataset"] == ds)
        assert abs(float(r["IoU"]) - round(a4[ds]["IoU"], 4)) < 1e-4, (ds, r["IoU"])
        assert abs(float(r["Fa"]) - round(a4[ds]["Fa_ppm"], 1)) < 0.06, (ds, r["Fa"])
    hwd = {ds: read_json(ARCHIVE / "E1" / f"UNet-HWD_{ds}_s42" / "metrics.json")
           for ds in DATASETS}
    for ds in DATASETS:
        r = next(x for x in rows if x["Method"] == "U-Net+HWD" and x["Dataset"] == ds)
        assert abs(float(r["IoU"]) - round(hwd[ds]["IoU"], 4)) < 1e-4, (ds, r["IoU"])
    return rows


def table4() -> list[dict]:
    rows = []
    for cfg, direction, target in [
        ("A0", "NUAA2NUDT", "NUDT-SIRST"),
        ("A1", "NUAA2NUDT", "NUDT-SIRST"),
        ("A1", "NUDT2NUAA", "NUAA-SIRST"),
        ("A2", "NUAA2NUDT", "NUDT-SIRST"),
        ("A3", "NUAA2NUDT", "NUDT-SIRST"),
        ("A4", "NUAA2NUDT", "NUDT-SIRST"),
        ("A4", "NUDT2NUAA", "NUAA-SIRST"),
    ]:
        m = cross_metrics(cfg, direction, target)
        arrow = "NUAA→NUDT" if direction == "NUAA2NUDT" else "NUDT→NUAA"
        rows.append({"config": f"ODWR_{cfg}", "direction": arrow, "target_ds": target,
                     "IoU": round(m["IoU"], 6), "Pd": round(m["Pd"], 6),
                     "Fa_ppm": round(m["Fa_ppm"], 2)})
    return rows


def table_repro() -> list[dict]:
    rows = []
    for cfg, label in [("A0", "A0 (卷积·单分支)"), ("HWD", "HWD (小波·单分支)")]:
        a = run_metrics(cfg, "NUDT-SIRST", 42)
        b = read_json(ARCHIVE / "E2" / f"ODWR_{cfg}_NUDT-SIRST_s43" / "eval"
                      / "metrics_NUDT-SIRST_test.json")
        rows.append({"config": label,
                     "IoU_s42": round(a["IoU"], 4), "IoU_s43": round(b["IoU"], 4),
                     "Fa_s42": round(a["Fa_ppm"], 1), "Fa_s43": round(b["Fa_ppm"], 1)})
    return rows


def fmt_e(v: float) -> str:
    return f"{v:.6f}".rstrip("0")


# --------------------------------------------------------------------------
# écriture
# --------------------------------------------------------------------------
def write_csv(name: str, rows: list[dict]) -> Path:
    p = OUT / f"{name}.csv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return p


def write_md(name: str, header: str, body: str, note: str = "") -> Path:
    p = OUT / f"{name}.md"
    p.write_text(header + "\n" + body + ("\n\n" + note if note else "") + "\n", encoding="utf-8")
    return p


def emit_md_tables(t1, t2, t4, repro):
    h1 = ("| Config | Dataset | seeds | IoU | Pd | Fa (×10⁻⁶) |\n"
          "|---|---|---|---|---|---|")
    b1 = "\n".join(f"| {r['config']} | {r['dataset']} | {r['n_seeds']} | "
                   f"{r['IoU']:.4f} ± {r['IoU_std']:.4f} | {r['Pd']:.4f} | {r['Fa_ppm']:.1f} |"
                   for r in t1)
    write_md("table1_ablation", h1, b1,
             "注：seed=42，单种子；IoU 为逐图平均，Pd 为质心容差 3 px 且阈值 0.5，"
             "Fa 为虚警像素占全图像素比例 ×10⁻⁶。")

    h2 = ("| Up-mode | Dataset | IoU | Pd | Fa (×10⁻⁶) | Checkerboard energy |\n"
          "|---|---|---|---|---|---|")
    b2 = "\n".join(f"| {r['up_mode']} | {r['dataset']} | {r['IoU']:.4f} | {r['Pd']:.4f} | "
                   f"{r['Fa_ppm']:.1f} | {r['checkerboard_energy']} |" for r in t2)
    write_md("table2_upsampling", h2, b2,
             "注：棋盘能量（combined_mean）只在 NUAA-SIRST 测试集上测量；NUDT 一行仅用于核对"
             "精度一致性，未做该测量，故记作「—」。")

    h4 = ("| Config | Direction | Target | IoU | Pd | Fa (×10⁻⁶) |\n"
          "|---|---|---|---|---|---|")
    b4 = "\n".join(f"| {r['config']} | {r['direction']} | {r['target_ds']} | "
                   f"{r['IoU']:.4f} | {r['Pd']:.4f} | {r['Fa_ppm']:.1f} |" for r in t4)
    write_md("table4_cross", h4, b4,
             "注：源域训练、目标域零样本测试；不做任何微调或阈值调整。")

    hr = ("| Config | IoU (s42) | IoU (s43) | Fa (s42) | Fa (s43) |\n"
          "|---|---|---|---|---|")
    br = "\n".join(f"| {r['config']} | {r['IoU_s42']:.4f} | {r['IoU_s43']:.4f} | "
                   f"{r['Fa_s42']:.1f} | {r['Fa_s43']:.1f} |" for r in repro)
    write_md("table_repro_seed43", hr, br,
             "注：NUDT-SIRST 上的第二种子复现。s42 的分支分歧不可复现，"
             "故报告中只声明「种子相关的不稳定性」。")


# --------------------------------------------------------------------------
# vérification
# --------------------------------------------------------------------------
def verify(computed: dict[str, list[dict]]) -> bool:
    ok = True
    for name, rows in computed.items():
        p = ARCHIVE / "tables" / f"{name}.csv"
        if name == "table3_main":
            continue  # recopié tel quel, déjà vérifié numériquement dans table3()
        with open(p, "r", encoding="utf-8") as f:
            ref = list(csv.DictReader(f))
        if len(ref) != len(rows):
            print(f"  [KO] {name}: {len(ref)} lignes archivées vs {len(rows)} recalculées")
            ok = False
            continue
        for a, b in zip(ref, rows):
            for k, v in b.items():
                if k not in a:
                    continue
                if isinstance(v, str) and v == "—":
                    continue
                try:
                    dv, da = float(v), float(a[k])
                except ValueError:
                    continue
                if abs(dv - da) > 1e-6 * max(1.0, abs(da)) + 6e-2:
                    print(f"  [KO] {name} {a.get('config') or a.get('up_mode')} "
                          f"{a.get('dataset')} {k}: {dv} vs {da}")
                    ok = False
        print(f"  [{'OK' if ok else 'KO'}] {name} ({len(rows)} lignes)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="compare les valeurs recalculées aux CSV archivés")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    t1, t2, t3, t4, repro = table1(), table2(), table3(), table4(), table_repro()

    if args.verify:
        ok = verify({"table1_ablation": t1, "table2_upsampling": t2,
                     "table4_cross": t4, "table_repro_seed43": repro})
        print("VERIFY:", "OK" if ok else "ECHEC")
        if not ok:
            raise SystemExit(1)

    write_csv("table1_ablation", t1)
    write_csv("table2_upsampling", t2)
    write_csv("table4_cross", t4)
    write_csv("table_repro_seed43", repro)
    emit_md_tables(t1, t2, t4, repro)

    # Tableau 3 : recopié de l'archive (colonnes Source incluses), + md d'origine
    shutil.copyfile(ARCHIVE / "tables" / "table3_main.csv", OUT / "table3_main.csv")
    shutil.copyfile(ARCHIVE / "tables" / "table3_main.md", OUT / "table3_main.md")

    print(f"Tableaux écrits dans {OUT}")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
