"""Empaquette les deux archives livrables.

  ODWR-UNet_数据与结果.zip : rapport, annexe, tableaux, archive E0–E5
  ODWR-UNet_图表.zip       : figures (dont les deux variantes de la figure 3)

L'archive brute `results_archive/` est conservée telle quelle, à l'exception des
journaux de débogage transitoires (`ODWR_A3_debug_*`, `ODWR_A3_direct_*`).

Usage :
    python scripts/package.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DELIV = ROOT / "deliveries"
ARCHIVE = ROOT / "results_archive"
FIGS = ROOT / "figures_archive"

SKIP_PREFIXES = ("ODWR_A3_debug_", "ODWR_A3_direct_")
SKIP_SUFFIXES = (".pyc",)


def add_tree(zf: zipfile.ZipFile, src: Path, arc_prefix: str) -> int:
    n = 0
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.suffix in SKIP_SUFFIXES:
            continue
        if any(p.name.startswith(s) for s in SKIP_PREFIXES):
            continue
        zf.write(p, f"{arc_prefix}/{p.relative_to(src).as_posix()}")
        n += 1
    return n


def build() -> None:
    z1 = DELIV / "ODWR-UNet_数据与结果.zip"
    with zipfile.ZipFile(z1, "w", zipfile.ZIP_DEFLATED) as zf:
        n = 0
        for name in ("ODWR_UNet_实验进展与分析_中文.md", "附_真实结果与改写说明.md"):
            zf.write(DELIV / name, f"report/{name}")
            n += 1
        n += add_tree(zf, DELIV / "tables", "tables")
        for sub in ("E0", "E1", "E2", "E3", "E4", "E5"):
            n += add_tree(zf, ARCHIVE / sub, sub)
    print(f"{z1.name}: {n} fichiers, {z1.stat().st_size / 1e6:.1f} Mo")

    z2 = DELIV / "ODWR-UNet_图表.zip"
    with zipfile.ZipFile(z2, "w", zipfile.ZIP_DEFLATED) as zf:
        n = add_tree(zf, FIGS, "figures")
        for p in sorted((DELIV / "figures").glob("*")):
            if p.is_file():
                zf.write(p, f"figures/{p.name}")
                n += 1
    print(f"{z2.name}: {n} fichiers, {z2.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    build()
