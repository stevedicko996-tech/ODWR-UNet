"""
ODWR-UNet unified evaluation (v2).
Reuses the EXACT training data pipeline (In_dataset.TinyObjDataset + PadCollate,
PAD_MULTIPLE=32, reflect padding) to eliminate preprocessing mismatch.

Metrics per spec:
  - Pd: threshold 0.5, connected components, 3-pixel centroid tolerance
  - Fa: false-alarm pixels (predicted fg not attributable to a detected target) / total px, x10^-6
  - IoU: pixel-level TP/(TP+FP+FN)
  - ROC: threshold sweep 0->1

Usage:
  python odwr_eval.py --ckpt <path> --ablate ODWR_A4 --datasets NUAA-SIRST --split test --sweep
"""
import os, sys, json, argparse
import numpy as np
from pathlib import Path
from scipy import ndimage
import torch
from torch.utils.data import DataLoader

_root_env = os.environ.get("ODWR_ROOT", "")
if _root_env:
    ROOT = Path(_root_env)
else:
    # Racine du depot = dossier de ce script, qui doit contenir datasets/ et splits_std/.
    # Resolution portable : ODWR_ROOT > dossier du script > ancien chemin absolu.
    _here = Path(__file__).resolve().parent
    _legacy = Path(r"D:\agy\wavelet_DAW-Net")
    ROOT = _here if (_here / "splits_std").is_dir() else (
        _legacy if _legacy.is_dir() else _here)
sys.path.insert(0, str(ROOT))
from In_train_daw import build_from_cfg, ABLATIONS
from In_dataset import TinyObjDataset, PadCollate, PAD_MULTIPLE


def compute_pd_fa_iou(pred_binary, gt_binary):
    """Pd (3px centroid tol), Fa (x10^-6), IoU (pixel)."""
    tp = int(np.count_nonzero(pred_binary & gt_binary))
    fp = int(np.count_nonzero(pred_binary & ~gt_binary))
    fn = int(np.count_nonzero(~pred_binary & gt_binary))
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0

    gt_lab, gt_n = ndimage.label(gt_binary)
    pred_lab, pred_n = ndimage.label(pred_binary)

    gt_c = []
    for k in range(1, gt_n + 1):
        ys, xs = np.nonzero(gt_lab == k)
        gt_c.append((ys.mean(), xs.mean()))
    pred_c = []
    for k in range(1, pred_n + 1):
        ys, xs = np.nonzero(pred_lab == k)
        pred_c.append((ys.mean(), xs.mean(), k))

    n_hit = 0
    detected = set()
    for gy, gx in gt_c:
        bd, bp = 1e18, None
        for py, px, pid in pred_c:
            d = ((gy - py) ** 2 + (gx - px) ** 2) ** 0.5
            if d < bd:
                bd, bp = d, pid
        if bd <= 3.0:
            n_hit += 1
            detected.add(bp)

    pd = n_hit / gt_n if gt_n > 0 else 1.0

    det_mask = np.zeros_like(pred_binary)
    for pid in detected:
        det_mask |= (pred_lab == pid)
    fa_px = int(np.count_nonzero(pred_binary & ~det_mask))
    total_px = pred_binary.size
    fa = fa_px / total_px * 1e6 if total_px > 0 else 0.0

    return {"Pd": pd, "Fa_ppm": fa, "IoU": iou, "TP": tp, "FP": fp, "FN": fn,
            "n_gt": gt_n, "n_hit": n_hit, "fa_pixels": fa_px, "total_pixels": total_px}


@torch.no_grad()
def evaluate(model, dataset_name, split, device, thr=0.5, sweep_thrs=None, batch=4, probs_dir=None):
    """Évalue un modèle, ou un dossier de cartes de probabilité externes.

    probs_dir : si fourni, ``model`` est ignoré et chaque carte est lue depuis
    ``<probs_dir>/<stem>.npy`` (probabilité de la classe cible, résolution d'origine).
    Les définitions de métriques sont identiques dans les deux modes : c'est le
    même code d'accumulation, seule la source des probabilités change.
    """
    if model is not None:
        model.eval()
    if probs_dir is not None:
        batch = 1  # une image à la fois : les cartes externes ont des tailles variables
    ds = TinyObjDataset(data_root=str(ROOT / "datasets"), splits_dir=str(ROOT / "splits_std"),
                        dataset=dataset_name, split=split, crop=0, augment=False)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0,
                        collate_fn=PadCollate(PAD_MULTIPLE))
    print(f"  {dataset_name}/{split}: {len(ds)} images")

    acc = {"TP": 0, "FP": 0, "FN": 0, "gt_n": 0, "hit": 0, "fa_px": 0, "total_px": 0,
           "iou_sum": 0.0, "n_img": 0}
    per_image = []
    sw = {}
    if sweep_thrs is not None:
        sw = {float(t): dict(TP=0, FP=0, FN=0, gt_n=0, hit=0, fa_px=0, total_px=0, iou_sum=0.0, n_img=0) for t in sweep_thrs}

    for bt in loader:
        img = bt["image"].to(device)
        msk = bt["mask"].to(device)
        valid = bt["valid"].to(device)
        stems = bt["stem"]

        if probs_dir is not None:
            prob = np.stack([np.load(Path(probs_dir) / f"{s}.npy") for s in stems])
        else:
            out = model(img)
            prob = torch.softmax(out["logits"].float(), dim=1)[:, 1].cpu().numpy()
        msk_np = msk[:, 0].cpu().numpy()
        val_np = valid[:, 0].cpu().numpy()

        for i in range(img.shape[0]):
            v = val_np[i]
            rows = np.any(v > 0, axis=1)
            cols = np.any(v > 0, axis=0)
            ih = int(rows.sum()); iw = int(cols.sum())
            if ih == 0 or iw == 0:
                continue
            p = prob[i, :ih, :iw]
            g = msk_np[i, :ih, :iw] > 0.5

            m = compute_pd_fa_iou(p >= thr, g)
            acc["TP"] += m["TP"]; acc["FP"] += m["FP"]; acc["FN"] += m["FN"]
            acc["gt_n"] += m["n_gt"]; acc["hit"] += m["n_hit"]
            acc["fa_px"] += m["FP"]; acc["total_px"] += m["total_pixels"]
            acc["iou_sum"] += m["IoU"]; acc["n_img"] += 1
            per_image.append({"name": stems[i], **m})

            if sweep_thrs is not None:
                for t in sweep_thrs:
                    mt = compute_pd_fa_iou(p >= t, g)
                    s = sw[float(t)]
                    s["TP"] += mt["TP"]; s["FP"] += mt["FP"]; s["FN"] += mt["FN"]
                    s["gt_n"] += mt["n_gt"]; s["hit"] += mt["n_hit"]
                    s["fa_px"] += mt["FP"]; s["total_px"] += mt["total_pixels"]
                    s["iou_sum"] += mt["IoU"]; s["n_img"] += 1

    # IoU = mean per-image IoU (IRSTD convention, matches SegEvaluator)
    iou = acc["iou_sum"] / max(acc["n_img"], 1)
    pd = acc["hit"] / acc["gt_n"] if acc["gt_n"] > 0 else 0.0
    fa = acc["fa_px"] / acc["total_px"] * 1e6 if acc["total_px"] > 0 else 0.0

    res = {"dataset": dataset_name, "split": split, "threshold": thr, "n_images": len(per_image),
           "Pd": round(pd, 6), "Fa_ppm": round(fa, 2), "IoU": round(iou, 6),
           "TP": acc["TP"], "FP": acc["FP"], "FN": acc["FN"],
           "n_gt_targets": acc["gt_n"], "n_detected": acc["hit"],
           "iou_def": "mean_per_image", "pd_def": "centroid_tol_3px",
           "fa_def": "fp_pixels/total_pixels*1e6"}

    if sweep_thrs is not None:
        roc = []
        for t in sweep_thrs:
            s = sw[float(t)]
            r_pd = s["hit"] / s["gt_n"] if s["gt_n"] > 0 else 0.0
            r_fa = s["fa_px"] / s["total_px"] * 1e6 if s["total_px"] > 0 else 0.0
            r_iou = s["iou_sum"] / max(s["n_img"], 1)
            roc.append({"threshold": float(t), "Pd": r_pd, "Fa_ppm": r_fa, "IoU": r_iou})
        res["ROC"] = roc

    return res, per_image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="checkpoint ODWR (ignoré avec --probs_dir)")
    p.add_argument("--ablate", default=None, help="config ODWR (ignoré avec --probs_dir)")
    p.add_argument("--datasets", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--state", default="model", choices=["model", "ema"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="")
    p.add_argument("--width", default="aligned")
    p.add_argument("--up_mode", default="auto",
                   help="override du up_mode (auto = celui du cfg --ablate). "
                        "Nécessaire pour évaluer les variantes E3b (deconv/pixelshuffle/bilinear).")
    p.add_argument("--down_mode", default="auto", choices=["auto", "plain", "wavelet", "hwd"],
                   help="override du down_mode (auto = celui du cfg --ablate). "
                        "hwd = U-Net+HWD monobranche.")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--probs_dir", default=None,
                   help="évaluer des cartes de probabilité externes <stem>.npy "
                        "(baselines) au lieu d'un checkpoint ODWR")
    args = p.parse_args()
    if args.probs_dir is None and (args.ckpt is None or args.ablate is None):
        p.error("--ckpt et --ablate sont requis, sauf avec --probs_dir")

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    model = None
    if args.probs_dir is None:
        cfg = dict(ABLATIONS[args.ablate])
        cfg["deep"] = cfg.get("deep", True)
        cfg.update(attn_budget=1024, attn_dim=64, attn_heads=4, win=8, wt_level=2,
                   ms_fuse_on=False, xa_v="memory")
        wmap = {"lite": (32, 64, 128, 256, 512), "aligned": (48, 96, 192, 384, 768),
                "wide": (64, 128, 256, 512, 1024)}
        cfg["width"] = wmap.get(args.width, (48, 96, 192, 384, 768))
        if args.up_mode != "auto":
            cfg["up_mode"] = args.up_mode
        if args.down_mode != "auto":
            cfg["down_mode"] = args.down_mode

        model = build_from_cfg(cfg).to(device)
        ck = torch.load(args.ckpt, map_location=device)
        state = ck.get(args.state)
        if state is None:
            state = ck.get("model", ck)
            if args.state == "ema":
                print("  WARNING: ema is None in checkpoint, falling back to model")
        model.load_state_dict(state, strict=False)
        print(f"Loaded {args.ckpt} (state={args.state}, epoch={ck.get('epoch','?')})")

    out_dir = Path(args.out) if args.out else (
        Path(args.probs_dir).parent if args.probs_dir else Path(args.ckpt).parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    sweep_thrs = np.linspace(0.05, 0.95, 19) if args.sweep else None

    for ds in args.datasets.split(","):
        ds = ds.strip()
        print(f"\n=== {ds} ({args.ablate or 'external probs'}) ===")
        res, per_image = evaluate(model, ds, args.split, device, thr=args.thr,
                                  sweep_thrs=sweep_thrs, batch=args.batch,
                                  probs_dir=args.probs_dir)
        print(f"  Pd={res['Pd']:.4f} | Fa={res['Fa_ppm']:.1f}x10^-6 | IoU={res['IoU']:.4f}")
        if args.sweep:
            best = max(res["ROC"], key=lambda r: r["IoU"])
            print(f"  Best IoU over sweep: {best['IoU']:.4f} @ thr={best['threshold']:.2f} "
                  f"(Pd={best['Pd']:.3f}, Fa={best['Fa_ppm']:.1f})")

        with open(out_dir / f"metrics_{ds}_{args.split}.json", "w") as f:
            json.dump(res, f, indent=2)
        with open(out_dir / f"per_image_{ds}_{args.split}.json", "w") as f:
            json.dump(per_image, f, indent=2)
        if args.sweep:
            with open(out_dir / f"roc_{ds}_{args.split}.json", "w") as f:
                json.dump(res["ROC"], f, indent=2)
        print(f"  saved -> {out_dir}")


if __name__ == "__main__":
    main()
