# ODWR-UNet — Orthogonal Dual-Branch Wavelet Resampling for Infrared Small Target Detection

Dépôt de recherche reproduisant les expériences du papier ICCAR 2027 : modèle, boucle
d'entraînement, évaluation unifiée, tableaux, figures et archive des résultats.

Tout ce qui figure dans `results_archive/` a été produit par le code de ce dépôt.
`scripts/build_tables.py --verify` recompte les tableaux depuis les JSON archivés et
échoue si un chiffre diffère : les valeurs du rapport sont donc vérifiables, pas déclaratives.

---

## 1. Arborescence

```
.
├── In_model_daw.py        modèle (down_mode ∈ {plain, wavelet, hwd}, up_mode ∈ {haar, deconv, bilinear, pixelshuffle})
├── In_train_daw.py        boucle d'entraînement + définitions d'étages (ABLATIONS : A1–A10, ODWR_A0–ODWR_A4)
├── In_dataset.py          jeu de données (résolution native, pad reflect multiple de 32)
├── In_loss.py             Tversky par image + focal normalisée par classe
├── In_utils.py            évaluateur de segmentation, comptage de paramètres
├── odwr_eval.py           évaluation unifiée (IoU / Pd / Fa / ROC 19 points)
├── odwr_pipeline.py       orchestrateur : check / train / eval / run / ladder
├── scripts/
│   ├── build_tables.py    rejoue les tableaux 1–4 (+ reproductibilité s43) depuis l'archive
│   └── build_figure3.py   construit les deux versions de la figure 3
├── datasets/              NUAA-SIRST (427) et NUDT-SIRST (1327) : images + masks
├── splits_std/            splits officiels (NUAA 213/214, NUDT 663/664) + summary.json
├── results_archive/       E0–E5, tableaux et rapport d'origine (immuable, source de vérité)
├── figures_archive/       figures déjà produites (fig1, fig2a–2d, fig3_scenarios)
└── deliveries/            rapport, annexe, tableaux et figures livrables
```

---

## 2. Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.10. CUDA recommandé pour l'entraînement ; tout le reste (vérifications,
tableaux, figures) tourne sur CPU.

---

## 3. Réutilisation pour de futurs entraînements

### 3.1 Vérifier que le code est intact

```bash
python odwr_pipeline.py check
```

Construit les six étages et compare le nombre de paramètres à l'archive :

| Étage | Paramètres | Archive |
|---|---|---|
| A0 (U-Net simple, down_mode=plain) | 4.892 M | 4.892 M |
| A1 (+ WaveletDown) | 3.723 M | 3.723 M |
| A2 (+ UpDual haar) | 4.711 M | 4.711 M |
| A3 (+ attention croisée, skip à porte, MSBlock, DSConv, CA) | 5.230 M | 5.230 M |
| A4 (+ a priori zéro-paramètre, supervision multi-échelle) | 5.230 M | 5.230 M |
| HWD (U-Net + Haar monobranche, contrôle) | 2.933 M | 2.933 M |

### 3.2 Entraîner un étage

```bash
# A4 sur NUDT-SIRST, protocole du papier (200 epochs, AdamW 1e-3, cosinus, résolution native)
python odwr_pipeline.py run --stage A4 --dataset NUDT-SIRST --batch 2 --grad_ckpt
```

Artefacts produits :

```
runs/ODWR_A4_NUDT-SIRST_s42/
├── ODWR_A4_aligned_NUDT-SIRST_cfull_b2_s42/
│   ├── last.pt                poids de la dernière époque (protocole : pas de early stopping)
│   └── train_console.log
└── eval/
    ├── metrics_NUDT-SIRST_test.json
    ├── per_image_NUDT-SIRST_test.json
    └── roc_NUDT-SIRST_test.json
```

### 3.3 Enchaîner l'échelle d'ablation

```bash
python odwr_pipeline.py ladder --dataset NUAA-SIRST --batch 4      # A0→A4
```

### 3.4 Évaluer un checkpoint (y compris en zéro-shot sur l'autre domaine)

```bash
python odwr_pipeline.py eval --stage A4 --ckpt runs/.../last.pt \
    --dataset NUDT-SIRST --out results/cross_NUAA2NUDT
```

### 3.5 Changer d'étage sans réécrire de code

`--stage` accepte `A0 A1 A2 A3 A4 HWD`. Les définitions vivent dans un seul endroit :
`In_train_daw.ABLATIONS` (`ODWR_A0`…`ODWR_A4`). Pour ajouter une variante, dupliquer une
entrée et la déclarer dans `odwr_pipeline.STAGES` ; `check` vérifiera sa construction.

Options utiles : `--width {lite,aligned,wide}`, `--crop N` (recadrage aléatoire à
l'entraînement, jamais de resize), `--seed`, `--epochs`, `--dry-run` (affiche la commande).

---

## 4. Reconstruire les livrables (sans réentraîner)

```bash
python scripts/build_tables.py --verify   # tableaux 1–4 + reproductibilité seed 43
python scripts/build_figure3.py           # figure 3 stricte + figure 3 par profils
```

`build_tables.py --verify` lit `results_archive/E*/…/metrics_*.json`, recalcule chaque
ligne, puis compare aux CSV archivés. Toute divergence est signalée en `[KO]`.

`build_figure3.py` classe les 664 images de test NUDT par IoU par image du modèle complet
et produit deux sélections de six images, toutes avec A4 ≥ 0.90 :

- **stricte** : les six IoU les plus élevés (tri stable, donc reproductible) ;
- **profils** : échantillonnage du point le plus éloigné dans l'espace des cinq IoU, pour
  couvrir des évolutions A0→A4 différentes.

---

## 5. Protocole d'évaluation (à ne pas modifier)

| Métrique | Définition | Implémentation |
|---|---|---|
| IoU | moyenne arithmétique des IoU par image (pas de mise en commun des pixels) | `odwr_eval.py` |
| Pd | seuil 0.5, composantes connexes, tolérance de centroïde ≤ 3 px | `odwr_eval.py` |
| Fa | pixels prédits hors cible détectée ÷ pixels totaux × 10⁶ | `odwr_eval.py` |
| ROC | seuils 0.05 → 0.95, 19 points | `odwr_eval.py --sweep` |

Trois déviations assumées, documentées dans le rapport (§3.4, §3.7, §3.8) :

1. **taille de batch** : A0–A2 en batch=4, A3/A4 en batch=2 (mémoire) ; le contrôle
   `A0_b2` quantifie l'effet (IoU −0.0044, Fa −20.3) et sert de base au gain +0.0088 ;
2. **graine unique** : seed 42 pour les résultats principaux, seed 43 uniquement pour le
   test de reproductibilité ;
3. **dernière époque** : les poids rapportés sont ceux de l'époque 200 (`last.pt`), jamais
   le meilleur point sur le test.

---

## 6. Résultats de référence (archive)

| Configuration | NUAA-SIRST IoU / Fa | NUDT-SIRST IoU / Fa |
|---|---|---|
| A0 | 0.7709 / 73.2 | 0.5849 / 296353.8 |
| A1 | 0.7592 / 105.7 | **0.9367** / **20.8** |
| A2 | 0.7610 / 71.3 | 0.9118 / 89.2 |
| A3 | 0.7668 / 120.9 | 0.8985 / 27.1 |
| A4 (complet) | **0.7753** / 71.3 | 0.9349 / 26.5 |

Détail, analyse des résultats négatifs et discussion : `deliveries/ODWR_UNet_实验进展与分析_中文.md`.

---

## 7. Données (non versionnées)

`datasets/` est exclu du dépôt (poids). Il doit contenir :

```
datasets/NUAA-SIRST/images/*.png   datasets/NUAA-SIRST/masks/*.png     (427 paires)
datasets/NUDT-SIRST/images/*.png   datasets/NUDT-SIRST/masks/*.png     (1327 paires)
```

Les masques sont binaires (0 / 255), même nom que l'image. Les splits officiels sont déjà
versionnés dans `splits_std/` (NUAA 213/214, NUDT 663/664) : il suffit de déposer les images.
`make_splits_std.py` régénère ces fichiers depuis `datasets/` si besoin.

Pour vérifier que tout est en place avant un entraînement :

```bash
python odwr_pipeline.py check
```

---

## 8. 中文摘要

本仓库复现 ICCAR 2027 论文 ODWR-UNet 的全部实验：模型、训练、统一评测、表格与图。
`python odwr_pipeline.py check` 会重建 A0–A4 与 HWD 六个档位并核对参数量；
`python odwr_pipeline.py run --stage A4 --dataset NUDT-SIRST` 可直接开始新的训练；
`python scripts/build_tables.py --verify` 从归档指标重算表 1–4 并逐值校验。
`results_archive/` 是不可修改的结果源（E0–E5 + 原始报告），`deliveries/` 是交付件。
