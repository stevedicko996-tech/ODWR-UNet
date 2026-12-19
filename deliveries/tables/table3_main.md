| Method | Family | Dataset | IoU | Pd | Fa | Params(M) | GFLOPs | Source |
|---|---|---|---|---|---|---|---|---|
| Top-hat | model-driven | NUAA-SIRST | 0.5850 | 0.9468 | 1248.1 | n/a | n/a | measured by us, best-IoU thr=0.38 (seed-independent) |
| Top-hat | model-driven | NUDT-SIRST | 0.3512 | 0.9124 | 3999.5 | n/a | n/a | measured by us, best-IoU thr=0.46 (seed-independent) |
| LCM | model-driven | NUAA-SIRST | 0.3670 | 0.8099 | 1059.0 | n/a | n/a | measured by us, best-IoU thr=0.46 (seed-independent) |
| LCM | model-driven | NUDT-SIRST | 0.1468 | 0.5081 | 2545.0 | n/a | n/a | measured by us, best-IoU thr=0.46 (seed-independent) |
| ACM | model-driven | NUAA-SIRST | 0.6525 | 0.8973 | 63.6 | 0.3978 | 0.4023 | measured by us, retrained s42 (200 ep, unified protocol) |
| ACM | model-driven | NUDT-SIRST | 0.6844 | 0.9379 | 163.1 | 0.3978 | 0.4023 | measured by us, retrained s42 (200 ep, unified protocol) |
| ALCNet | model-driven | NUAA-SIRST | 0.6718 | 0.9278 | 119.1 | 0.427 | 0.3779 | measured by us, retrained s42 (200 ep, unified protocol) |
| ALCNet | model-driven | NUDT-SIRST | 0.7056 | 0.9308 | 119.6 | 0.427 | 0.3779 | measured by us, retrained s42 (200 ep, unified protocol) |
| U-Net+HWD | wavelet | NUAA-SIRST | 0.7122 | 0.9392 | 522.0 | 2.9333 | 44.5562 | measured by us, retrained s42 (200 ep, unified protocol) |
| U-Net+HWD | wavelet | NUDT-SIRST | 0.5613 | 0.6212 | 311868.9 | 2.9333 | 44.5562 | measured by us, retrained s42 (200 ep, unified protocol) |
| ODWR-UNet | wavelet | NUAA-SIRST | 0.7753 | 0.9544 | 71.3 | 5.23 | 75.66 | measured by us, retrained s42 (200 ep, unified protocol) |
| ODWR-UNet | wavelet | NUDT-SIRST | 0.9349 | 0.9674 | 26.4 | 5.23 | 75.66 | measured by us, retrained s42 (200 ep, unified protocol) |
