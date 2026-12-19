| Up-mode | Dataset | IoU | Pd | Fa (×10⁻⁶) | Checkerboard energy |
|---|---|---|---|---|---|
| haar | NUAA-SIRST | 0.7753 | 0.9544 | 71.3 | 0.002188 |
| haar | NUDT-SIRST | 0.9349 | 0.9674 | 26.4 | — |
| bilinear | NUAA-SIRST | 0.7795 | 0.9658 | 71.7 | 0.00233 |
| deconv | NUAA-SIRST | 0.7781 | 0.9658 | 71.6 | 0.000623 |
| pixelshuffle | NUAA-SIRST | 0.7780 | 0.9544 | 60.2 | 0.003765 |

注：棋盘能量（combined_mean）只在 NUAA-SIRST 测试集上测量；NUDT 一行仅用于核对精度一致性，未做该测量，故记作「—」。
