# Best threshold, judged on many misleading images

Misleading (non-map) images: 365 = 360 generated in 9 kinds (`data/misleading`, test only) + 5 real ones (your `data/non_map` images and the 2 scikit-learn photos). Never used for training.

Maps: 300 Google Maps phone screenshots, 6,529 test tiles with content (>= 2% edge pixels), 3,471 nearly empty test tiles.

Total error = misleading accepted % + screenshots missed % + content tiles missed % (lower is better).

## Best threshold per model

| Model | Best threshold | Misleading accepted | Screenshots correct | Content tiles correct | Empty tiles correct | Wrong class | Total error |
|---|---|---|---|---|---|---|---|
| A original | **0.99** | 24.1% | 83.7% | 99.1% | 97.5% | 0 | 0.414 |
| B clean v1 (UI now) | **0.84** | 23.3% | 93.0% | 99.2% | 25.4% | 0 | 0.311 |
| C clean v2 (+detail/white check) | **0.57** | 5.5% | 94.7% | 99.9% | 0.9% | 0 | 0.109 |

## Misleading images accepted as a map, by kind (each model at its best threshold)

| Kind | A original @ 0.99 | B clean v1 (UI now) @ 0.84 | C clean v2 (+detail/white check) @ 0.57 |
|---|---|---|---|
| chart | 19 of 40 | 20 of 40 | 1 of 40 |
| code | 0 of 40 | 0 of 40 | 1 of 40 |
| console | 0 of 40 | 1 of 40 | 5 of 40 |
| diagram | 25 of 40 | 33 of 40 | 2 of 40 |
| document | 0 of 40 | 0 of 40 | 0 of 40 |
| photo | 0 of 40 | 0 of 40 | 1 of 40 |
| table | 0 of 40 | 0 of 40 | 0 of 40 |
| texture | 5 of 40 | 0 of 40 | 1 of 40 |
| webui | 38 of 40 | 29 of 40 | 8 of 40 |
| your images / sklearn photos | 1 of 5 | 2 of 5 | 1 of 5 |

## Whole curve (every 0.05)

### A original

| Threshold | Misleading accepted | Screenshots correct | Content tiles correct | Empty tiles correct | Wrong class | Total error |
|---|---|---|---|---|---|---|
| 0.50 | 72.3% | 95.3% | 100.0% | 100.0% | 1 | 0.770 |
| 0.55 | 69.0% | 95.0% | 100.0% | 100.0% | 0 | 0.741 |
| 0.60 | 66.3% | 95.0% | 100.0% | 100.0% | 0 | 0.713 |
| 0.65 | 59.7% | 95.0% | 100.0% | 100.0% | 0 | 0.648 |
| 0.70 | 54.0% | 95.0% | 99.9% | 99.9% | 0 | 0.590 |
| 0.75 | 49.0% | 93.7% | 99.8% | 99.8% | 0 | 0.555 |
| 0.80 | 44.4% | 93.3% | 99.8% | 99.6% | 0 | 0.513 |
| 0.85 | 41.1% | 92.3% | 99.8% | 99.4% | 0 | 0.490 |
| 0.90 | 36.2% | 89.7% | 99.6% | 99.2% | 0 | 0.469 |
| 0.95 | 30.4% | 88.0% | 99.4% | 98.8% | 0 | 0.430 |
| 0.97 | 27.9% | 86.3% | 99.3% | 98.5% | 0 | 0.423 |
| 0.98 | 26.3% | 85.7% | 99.2% | 98.4% | 0 | 0.414 |
| 0.99 | 24.1% | 83.7% | 99.1% | 97.5% | 0 | 0.414 |

### B clean v1 (UI now)

| Threshold | Misleading accepted | Screenshots correct | Content tiles correct | Empty tiles correct | Wrong class | Total error |
|---|---|---|---|---|---|---|
| 0.50 | 51.0% | 97.7% | 100.0% | 37.4% | 0 | 0.533 |
| 0.55 | 47.1% | 97.3% | 99.9% | 35.0% | 0 | 0.499 |
| 0.60 | 41.9% | 95.7% | 99.9% | 31.9% | 0 | 0.463 |
| 0.65 | 37.5% | 95.3% | 99.8% | 29.8% | 0 | 0.424 |
| 0.70 | 34.2% | 95.3% | 99.6% | 28.4% | 0 | 0.393 |
| 0.75 | 30.1% | 94.7% | 99.4% | 27.4% | 0 | 0.361 |
| 0.80 | 26.6% | 94.0% | 99.3% | 26.3% | 0 | 0.332 |
| 0.85 | 23.0% | 92.3% | 99.2% | 25.0% | 0 | 0.315 |
| 0.90 | 21.6% | 89.3% | 98.8% | 21.9% | 0 | 0.335 |
| 0.95 | 19.7% | 85.0% | 98.5% | 19.0% | 0 | 0.362 |
| 0.97 | 18.9% | 82.7% | 98.3% | 18.1% | 0 | 0.379 |
| 0.98 | 17.8% | 81.3% | 98.3% | 17.4% | 0 | 0.382 |
| 0.99 | 15.9% | 78.3% | 98.2% | 16.1% | 0 | 0.394 |

### C clean v2 (+detail/white check)

| Threshold | Misleading accepted | Screenshots correct | Content tiles correct | Empty tiles correct | Wrong class | Total error |
|---|---|---|---|---|---|---|
| 0.50 | 7.9% | 95.0% | 100.0% | 1.6% | 0 | 0.130 |
| 0.55 | 6.6% | 95.0% | 99.9% | 1.0% | 0 | 0.117 |
| 0.60 | 4.9% | 93.0% | 99.9% | 0.6% | 0 | 0.120 |
| 0.65 | 3.8% | 92.7% | 99.8% | 0.2% | 0 | 0.114 |
| 0.70 | 3.8% | 92.7% | 99.6% | 0.0% | 0 | 0.116 |
| 0.75 | 3.3% | 91.7% | 99.2% | 0.0% | 0 | 0.124 |
| 0.80 | 2.7% | 90.3% | 99.0% | 0.0% | 0 | 0.134 |
| 0.85 | 2.2% | 88.3% | 98.7% | 0.0% | 0 | 0.152 |
| 0.90 | 2.2% | 85.3% | 98.1% | 0.0% | 0 | 0.187 |
| 0.95 | 2.2% | 80.7% | 97.8% | 0.0% | 0 | 0.237 |
| 0.97 | 1.6% | 78.3% | 97.6% | 0.0% | 0 | 0.257 |
| 0.98 | 1.6% | 77.0% | 97.6% | 0.0% | 0 | 0.271 |
| 0.99 | 1.6% | 74.0% | 97.4% | 0.0% | 0 | 0.302 |

## Misleading images still accepted by C clean v2 (+detail/white check) at 0.57

- diagram_035.png: score 1.00
- webui_023.png: score 1.00
- webui_032.png: score 1.00
- diagram_025.png: score 1.00
- webui_007.png: score 0.99
- webui_029.png: score 0.99
- Screenshot (5).png: score 0.97
- webui_022.png: score 0.97
- webui_013.png: score 0.84
- webui_009.png: score 0.81
- console_000.png: score 0.79
- console_024.png: score 0.76
- webui_005.png: score 0.75
- console_022.png: score 0.74
- texture_014.png: score 0.62
- console_010.png: score 0.62
- console_035.png: score 0.61
- photo_010.png: score 0.60
- chart_021.png: score 0.60
- code_003.png: score 0.59
