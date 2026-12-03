# Classifier with a "not a map" class

Maps = clean RASTER tiles + Google Maps app screenshots. Not a map = generated ordinary pictures (12 kinds). Everything below is measured on images NOT used for training.

Test sets: 480 generated non-map pictures (other seed), 32 real non-map images (sklearn:china.jpg, sklearn:flower.jpg, Screenshot (5).png, Screenshot 2026-05-05 164356.png, nothing.jpg, 20261203_130929_nothing.jpg, 20261203_130935_Screenshot__2_.png, 20261203_130940_Screenshot_2026-04-27_193037.png, 20261203_131936_לוגו_צבעים_2.png, 20261203_132139_Screenshot_2026-05-05_145324.png, 20261203_132146_Screenshot_2026-05-19_125959.png, 20261203_132204_156397_106399_18.jpg, 20261203_132254_1223_828_11.jpg, 20261203_132624_156339_106501_18.jpg, 20261203_132632_156340_106529_18.jpg, 20261203_133616_1223_828_11.jpg, 20261203_133632_156339_106551_18.jpg, 20261203_133652_9776_6651_14.jpg, 20261203_133706_78215_53185_17.jpg, 20261203_133717_nothing.png, 20261203_133721_Screenshot_2026-04-27_194132.png, 20261203_133724_Screenshot_2026-04-27_190829.png, 20261203_133729_Screenshot_2026-05-09_100221.png, 20261203_133736_Screenshot_2026-05-24_103506.png, 20261203_133742_Screenshot_2026-06-10_101458.png, 20261203_133814_Screenshot_2026-06-04_160355.png, 20261203_134312_WhatsApp_Image_2026-12-03_at_15.42.50.jpeg, 20261203_135236_Screenshot_2026-05-05_164356.png, 20261203_135304_Screenshot_2026-06-22_115025.png, 20261203_135519_1223_829_11.jpg, 20261203_135639_156339_106542_18.jpg, 20261203_135657_9775_6645_14.jpg), 157 phone screenshots, 6,529 tiles with content, 3,471 nearly empty tiles.

## Best threshold per model

| Model | Threshold | Non-map pictures accepted | Real non-map accepted | Screenshots correct | Content tiles correct | Empty tiles correct | Wrong class |
|---|---|---|---|---|---|---|---|
| previous UI model | 0.52 | 0.0% | 12 of 32 | 100.0% | 99.8% | 24.0% | 0 |
| not-a-map + p only | 0.36 | 0.2% | 13 of 32 | 100.0% | 99.9% | 26.3% | 3 |
| not-a-map + cnn **(chosen)** | 0.52 | 0.0% | 12 of 32 | 100.0% | 99.8% | 24.0% | 0 |
| not-a-map + cnn+stats | 0.32 | 0.2% | 11 of 32 | 97.5% | 99.9% | 3.9% | 0 |

## Non-map pictures accepted, by kind (at each model's best threshold)

| Kind | previous UI model | not-a-map + p only | not-a-map + cnn | not-a-map + cnn+stats | chosen, kind NOT in training (leave-one-out) @ 0.52 |
|---|---|---|---|---|---|
| article | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 |
| blank | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 8 of 40 |
| browser | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 |
| chart | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 |
| code | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 |
| console | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 |
| diagram | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 26 of 40 |
| document | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 |
| photo | 0 of 40 | 1 of 40 | 0 of 40 | 1 of 40 | 1 of 40 |
| table | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 |
| texture | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 7 of 40 |
| webui | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 | 0 of 40 |

## Real non-map images (chosen model)

| Image | drawn | satellite | Decision |
|---|---|---|---|
| sklearn:china.jpg | 0.00 | 0.00 | none |
| sklearn:flower.jpg | 0.00 | 0.00 | none |
| Screenshot (5).png | 0.00 | 0.00 | none |
| Screenshot 2026-05-05 164356.png | 0.00 | 0.00 | none |
| nothing.jpg | 0.00 | 0.00 | none |
| 20261203_130929_nothing.jpg | 0.00 | 0.00 | none |
| 20261203_130935_Screenshot__2_.png | 0.00 | 0.00 | none |
| 20261203_130940_Screenshot_2026-04-27_193037.png | 0.00 | 0.00 | none |
| 20261203_131936_לוגו_צבעים_2.png | 0.01 | 0.00 | none |
| 20261203_132139_Screenshot_2026-05-05_145324.png | 0.00 | 0.00 | none |
| 20261203_132146_Screenshot_2026-05-19_125959.png | 0.00 | 0.00 | none |
| 20261203_132204_156397_106399_18.jpg | 1.00 | 0.00 | drawn |
| 20261203_132254_1223_828_11.jpg | 0.00 | 1.00 | satellite |
| 20261203_132624_156339_106501_18.jpg | 0.00 | 0.99 | satellite |
| 20261203_132632_156340_106529_18.jpg | 0.00 | 1.00 | satellite |
| 20261203_133616_1223_828_11.jpg | 0.00 | 1.00 | satellite |
| 20261203_133632_156339_106551_18.jpg | 0.00 | 1.00 | satellite |
| 20261203_133652_9776_6651_14.jpg | 1.00 | 0.00 | drawn |
| 20261203_133706_78215_53185_17.jpg | 1.00 | 0.00 | drawn |
| 20261203_133717_nothing.png | 0.00 | 0.00 | none |
| 20261203_133721_Screenshot_2026-04-27_194132.png | 0.01 | 0.00 | none |
| 20261203_133724_Screenshot_2026-04-27_190829.png | 0.00 | 0.00 | none |
| 20261203_133729_Screenshot_2026-05-09_100221.png | 0.01 | 0.00 | none |
| 20261203_133736_Screenshot_2026-05-24_103506.png | 0.00 | 0.38 | none |
| 20261203_133742_Screenshot_2026-06-10_101458.png | 0.11 | 0.00 | none |
| 20261203_133814_Screenshot_2026-06-04_160355.png | 0.01 | 0.00 | none |
| 20261203_134312_WhatsApp_Image_2026-12-03_at_15.42.50.jpeg | 1.00 | 0.00 | drawn |
| 20261203_135236_Screenshot_2026-05-05_164356.png | 0.00 | 0.00 | none |
| 20261203_135304_Screenshot_2026-06-22_115025.png | 0.00 | 0.00 | none |
| 20261203_135519_1223_829_11.jpg | 0.00 | 1.00 | satellite |
| 20261203_135639_156339_106542_18.jpg | 0.00 | 1.00 | satellite |
| 20261203_135657_9775_6645_14.jpg | 1.00 | 0.00 | drawn |

## Threshold curve of the chosen model

| Threshold | Non-map accepted | Real non-map accepted | Screenshots correct | Content tiles | Empty tiles | Wrong |
|---|---|---|---|---|---|---|
| 0.30 | 0.2% | 13 | 100.0% | 99.9% | 28.9% | 1 |
| 0.35 | 0.2% | 13 | 100.0% | 99.9% | 25.7% | 0 |
| 0.40 | 0.2% | 12 | 100.0% | 99.9% | 25.2% | 0 |
| 0.45 | 0.2% | 12 | 100.0% | 99.9% | 24.5% | 0 |
| 0.50 | 0.0% | 12 | 100.0% | 99.8% | 24.2% | 0 |
| 0.55 | 0.0% | 12 | 100.0% | 99.8% | 23.5% | 0 |
| 0.60 | 0.0% | 12 | 100.0% | 99.7% | 22.9% | 0 |
| 0.65 | 0.0% | 12 | 100.0% | 99.5% | 22.0% | 0 |
| 0.70 | 0.0% | 12 | 100.0% | 99.4% | 21.1% | 0 |
| 0.75 | 0.0% | 12 | 100.0% | 99.3% | 20.4% | 0 |
| 0.80 | 0.0% | 12 | 100.0% | 99.1% | 19.7% | 0 |
| 0.85 | 0.0% | 12 | 99.4% | 98.8% | 19.0% | 0 |
| 0.90 | 0.0% | 12 | 99.4% | 98.5% | 18.1% | 0 |
| 0.95 | 0.0% | 12 | 99.4% | 98.1% | 16.8% | 0 |

## Generated non-map pictures still accepted by the chosen model (0)


Model: `models/raster_classifier.joblib`, used in the UI with threshold **0.70** (the curve above is flat from 0.50 to 0.80). Run time 144 s.
