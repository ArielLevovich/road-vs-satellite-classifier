# Cleaner training set: old model vs new model

Same score (p x familiarity), same threshold 0.7. Only the training data changed.

## What changed in training

| | Old model | New model |
|---|---|---|
| Training tiles per class | 1,500 drawn + 1,500 satellite (random) | 1,500 drawn + 1,500 satellite (clean) |
| Empty tiles (< 2% edge pixels) | kept | removed |
| Near-duplicates (cosine < 0.02) | kept | removed |
| Familiarity range from | training tiles themselves | 500 held-out clean tiles per class |
| Familiarity also checks edge share + pure-white share | no | yes (range of the class tiles) |
| tau drawn / satellite | 0.402 / 0.550 | 0.384 / 0.516 |

Tiles looked at to get 2,000 clean ones: drawn 2,951 (951 empty, 0 duplicates skipped), satellite 2,383 (379 empty, 4 duplicates skipped).

## 1. Images that are NOT maps (should be "no classification")

Blank / flat images are generated for this test only. Score = the highest of the two class scores.

| Image | Old: score -> decision | New: score -> decision |
|---|---|---|
| white | 1.00 -> drawn | 0.00 -> none |
| white + blue strip | 1.00 -> drawn | 0.00 -> none |
| white + blue blob | 1.00 -> drawn | 0.00 -> none |
| white + blue half | 0.99 -> drawn | 0.00 -> none |
| light blue | 1.00 -> drawn | 0.00 -> none |
| map water blue | 1.00 -> drawn | 0.00 -> none |
| map background beige | 1.00 -> drawn | 0.00 -> none |
| light gray | 1.00 -> drawn | 0.00 -> none |
| mid gray | 0.80 -> drawn | 0.01 -> none |
| black | 0.77 -> satellite | 0.01 -> none |
| dark sea blue | 0.60 -> none | 0.01 -> none |
| green | 0.72 -> drawn | 0.00 -> none |
| white + noise | 1.00 -> drawn | 0.01 -> none |
| white + blue + noise | 0.99 -> drawn | 0.01 -> none |
| white-blue gradient | 1.00 -> drawn | 0.00 -> none |
| white + text | 1.00 -> drawn | 0.00 -> none |
| text page | 0.74 -> drawn | 0.01 -> none |
| text page, large font | 0.54 -> none | 0.01 -> none |
| text page, 4 lines | 1.00 -> drawn | 0.00 -> none |
| text page, title only | 1.00 -> drawn | 0.00 -> none |
| text page, blue text | 0.67 -> none | 0.01 -> none |
| text page, script font | 0.70 -> drawn | 0.01 -> none |
| text page, off-white paper | 0.72 -> drawn | 0.54 -> none |
| table with numbers | 0.59 -> none | 0.01 -> none |
| sklearn:china.jpg | 0.76 -> satellite | 0.52 -> none |
| sklearn:flower.jpg | 0.13 -> none | 0.18 -> none |
| Screenshot (5).png | 0.97 -> drawn | 0.97 -> drawn |
| Screenshot 2026-05-05 164356.png | 0.39 -> none | 0.42 -> none |
| nothing.jpg | 1.00 -> drawn | 0.03 -> none |

Classified (wrongly) as a map: old 23 of 29, new 1 of 29.

## 2. The 10,000 test tiles (unseen places)

| Test tiles | Model | Correct | No classification | Wrong class |
|---|---|---|---|---|
| all (10,000) | old | 9,992 (99.9%) | 8 (0.1%) | 0 (0.00%) |
| all (10,000) | new | 6,500 (65.0%) | 3,500 (35.0%) | 0 (0.00%) |
| with content (>= 2% edges) (6,529) | old | 6,525 (99.9%) | 4 (0.1%) | 0 (0.00%) |
| with content (>= 2% edges) (6,529) | new | 6,500 (99.6%) | 29 (0.4%) | 0 (0.00%) |
| empty (< 2% edges) (3,471) | old | 3,467 (99.9%) | 4 (0.1%) | 0 (0.00%) |
| empty (< 2% edges) (3,471) | new | 0 (0.0%) | 3,471 (100.0%) | 0 (0.00%) |

| Test tiles by folder class | Model | Correct | No classification | Wrong class |
|---|---|---|---|---|
| drawn, with content (2,606) | old | 2,602 (99.8%) | 4 (0.2%) | 0 (0.00%) |
| drawn, with content (2,606) | new | 2,591 (99.4%) | 15 (0.6%) | 0 (0.00%) |
| drawn, empty (2,394) | old | 2,393 (100.0%) | 1 (0.0%) | 0 (0.00%) |
| drawn, empty (2,394) | new | 0 (0.0%) | 2,394 (100.0%) | 0 (0.00%) |
| satellite, with content (3,923) | old | 3,923 (100.0%) | 0 (0.0%) | 0 (0.00%) |
| satellite, with content (3,923) | new | 3,909 (99.6%) | 14 (0.4%) | 0 (0.00%) |
| satellite, empty (1,077) | old | 1,074 (99.7%) | 3 (0.3%) | 0 (0.00%) |
| satellite, empty (1,077) | new | 0 (0.0%) | 1,077 (100.0%) | 0 (0.00%) |

## 3. Google Maps phone screenshots

| Model | Correct | No classification | Wrong class |
|---|---|---|---|
| old (300) | 285 (95.0%) | 15 (5.0%) | 0 (0.00%) |
| new (300) | 278 (92.7%) | 22 (7.3%) | 0 (0.00%) |

New model: `models/raster_classifier_clean.joblib` (training list next to it). The UI still uses `models/raster_classifier.joblib` until we switch.

Run time 86 s.
