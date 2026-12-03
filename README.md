# Map raster classifier: drawn / satellite / no classification

Looks at a map tile or a maps-app screenshot and answers **drawn** (road/terrain map), **satellite**,
or **no classification** (not a map, or not sure). How it works: [PIPELINE.md](PIPELINE.md).

## Run the UI
```bash
bash scripts/start_ui.sh          # web UI on port 8050, restarts itself if it stops
```
It prints the link. Uploaded images are saved in `data/ui_uploads/` (with their scores in `log.csv`).

## Project layout
```
README.md  PIPELINE.md  requirements.txt
rasterloc/                      the classifier code (Python package)
  raster_classifier.py            the model: p x familiarity, threshold -> class or "no classification"
  maptype.py                      image -> vector (EfficientNet-B0 1,280 + 11 simple measurements)
  maptype_data.py  data.py  screen.py   image loading, tile areas, phone-screenshot helpers
  mem.py                          container RAM checks (limit 4 GB, keep jobs below it)
  screenshots/maps_out/           300 Google Maps phone screenshots (road / terrain / satellite)
scripts/                        run in this order to rebuild everything
  prepare_data.py                 1. split RASTER by area, compute tile vectors
  clean_training_set.py           2. clean training tiles -> models/raster_only_classifier.*
  make_test_images.py             3. generate non-map pictures (--set train / --set test)
  train_classifier.py             4. train the UI model -> models/raster_classifier.joblib + report
  ui.py  start_ui.sh              web UI
models/
  raster_classifier.joblib        the model the UI uses (threshold stored inside)
  raster_only_classifier.joblib   RASTER-only model described in PIPELINE.md (+ its .train.csv)
  efficientnet_b0.pth             pretrained ImageNet weights (loaded offline)
data/
  gt_index.csv                    list of all RASTER tiles (path, class, x, y, z)
  non_map/                        your real non-map images - TEST ONLY
  ui_uploads/                     images uploaded in the UI - TEST ONLY
  misleading/                     generated non-map pictures - TEST ONLY
  nonmap_train/                   generated non-map pictures - training ("not a map")
  cache/                          saved vectors (re-computing them takes hours)
RASTER/                         ground-truth tiles {x}_{y}_{z} in road / terrain / satellite / hybrid
reports/                        results: classifier_report.md, raster_only_report.md, threshold_sweep.md
tests/                          python -m pytest -q tests
logs/                           UI log
```

## Rebuild from scratch
```bash
export PYTHONPATH=$PWD/.pydeps            # packages kept inside the project (survive restarts)
python scripts/prepare_data.py --stage embed
python scripts/clean_training_set.py
python scripts/make_test_images.py --set test  --per-kind 40
python scripts/make_test_images.py --set train --per-kind 80
python scripts/train_classifier.py
```

## Moving to a closed network
- **Size:** about **0.4 GB** to run (code + 2 model files of 39 MB + Python wheels), **about 2.2 GB** to also retrain
  (+ RASTER road/terrain/satellite, screenshots, generated pictures, `data/cache`).
- **Requirements:** Python 3.12 on Linux x86_64, with the exact versions in `requirements.txt` (see its header for offline install).
