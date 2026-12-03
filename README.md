<div align="center">

# 🗺️ Road vs Satellite Classifier

**Upload a map image and get the answer: drawn, satellite, or not a map**

✏️ **drawn** &nbsp;·&nbsp; 🛰️ **satellite** &nbsp;·&nbsp; ❔ **no classification**

![python](https://img.shields.io/badge/python-3.12-blue)
![cpu](https://img.shields.io/badge/GPU-not%20needed-lightgrey)
![offline](https://img.shields.io/badge/works-offline-green)

📖 **How it works → [PIPELINE.md](PIPELINE.md)**

</div>

---

## 🚀 Quick start

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
bash scripts/start_ui.sh
```

Then open **http://localhost:8050** and upload an image. 🎉

> 🎬 **Presenting?** The **Demo** panel at the top feeds 10 pictures (5 🛰️ satellite + 1 ✏️ road + 4 🚫 not-a-map, from `demo/`)
> through the model step by step: **image → prepare → EfficientNet → score → answer**. Click one, or **▶ Feed all**.

---

## 📁 What's inside

| Folder | What it is |
|---|---|
| 🧠 `models/` | the trained model + EfficientNet weights |
| ⚙️ `rasterloc/` | the classifier code |
| ▶️ `scripts/` | web UI + training scripts |
| 📊 `reports/` | test results |
| 🧪 `tests/` | automatic checks |
| 🎬 `demo/` | 10 pictures for the live demo in the UI |

---

## 🔁 Retrain (needs the data)

```mermaid
flowchart LR
    A["1️⃣ prepare_data"] --> B["2️⃣ clean_training_set"] --> C["3️⃣ make_test_images"] --> D["4️⃣ train_classifier"]
```

<details>
<summary><b>Show the commands</b></summary>

```bash
python scripts/prepare_data.py --stage embed
python scripts/clean_training_set.py
python scripts/make_test_images.py --set test  --per-kind 40
python scripts/make_test_images.py --set train --per-kind 80
python scripts/train_classifier.py
```
</details>

---

## 🔒 Closed network: 3 versions

| # | Version | Size | What's in it |
|:---:|---|:---:|---|
| 1️⃣ | ▶️ **Run** | **≈ 0.4 GB** | this repo: code + trained model + EfficientNet weights (53 MB)<br/>+ Python packages (350 MB) |
| 2️⃣ | 🔁 **Run + retrain** | **≈ 1.9 GB** | 1️⃣ + 🧱 map tiles road/terrain/satellite (937 MB)<br/>+ 📱 Google Maps screenshots (214 MB)<br/>+ 🖼️ generated "not a map" training pictures (125 MB)<br/>+ 💾 saved image vectors (245 MB, save hours of computing) |
| 3️⃣ | 🧪 **Run + retrain + tests** | **≈ 2.0 GB** | 2️⃣ + 🚫 generated non-map test pictures (63 MB)<br/>+ 🙋 your real test images and UI uploads (5 MB)<br/>+ their saved vectors (5 MB)<br/>→ lets you **re-check the results** in `reports/` |

> [!IMPORTANT]
> Use **Python 3.12** and the **exact versions** in `requirements.txt`.
> The model file only loads with **scikit-learn 1.7.2**.

<details>
<summary><b>Offline install</b></summary>

```bash
# on a computer with internet
pip download -r requirements.txt -d wheels --extra-index-url https://download.pytorch.org/whl/cpu
# copy the "wheels" folder, then on the closed network
pip install --no-index --find-links wheels -r requirements.txt
```
</details>

---

## 🛠️ How the code works: pipeline and folders

```mermaid
flowchart TB
    R[("🧱 RASTER/<br/>map tiles")] --> S1["1️⃣ prepare_data.py<br/>split by area + image vectors"]
    S1 --> C[("💾 data/cache/")]
    C --> S2["2️⃣ clean_training_set.py<br/>1,500 clean tiles per class"]
    S2 --> M1[("🧠 models/<br/>raster_only_classifier")]
    S3["3️⃣ make_test_images.py"] --> N[("🖼️ data/nonmap_train/<br/>🚫 data/misleading/")]
    M1 --> S4["4️⃣ train_classifier.py"]
    N --> S4
    SC[("📱 rasterloc/screenshots/")] --> S4
    C --> S4
    S4 --> M2[("🧠 models/<br/>raster_classifier.joblib")]
    S4 --> REP[("📊 reports/")]
    M2 --> UI["🖥️ ui.py<br/>web UI"]
    UI --> UP[("🙋 data/ui_uploads/")]
```

| Step | Script | Reads from | Writes to |
|:---:|---|---|---|
| 1️⃣ | `scripts/prepare_data.py` | `RASTER/`, `data/gt_index.csv` | `data/cache/tiles/` |
| 2️⃣ | `scripts/clean_training_set.py` | `data/cache/` | `models/raster_only_classifier.*`, `reports/raster_only_report.md` |
| 3️⃣ | `scripts/make_test_images.py` | — | `data/nonmap_train/` (train), `data/misleading/` (test) |
| 4️⃣ | `scripts/train_classifier.py` | all of the above + `rasterloc/screenshots/` | `models/raster_classifier.joblib`, `reports/classifier_report.md` |
| 🖥️ | `scripts/ui.py` (via `start_ui.sh`) | `models/raster_classifier.joblib` | `data/ui_uploads/`, `logs/` |

<details>
<summary><b>What each code file does</b></summary>

| File | Role |
|---|---|
| `rasterloc/raster_classifier.py` | 🎯 the model: p × familiarity → class or "no classification" |
| `rasterloc/maptype.py` | 🔢 image → 1,291 numbers (EfficientNet + 11 measurements) |
| `rasterloc/maptype_data.py` | 🗂️ loading images, tile areas, augmentation |
| `rasterloc/data.py` · `screen.py` | 🖼️ image decoding · phone-screenshot helpers |
| `rasterloc/mem.py` | 🧯 RAM checks (keeps long jobs under the 4 GB limit) |
</details>
