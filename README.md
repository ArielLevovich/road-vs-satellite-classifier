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
bash scripts/start_ui.sh          # Windows: scripts\start_ui.bat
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

## 🔒 Closed network: 3 versions (real sizes)

| # | Version | 🐧 Linux | 🪟 Windows | Where to get it |
|:---:|---|:---:|:---:|---|
| 1️⃣ | ▶️ **Run** | **0.43 GB** | **0.31 GB** | this repo (54 MB) + packages zip from **[Releases](../../releases/latest)** (Linux 375 MB · Windows 259 MB) |
| 2️⃣ | 🔁 **Run + retrain** | **1.91 GB** | **1.80 GB** | 1️⃣ + data from the private **full** repo (+1.48 GB) |
| 3️⃣ | 🧪 **Run + retrain + tests** | **1.98 GB** | **1.87 GB** | 2️⃣ + test pictures (+73 MB) |

<details>
<summary><b>What's in each version</b></summary>

| Part | Size | In |
|---|:---:|:---:|
| 🧠 code + trained model + EfficientNet weights + demo | 54 MB | 1️⃣ 2️⃣ 3️⃣ |
| 📦 Python 3.12 packages (Linux / Windows) | 375 / 259 MB | 1️⃣ 2️⃣ 3️⃣ |
| 🧱 map tiles road / terrain / satellite | 937 MB | 2️⃣ 3️⃣ |
| 📱 Google Maps screenshots | 214 MB | 2️⃣ 3️⃣ |
| 💾 saved image vectors + tile index | 206 MB | 2️⃣ 3️⃣ |
| 🖼️ generated "not a map" training pictures | 125 MB | 2️⃣ 3️⃣ |
| 🚫 generated non-map test pictures | 63 MB | 3️⃣ |
| 🙋 real test images, UI uploads + their vectors | 10 MB | 3️⃣ |
</details>

### 📦 Install with no internet

| Step | 🐧 Linux | 🪟 Windows |
|:---:|---|---|
| 1 | unzip `packages-linux-py312.zip` in this folder | unzip `packages-windows-py312.zip` in this folder |
| 2 | `bash packages-linux-py312/install.sh` | `packages-windows-py312\install.bat` |
| 3 | `bash scripts/start_ui.sh` | `scripts\start_ui.bat` |
| 4 | open **http://localhost:8050** | open **http://localhost:8050** |

> [!IMPORTANT]
> Needs **Python 3.12** (64-bit). The packages are the **exact versions** in `requirements.txt` —
> the model file only loads with **scikit-learn 1.7.2**.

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
