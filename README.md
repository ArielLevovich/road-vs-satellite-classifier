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

---

## 📁 What's inside

| Folder | What it is |
|---|---|
| 🧠 `models/` | the trained model + EfficientNet weights |
| ⚙️ `rasterloc/` | the classifier code |
| ▶️ `scripts/` | web UI + training scripts |
| 📊 `reports/` | test results |
| 🧪 `tests/` | automatic checks |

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

## 🔒 Closed network

| | Size | What to bring |
|---|:---:|---|
| ▶️ **Run only** | **≈ 0.4 GB** | this repo (53 MB) + Python packages (350 MB) |
| 🔁 **Run + retrain** | **≈ 2.2 GB** | + map tiles, screenshots, saved vectors |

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
