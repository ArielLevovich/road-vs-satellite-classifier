<div align="center">

# 🗺️ Drawn or Satellite?

**A classifier that looks at a map image and tells what kind of map it is**

![task](https://img.shields.io/badge/task-image%20classification-blue)
![model](https://img.shields.io/badge/model-EfficientNet--B0-orange)
![data](https://img.shields.io/badge/data-78k%20map%20tiles-green)
![hardware](https://img.shields.io/badge/runs%20on-CPU-lightgrey)

</div>

---

## 🎯 The goal

| Input | Output |
|:---:|:---:|
| 🧱 a map tile &nbsp;or&nbsp; 📱 a Google Maps screenshot | ✏️ **drawn** &nbsp;·&nbsp; 🛰️ **satellite** &nbsp;·&nbsp; ❔ **no classification** |

---

## 🔄 The pipeline

```mermaid
flowchart LR
    A["🖼️ Image"] --> B["✂️ Prepare<br/>224 × 224"]
    B --> C["🧠 EfficientNet<br/>1,280 numbers"]
    B --> D["📏 11 simple<br/>measurements"]
    C --> E["📊 Classifier<br/>p"]
    D --> E
    C --> F["🔍 Looks like<br/>a map?"]
    E --> G{"score = p × familiarity<br/>≥ 0.65 ?"}
    F --> G
    G -- yes --> H["✏️ drawn / 🛰️ satellite"]
    G -- no --> I["❔ no classification"]
```

---

## 🧠 3 words to know

> **🌍 ImageNet** — a famous collection of **1.3 million photos** in **1,000 categories** (dogs, cars, cups…). The "school" where vision models learn to see.

> **🎓 Pretrained** — a model that **already learned on ImageNet**. We reuse its knowledge as a ready-made "eye" instead of training from zero.

> **⚡ EfficientNet-B0** — a small, fast network from Google (**4 million parameters**). We remove its last layer, so it gives **1,280 numbers** that describe the image: its **fingerprint**.

---

## 🧩 Step by step

| # | Step | What happens |
|:---:|---|---|
| 1 | 📦 **Data** | ~78,000 map tiles of Tel Aviv. Road and terrain tiles are pixel-identical, so they become one class: **drawn** |
| 2 | ✂️ **Fair split** | Tiles are grouped into ~2.4 km squares. Half of the squares are kept **only for testing** |
| 3 | 🧹 **Clean** | Take **1,500 tiles per class** and skip **empty tiles** (sea, blank background) and **near-copies** |
| 4 | 🖼️ **Prepare** | Save as JPEG, cut a square, resize to **224×224** (screenshots: up to 5 squares) |
| 5 | 🔢 **Features** | **1,280** fingerprint numbers + **11** simple ones (colours, edges, green…) |
| 6 | 📊 **Classifier** | Logistic regression gives **p**: *"if it's a map, which kind?"* |
| 7 | 🔍 **Familiarity** | *"Is it close to the maps I trained on?"* Too blank or too white means unfamiliar |
| 8 | ✅ **Decision** | **score = p × familiarity.** Is the score ≥ **0.65**? Yes gives the class, no gives **no classification** |
| 9 | 🖥️ **Web UI** | Upload an image and see the scores and the decision |

---

## 📊 Results

<div align="center">

| 🧱 Map tiles | 📱 Screenshots | ❌ Wrong class | 🚫 Non-map images rejected |
|:---:|:---:|:---:|:---:|
| **99.8%** | **92.7%** | **0** | **96%** |

<sub>All tested on images the model never saw in training</sub>

</div>

---

> [!TIP]
> **💡 Key lesson:** the model learns only from what we show it.
> **Cleaning the training data** helped more than changing the model.
