# 🗺️ Map Raster Classifier: Drawn or Satellite?

> **Goal:** look at a map image (a tile or a Google Maps screenshot) and say what kind of map it is:
> **drawn** (road / terrain map) or **satellite** photo. If the image is not clearly a map, say **"no classification"**.

---

## 🔄 The pipeline at a glance

```
 ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐   ┌───────────────┐   ┌──────────────┐
 │ 1. Image in  │ → │ 2. Prepare   │ → │ 3. Features      │ → │ 4. Score      │ → │ 5. Decision  │
 │ tile or      │   │ JPEG + crop  │   │ EfficientNet     │   │ p × familiar- │   │ drawn /      │
 │ screenshot   │   │ to 224×224   │   │ 1,280 + 11 stats │   │ ity, per class│   │ satellite /  │
 └──────────────┘   └──────────────┘   └──────────────────┘   └───────────────┘   │ no class.    │
                                                                                  └──────────────┘
```

---

## 🧠 Three ideas you need first

| Term | In simple words |
|---|---|
| **ImageNet** | A huge public collection of about **1.3 million photos** in **1,000 categories** (dogs, cars, cups…). It is the standard "school" where vision models learn to see. |
| **Pretrained** | A model that **already learned on ImageNet**. We don't train it again: we reuse what it learned (edges, textures, shapes) as a ready-made "eye". |
| **EfficientNet-B0** | A small, fast neural network (CNN) from Google, with about **4 million parameters**. We cut off its last layer, so instead of naming an ImageNet category it returns **1,280 numbers** that describe the image: its *fingerprint*. |

---

## 🧩 Step by step

**1. Data.** ~78,000 ground-truth map tiles (256×256 px) of the Tel Aviv area, in folders `road`, `terrain` and `satellite`.
Road and terrain tiles turned out to be **pixel-identical**, so they form one class: **drawn**.

**2. Fair split.** Tiles are grouped by area (squares of ~2.4 km). Half of the areas are used only for **testing**,
so a test tile is never right next to a training tile.

**3. Clean training set.** From the training areas we take **1,500 tiles per class**. We skip:
- **empty tiles** (fewer than 2% edge pixels: open sea, blank background), which teach nothing about the map type;
- **near-duplicate tiles**.

**4. Prepare each image.** Re-save it as JPEG (so PNG vs JPEG files look the same), then cut square views and resize them to 224×224.
A big screenshot gets up to 5 views, and their fingerprints are averaged.

**5. Features.** Each image becomes **1,291 numbers**:
**1,280** from pretrained EfficientNet, plus **11 simple measurements** (number of colours, flat areas, edges, saturation, green share…).

**6. Classifier.** One **logistic regression** per class, each learning "drawn or not?" / "satellite or not?".
It outputs **p**: how sure it is about the class *if the image is a map*.

**7. Familiarity: "does it look like a map I know?"**
- **Fingerprint check:** distance to the 5 most similar training tiles, compared with 500 extra held-out tiles per class.
- **Simple check:** an image with almost no detail, or one that is mostly pure white, is unlike any map tile.

**8. Decision.** For each class: **score = p × familiarity** (0 to 1).
The best score must reach the **threshold (0.65)**. Otherwise the answer is **"no classification"**.

**9. Web UI.** Upload any image and see both scores, the decision and a threshold slider.

---

## 📊 Results (images never seen in training)

| Test | Result |
|---|---|
| 🧱 Test tiles with content (6,529) | **99.8%** correct |
| 📱 Google Maps phone screenshots (300) | **92.7%** correct |
| ❌ Wrong class (drawn ↔ satellite) | **0** |
| 🚫 Non-map test images (documents, charts, web pages…) | **96%** get "no classification" |
| 🌊 Nearly empty tiles (sea, blank) | "no classification" by design: there's not enough detail to tell |

> 💡 **Key lesson:** the model only learned from what we showed it. Cleaning the training data
> (removing empty tiles) mattered more than any change to the model itself.
