<div align="center">

# **🧠 NCAI Computer Vision Internship**

**Applied Computer Vision Research & Deployment**
*National Center of Artificial Intelligence (NCAI) — UET Peshawar*

<p>
<img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" />
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
<img src="https://img.shields.io/badge/YOLOv8-Ultralytics-8A2BE2?style=flat-square&logo=yolo&logoColor=white" />
<img src="https://img.shields.io/badge/OpenCV-Vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white" />
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" />
<img src="https://img.shields.io/badge/Flask-Deployed-000000?style=flat-square&logo=flask&logoColor=white" />
<img src="https://img.shields.io/badge/Maintained-Yes-brightgreen?style=flat-square" />
</p>

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Internship Context](#-internship-context)
- [Repository Philosophy](#-repository-philosophy)
- [Tech Stack](#-tech-stack)
- [Repository Structure](#-repository-structure)
- [Tasks Overview](#-tasks-overview)
- [Methodology](#-methodology)
- [Skills Demonstrated](#-skills-demonstrated)
- [Getting Started](#-getting-started)
- [Roadmap](#-roadmap)
- [Author](#-author)
- [License](#-license)

---

## 🔍 Overview

This repository is a structured, task-by-task record of the applied Computer Vision work completed during my internship at **NCAI, UET Peshawar**. Rather than isolated experiments, each task here is treated as a **complete product cycle**:

```
Raw Data → Cleaning & Organization → Model Design → Training & Comparison → Evaluation → Deployment
```

The goal isn't just "does the model work" — it's **"can this be handed to someone else and be understood, reproduced, and used."**

---

## 🏢 Internship Context

| Detail | Description |
|---|---|
| **Organization** | National Center of Artificial Intelligence (NCAI), UET Peshawar |
| **Role** | Computer Vision Intern |
| **Focus Areas** | Image Classification, Semantic Segmentation, Object Detection, Classical Computer Vision, Applied Tooling |
| **Intern Background** | BS Software Engineering, University of Malakand |
| **Working Style** | Independent task ownership — from data collection to deployment |

---

## 🧭 Repository Philosophy

Three principles guide how every task in this repository is built:

**1. Structure over shortcuts**
Every model-training task follows an identical folder discipline: `data/` (or `datasets/`), `notebooks/` or `src/`, `models/`, and an `app/`/`webapp/`. No mixing of training code, data, and deployment logic — each has its own space, so anyone opening the repo instantly knows where to look.

**2. Comparison over assumption**
No task settles for a single model or a single paradigm. Classification tasks are benchmarked across a **custom-built CNN** and **transfer-learning architectures** (ResNet50, EfficientNetB0). Task 04 takes this further: it re-solves Task 03's exact segmentation problem — same dataset, same test images, same metrics — using a **classical computer vision pipeline** instead of a CNN, purely to see which approach actually wins. (Spoiler: on this dataset, classical CV did — see [Tasks Overview](#-tasks-overview).)

**3. Deployment over demonstration**
A model is not considered "done" when it hits a good accuracy score in a notebook. Tasks 01–03 are each paired with a **working Flask application**, because a model only proves itself once a real user can interact with it.

---

## 🛠️ Tech Stack

<table>
<tr>
<td valign="top" width="50%">

**🐍 Core Language**
- Python 3.9+

**🧠 Deep Learning**
- TensorFlow / Keras
- PyTorch + `segmentation_models_pytorch`
- Custom Convolutional Neural Networks
- Transfer Learning — ResNet50, EfficientNetB0

**🎯 Specialized Vision Tasks**
- Semantic Segmentation — U-Net, DeepLabV3+
- Object Detection — YOLOv8 (Ultralytics)
- Image Processing — OpenCV

**🧪 Classical Computer Vision**
- GLCM texture, Local Binary Patterns, autocorrelation
- Color-based feature engineering
- Random Forest classification (scikit-learn)

</td>
<td valign="top" width="50%">

**🌐 Deployment**
- Flask (REST endpoints + server-rendered UI)
- HTML / CSS / JavaScript

**⚙️ Workflow & Tooling**
- Jupyter Notebook (experimentation)
- Roboflow (dataset export/versioning)
- Git & GitHub (version control)
- Git LFS (large model artifact tracking)
- VS Code / Conda environments

**📊 Evaluation**
- scikit-learn (metrics, confusion matrices, Random Forest)
- Matplotlib / Seaborn (visual reporting)

</td>
</tr>
</table>

---

## 📁 Repository Structure

```
NCAI-CV-Internship/
│
├── task-01-road-classification/             # CNN / ResNet50 / EfficientNetB0 classification,
│   │                                         # U-Net segmentation, YOLOv8 detection — Flask app
│   ├── datasets/
│   ├── notebooks/
│   ├── models/
│   ├── app/
│   └── README.md
│
├── task-02-file-organizer/                  # Flask utility: sample folder renaming + auto-tagging
│   ├── app.py
│   ├── templates/
│   ├── static/
│   └── task-02-README.md
│
├── task-03-bacterial-colony-segmentation/   # Deep learning: U-Net / DeepLabV3+ colony
│   │                                         # segmentation, Flask "PetriScope" UI
│   ├── data/                                # raw/ tracked, processed/ gitignored (regenerable)
│   ├── src/
│   ├── webapp/
│   ├── models/                              # gitignored — trained checkpoints
│   └── README.md
│
├── task-04-bacterial-colony-classical-algorithm/  # Classical CV counterpart to Task 03 — texture/color
│   │                                               # feature engineering + Random Forest, no deep learning
│   ├── data/
│   ├── src/
│   ├── notebooks/
│   └── README.md
│
└── README.md                                # Root documentation (this file)
```

---

## 📊 Tasks Overview

<table>
<tr>
<th>Task</th>
<th>Problem Statement</th>
<th>Approach</th>
<th>Outcome</th>
</tr>
<tr>
<td valign="top"><b>01</b><br/>🛣️ Road Condition Analysis</td>
<td valign="top">Detect and classify road surface conditions — broken road, normal road, open manhole — from image data</td>
<td valign="top">
• Custom CNN baseline<br/>
• ResNet50 & EfficientNetB0 transfer learning<br/>
• U-Net for pixel-level damage segmentation<br/>
• YOLOv8 for real-time detection
</td>
<td valign="top">Deployed as a Flask web app supporting image upload and live prediction</td>
</tr>
<tr>
<td valign="top"><b>02</b><br/>🗂️ Sample Folder Renamer &amp; Auto-Tagger</td>
<td valign="top">Experiment/sample folders need consistent renaming and time-point labeling (<code>4hr</code>/<code>8hr</code>/<code>24hr</code>/<code>48hr</code>) before they're usable in any pipeline — doing this by hand in File Explorer doesn't scale</td>
<td valign="top">
• Flask web app with folder browser<br/>
• Sequential auto-tagging with per-file manual override<br/>
• Session history log with full change tracking
</td>
<td valign="top">Deployed as a Flask app — turns a manual, error-prone chore into a few clicks</td>
</tr>
<tr>
<td valign="top"><b>03</b><br/>🦠 Bacterial Colony Segmentation<br/><i>(Deep Learning)</i></td>
<td valign="top">Given a petri-dish photo, predict a per-pixel class map identifying which of 5 bacterial species (+ background) each colony belongs to</td>
<td valign="top">
• U-Net &amp; DeepLabV3+ (<code>segmentation_models_pytorch</code>), swappable via one flag<br/>
• Class-weighted Dice + cross-entropy loss for imbalance<br/>
• Full report pipeline: curves, confusion matrix, per-class metrics
</td>
<td valign="top">Deployed as a Flask app ("PetriScope") — test-set mean IoU <b>0.2343</b>, pixel accuracy 0.6345</td>
</tr>
<tr>
<td valign="top"><b>04</b><br/>🧫 Bacterial Colony Segmentation<br/><i>(Classical CV)</i></td>
<td valign="top">Solve the identical problem as Task 03 — same dataset, same test images, same metrics — <i>without</i> deep learning, as a direct head-to-head comparison</td>
<td valign="top">
• Autocorrelation, GLCM texture, Local Binary Patterns, color features<br/>
• Per-patch feature fusion → Random Forest classifier<br/>
• Zero shared code with Task 03 — fully standalone
</td>
<td valign="top">Outperformed the Task 03 CNN on this dataset — mean IoU <b>0.3152</b> vs. 0.2343, pixel accuracy 0.8665 vs. 0.6345</td>
</tr>
</table>

---

## 🔬 Methodology

Every model-training task in this repository follows a consistent applied research workflow:

1. **Data Acquisition & Cleaning** — Organizing raw images into class-based folder structures, removing corrupted or duplicate samples.
2. **Preprocessing** — Resizing, normalization, and augmentation strategies tailored to each architecture's input requirements.
3. **Model Development** — Building a baseline model first (usually a custom CNN), then benchmarking against established transfer-learning architectures — or, for Task 04, hand-engineered features feeding a classical classifier instead.
4. **Evaluation** — Comparing models using accuracy, precision/recall, IoU/Dice, and confusion matrices — not accuracy alone.
5. **Segmentation & Detection Extensions** — Where relevant, extending beyond classification into pixel-level (U-Net, DeepLabV3+) and bounding-box (YOLOv8) understanding.
6. **Deployment** — Wrapping the best-performing model(s) in a Flask application so results are interactive, not static notebook output.

Not every task fits this exact shape: **Task 02** is a data-organization utility rather than a model-training task, and **Task 04** deliberately runs the identical evaluation from Task 03 through a non-deep-learning pipeline, so the two can be compared on equal footing rather than assumed.

---

## 🧩 Skills Demonstrated

- End-to-end ML pipeline design (data → model → deployment)
- Comparative model evaluation across CNN architectures
- Semantic segmentation with U-Net and DeepLabV3+
- Real-time object detection with YOLOv8
- Classical computer vision feature engineering (texture, color, autocorrelation) as a rigorous alternative to deep learning
- Same-dataset, same-metric benchmarking across fundamentally different approaches
- Web deployment of deep learning models using Flask
- Building internal tooling (Flask utilities) that supports a broader data pipeline, not just end-user model demos
- Clean, reproducible project structuring for collaborative review
- Version control discipline for large ML artifacts (Git LFS, `.gitignore` for regenerable data)

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/Engrziaullah/NCAI-CV-Internship.git
cd NCAI-CV-Internship

# Move into a specific task
cd task-03-bacterial-colony-segmentation

# Install dependencies
pip install -r requirements.txt

# Launch the Flask app (tasks 01–03) ...
python webapp/app.py   # path varies slightly per task — see its own README

# ...or, for Task 04, open the notebook directly instead
jupyter notebook notebooks/bacterial_colony_classical_cv.ipynb
```

Then visit `http://127.0.0.1:5000` in your browser for the Flask-based tasks.

> Each task folder is fully self-contained, with its own `README.md`, `requirements.txt`, and setup instructions — check the task's own README for exact run commands, since they differ slightly (Flask app vs. notebook).

---

## 🗺️ Roadmap

- [x] Task 01 — Road Condition Classification, Segmentation & Detection
- [x] Task 02 — Sample Folder Renaming & Auto-Tagging Tool
- [x] Task 03 — Bacterial Colony Segmentation (U-Net / DeepLabV3+)
- [x] Task 04 — Bacterial Colony Segmentation, Classical CV (benchmarked against Task 03)
- [ ] Consolidated model comparison report across all tasks
- [ ] Unified deployment dashboard for all completed tasks

---

## 👤 Author

<div align="center">

**Ziaullah**
Computer Vision Intern — NCAI, UET Peshawar
BS Software Engineering — University of Malakand
President — IEEE Student Branch

[![GitHub](https://img.shields.io/badge/GitHub-Engrziaullah-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Engrziaullah)

</div>

---

## 📄 License

This repository is shared for **educational and internship documentation purposes**.

---

<div align="center">

*Built task by task, model by model — documenting real applied Computer Vision work at NCAI.*

</div>
