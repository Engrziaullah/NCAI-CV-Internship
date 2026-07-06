<div align="center">

# **🧠 NCAI Computer Vision Internship**

**Applied Computer Vision Research & Deployment**
*National Center of Artificial Intelligence (NCAI) — UET Peshawar*

<p>
<img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" />
<img src="https://img.shields.io/badge/YOLOv8-Ultralytics-8A2BE2?style=flat-square&logo=yolo&logoColor=white" />
<img src="https://img.shields.io/badge/OpenCV-Vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white" />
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
| **Focus Areas** | Image Classification, Semantic Segmentation, Object Detection |
| **Intern Background** | BS Software Engineering, University of Malakand |
| **Working Style** | Independent task ownership — from data collection to deployment |

---

## 🧭 Repository Philosophy

Three principles guide how every task in this repository is built:

**1. Structure over shortcuts**
Every task follows an identical folder discipline: `datasets/`, `notebooks/`, `models/`, `app/`. No mixing of training code, data, and deployment logic — each has its own space, so anyone opening the repo instantly knows where to look.

**2. Comparison over assumption**
No task settles for a single model. Each classification task, for instance, is benchmarked across a **custom-built CNN** and **two transfer-learning architectures** (ResNet50, EfficientNetB0), so the final model choice is backed by evidence, not habit.

**3. Deployment over demonstration**
A model is not considered "done" when it hits a good accuracy score in a notebook. Every task is paired with a **working Flask application**, because a model only proves itself once a real user can interact with it.

---

## 🛠️ Tech Stack

<table>
<tr>
<td valign="top" width="50%">

**🐍 Core Language**
- Python 3.9+

**🧠 Deep Learning**
- TensorFlow / Keras
- Custom Convolutional Neural Networks
- Transfer Learning — ResNet50, EfficientNetB0

**🎯 Specialized Vision Tasks**
- Semantic Segmentation — U-Net
- Object Detection — YOLOv8 (Ultralytics)
- Image Processing — OpenCV

</td>
<td valign="top" width="50%">

**🌐 Deployment**
- Flask (REST endpoints + server-rendered UI)
- HTML / CSS / JavaScript

**⚙️ Workflow & Tooling**
- Jupyter Notebook (experimentation)
- Git & GitHub (version control)
- Git LFS (large model artifact tracking)
- VS Code / Conda environments

**📊 Evaluation**
- scikit-learn (metrics, confusion matrices)
- Matplotlib / Seaborn (visual reporting)

</td>
</tr>
</table>

---

## 📁 Repository Structure

```
NCAI-CV-Internship/
│
├── task-01-road-classification/
│   │
│   ├── datasets/
│   │   ├── dataset/                 # Classification: broken_road, normal_road, open_manhole
│   │   ├── unet_dataset/            # Segmentation: images/ + labels/
│   │   └── Yolodataset/             # Detection: train/ + val/
│   │
│   ├── notebooks/
│   │   ├── road_condition_classifier.ipynb     # CNN / ResNet50 / EfficientNetB0
│   │   ├── unet_road_segmentation.ipynb        # U-Net training
│   │   └── YOLOv8_Road_Classification.ipynb    # YOLOv8 training
│   │
│   ├── models/                      # Trained weights (.keras, .pt)
│   ├── app/                         # Flask web application
│   ├── data_detect.yaml             # YOLO dataset configuration
│   ├── requirements.txt
│   └── README.md
│
├── task-02-.../                     # Next task in progress
└── README.md                        # Root documentation (this file)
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
<td valign="top"><b>02</b></td>
<td valign="top"><i>To be added</i></td>
<td valign="top">—</td>
<td valign="top">🔜 Upcoming</td>
</tr>
</table>

---

## 🔬 Methodology

Every task in this repository follows a consistent applied research workflow:

1. **Data Acquisition & Cleaning** — Organizing raw images into class-based folder structures, removing corrupted or duplicate samples.
2. **Preprocessing** — Resizing, normalization, and augmentation strategies tailored to each architecture's input requirements.
3. **Model Development** — Building a baseline model first (usually a custom CNN), then benchmarking against established transfer-learning architectures.
4. **Evaluation** — Comparing models using accuracy, precision/recall, and confusion matrices — not accuracy alone.
5. **Segmentation & Detection Extensions** — Where relevant, extending beyond classification into pixel-level (U-Net) and bounding-box (YOLOv8) understanding.
6. **Deployment** — Wrapping the best-performing model(s) in a Flask application so results are interactive, not static notebook output.

---

## 🧩 Skills Demonstrated

- End-to-end ML pipeline design (data → model → deployment)
- Comparative model evaluation across CNN architectures
- Semantic segmentation with U-Net
- Real-time object detection with YOLOv8
- Web deployment of deep learning models using Flask
- Clean, reproducible project structuring for collaborative review
- Version control discipline for large ML artifacts (Git LFS)

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/Engrziaullah/NCAI-CV-Internship.git
cd NCAI-CV-Internship

# Move into a specific task
cd task-01-road-classification

# Install dependencies
pip install -r requirements.txt

# Launch the Flask app
cd app
python app.py
```

Then visit `http://127.0.0.1:5000` in your browser.

> Each task folder is fully self-contained, with its own `README.md`, `requirements.txt`, and setup instructions.

---

## 🗺️ Roadmap

- [x] Task 01 — Road Condition Classification, Segmentation & Detection
- [ ] Task 02 — *In planning*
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
