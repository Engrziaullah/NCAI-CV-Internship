# **Task 02 Folder renaming and organizing: Folder & File Rename + Auto-Tagging Tool**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-WebApp-black?style=for-the-badge&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/Jinja2-Templates-B41717?style=for-the-badge&logo=jinja&logoColor=white" />
  <img src="https://img.shields.io/badge/UI-Custom%20CSS-ff69b4?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge" />
</p>

<p align="center">
  A <b>Flask web app</b> for organizing experiment/sample folders — browse any folder, rename files or subfolders, and label files with a time-point tag (<code>4hr</code>, <code>8hr</code>, <code>24hr</code>, <code>48hr</code>) applied automatically in sequence, with a history sidebar to revisit past sessions.
</p>

---

## 📌 Overview

This task was completed as part of my Computer Vision internship at the **National Center of Artificial Intelligence (NCAI), UET Peshawar**. While Task 01 focused on model training and deployment, this task focuses on a practical **data-organization utility** — the kind of tool needed to keep experiment/sample folders consistently named and labeled before they ever reach a training pipeline.

The tool solves a recurring problem: given a folder of samples — either a set of subfolders, or a flat folder of files — every item needs to be renamed to something meaningful **and** labeled with a time-point tag, without doing it by hand, file by file, in File Explorer.

---

## ✨ Key Features

| 🔍 Feature | 📝 Description |
|---|---|
| 📂 **Folder Browser** | Paste any folder path and see every item inside it, with an editable name field per item |
| 🏷️ **Auto-Tag with Manual Override** | Each file gets a colored tag dropdown, pre-selected to the next tag in sequence (`4hr → 8hr → 24hr → 48hr`) — leave it as-is or override it per file |
| ✏️ **Folder Renaming** | A dedicated control renames the currently browsed folder itself, separate from renaming its contents |
| 🧭 **Click-Through Navigation** | Click "Open →" on any folder to browse inside it; breadcrumbs and a "Back up a level" link to navigate out |
| 🕘 **History Sidebar** | Every applied session is logged with timestamp, item count, and colored dots showing which tags were used — click any entry to jump straight back into that folder |
| 📜 **Session Detail Log** | A dedicated page shows the full old-name → new-name change log for any past session |
| 🎨 **"Lab Notebook" Visual Design** | Dark teal sidebar with a stitched notebook-spine accent, warm paper-toned content area, and four distinct tag colors used as rotated "specimen label" chips throughout |

---

## 🖼️ Screenshot

<p align="center">
  <img src="browse-folder.png" alt="Folder browser with rename fields, tag dropdowns, and history sidebar" width="800">
</p>

*Folder browser — rename fields, per-file tag dropdowns, folder rename control, and history sidebar, all in one view.*

---

## 🗂️ Project Structure

```
task-02-file-organizer/
│
├── 🐍 app.py                       # Flask routes + rename/tag logic
├── 📄 requirements.txt
├── 🖼️ browse-folder.png            # Screenshot used in this README
├── 📘 task-02-README.md
│
├── 🌐 templates/
│   ├── base.html                  # Sidebar + page layout
│   ├── index.html                 # Start page (enter folder path)
│   ├── browse.html                # Folder listing, rename fields, tag dropdowns
│   └── history_detail.html        # Full change log for one past session
│
├── 🎨 static/
│   └── style.css                  # Design tokens, layout, tag-chip styling
│
└── 💾 data/
    └── history.json               # Auto-created on first run — stores session history
```

---

## 🧬 How Tagging Works

| Concept | Behavior |
|---|---|
| **Tag sequence** | `4hr → 8hr → 24hr → 48hr`, wrapping back to `4hr` after the 4th file |
| **Cycle reset** | The sequence restarts fresh every time you browse into a new folder |
| **Folders vs. files** | Folders are renamed only (no tag); only files get tagged |
| **Manual override** | Each file's tag is a dropdown — pick a different one before applying to override the auto-cycled default |
| **Color mapping** | Colors are derived from the *digits* in the tag text (`4hr`, `hr4`, `T4hr` all resolve to the same color), so changing the tag format in `app.py` doesn't break the color-coding |

```python
TAGS = ["4hr", "8hr", "24hr", "48hr"]  # in app.py
```

---

## 🚀 Getting Started

### 1️⃣ Clone the repository
```bash
git clone https://github.com/Engrziaullah/NCAI-CV-Internship.git
cd NCAI-CV-Internship/task-02-file-organizer
```

### 2️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Launch the web app
```bash
python app.py
```
Then open `http://127.0.0.1:5000` in your browser 🎉

### 4️⃣ Use it
1. Paste a folder path on the start page and click **Scan folder**.
2. Edit any name, adjust a tag dropdown if needed, then **Apply renames & tags**.
3. Click **Open →** on any subfolder to go deeper.
4. Check the **History** sidebar any time to revisit a past session.

---

## 🛠️ Tech Stack

`Python` · `Flask` · `Jinja2` · `HTML/CSS` · `JavaScript` · `JSON (local history store)`

---

## 📝 Notes

- Operates directly on the local filesystem — there's no undo beyond manually renaming things back.
- Uses Flask's built-in dev server, intended for local, single-user use on your own machine (not for deployment as-is).
- History is stored in `data/history.json`; delete it any time to clear the sidebar.
- `data/history.json` and `__pycache__/` are excluded from version control via the repo's `.gitignore`.

---

## 👤 Author

**Ziaullah**
Computer Vision Intern — NCAI, UET Peshawar
BS Software Engineering, University of Malakand

🔗 [GitHub](https://github.com/Engrziaullah)

---

<p align="center">Made with focus, curiosity, and a lot of debugging 🔧</p>
