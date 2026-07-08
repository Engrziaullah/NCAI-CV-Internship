# Task 02 — file-organizer (Folder & File Rename + Auto-Tagging Tool)

Part of the **NCAI Computer Vision Internship** task series.
Repo: [NCAI-CV-Internship](https://github.com/Engrziaullah/NCAI-CV-Internship) — `Task-02`

A tool for organizing experiment/sample folders where files or subfolders
need to be renamed and labeled by time point (`4hr`, `8hr`, `24hr`, `48hr`).
Built two ways:

1. A **command-line Python script** that walks a folder interactively.
2. A **Flask web app** with a colorful "lab notebook" UI, a sidebar that
   remembers past renaming sessions, and per-file tag dropdowns.

---

## Screenshots

> Replace these with real screenshots — save them under an `assets/` or
> `screenshots/` folder in this task's directory and update the paths below.

| Start page | Folder browser + tag dropdowns |
|---|---|
| ![Start page](screenshots/start-page.png) | ![Browse folder](screenshots/browse-folder.png) |

| History sidebar | Session detail log |
|---|---|
| ![History sidebar](screenshots/history-sidebar.png) | ![History detail](screenshots/history-detail.png) |

---

## Problem

Given a folder of samples — either a set of subfolders, or a flat folder
of files — every item needs to be:

- Renamed to something meaningful, and
- Labeled with a time-point tag (`4hr`, `8hr`, `24hr`, `48hr`), applied
  automatically in sequence but overridable per item.

This needed to work for two shapes of input:

- **Nested**: `Data Folder/ → data1/ → files...` (rename the folder, then
  the files inside it, recursively)
- **Flat**: `Ai-Class/ → files only` (rename and tag the files directly,
  no subfolders involved)

---

## Part 1 — CLI Script (`rename_and_tag.py`)

A single-file, dependency-free Python script.

### Usage

```bash
python rename_and_tag.py
```

It asks for a folder path, then walks it depth-first:

- **Folder found** → asks for a new name (old name shown), renames it,
  then goes inside and repeats.
- **File found** → asks for a new name (old name shown), renames it
  (extension is preserved even if you don't type one), then
  **automatically** appends the next tag in sequence: `4hr → 8hr → 24hr
  → 48hr`, wrapping back to `4hr` after the 4th file. The cycle restarts
  fresh every time the script enters a new folder.

### Example

```
--- Inside 'Ai-class' (3 item(s)) ---
  [file] AI_ML_Masterclass.pptx
  [file] Student_performance_data_.csv
  [file] Train_Model.ipynb
  Write the new name for this file (old name: 'AI_ML_Masterclass.pptx'), Enter = keep it:
  File: 'AI_ML_Masterclass.pptx' -> 'AI_ML_Masterclass_4hr.pptx'  (tag: 4hr)
  ...
```

Safe to re-run: it never overwrites an existing file/folder (adds `_2`,
`_3`, etc. on a genuine name collision) and skips items that are already
tagged.

---

## Part 2 — Web App (`rename_tag_webapp/`)

A Flask app that turns the same workflow into a browsable UI.

### Setup

```bash
cd rename_tag_webapp
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000**.

### Features

- **Folder browser** — paste any folder path, see every item inside it
  with an editable name field.
- **Auto-tag with manual override** — each file shows a colored tag
  dropdown, pre-selected to the next tag in sequence. Leave it as-is and
  it applies automatically; change it to pick a different tag for that
  file only.
- **Rename the current folder** — a dedicated control at the top of
  each folder view, separate from renaming its contents.
- **Click-through navigation** — click "Open →" on any folder to browse
  inside it; breadcrumbs and a "Back up a level" link to go back out.
- **History sidebar** — every applied session is logged (folder name,
  timestamp, item count, and small colored dots showing which tags were
  used). Click any history card to jump straight back into that folder.
  A detail page shows the full old-name → new-name log for that session.
- **"Lab notebook" visual design** — dark teal sidebar with a stitched
  notebook-spine accent, warm paper-toned content area, and four
  distinct tag colors used consistently as small rotated "specimen
  label" chips throughout the UI.

### Project Structure

```
rename_tag_webapp/
  app.py                  Flask routes + rename/tag logic
  requirements.txt
  templates/
    base.html             Sidebar + page layout
    index.html            Start page (enter folder path)
    browse.html           Folder listing, rename fields, tag dropdowns
    history_detail.html   Full change log for one past session
  static/
    style.css             Design tokens, layout, tag-chip styling
  data/
    history.json           Auto-created — stores session history
```

### How tag colors work

Tag color is derived from the **digits** in the tag text (e.g. `4hr`,
`hr4`, and `T4hr` all map to the same "hr4" color), so changing the
`TAGS` list's format in `app.py` doesn't break the color-coding.

```python
TAGS = ["4hr", "8hr", "24hr", "48hr"]  # in app.py
```

---

## Notes / Limitations

- Both tools operate directly on the local filesystem — there's no
  undo beyond manually renaming things back.
- The web app uses Flask's built-in dev server, intended for local,
  single-user use on your own machine (not for deployment as-is).
- History is stored in a local `history.json` file next to the app;
  delete it any time to clear the sidebar.

---

## Author

**Zia Ullah** — NCAI Computer Vision Internship, Task 02
