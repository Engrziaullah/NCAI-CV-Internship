#!/usr/bin/env python3
"""
Flask web UI for the folder/file rename + auto-tag tool.

Run with:
    pip install flask
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import json
import re
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, session, flash

app = Flask(__name__)
app.secret_key = "dev-secret-key-change-me"  # fine for local single-user use

TAGS = ["4hr", "8hr", "24hr", "48hr"]

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
HISTORY_FILE = DATA_DIR / "history.json"


# --------------------------------------------------------------------------
# History storage (simple JSON file, newest first)
# --------------------------------------------------------------------------

def load_history():
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_history(entries):
    HISTORY_FILE.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def add_history_entry(folder_path: str, changes: list):
    entries = load_history()
    entry = {
        "id": uuid.uuid4().hex[:10],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "folder_path": folder_path,
        "folder_name": Path(folder_path).name or folder_path,
        "changes": changes,
        "count": len(changes),
    }
    entries.insert(0, entry)
    entries = entries[:100]  # keep it bounded
    save_history(entries)
    return entry


# --------------------------------------------------------------------------
# Core rename / tag helpers (same rules as the CLI tool)
# --------------------------------------------------------------------------

def tag_css_class(tag: str) -> str:
    """Map a tag like '4hr', 'hr4', or '24hr' to a stable CSS class ('hr4', 'hr24', ...)
    based on its digits, so the color stays consistent regardless of how TAGS is written."""
    digits = re.sub(r"\D", "", tag)
    return f"hr{digits}" if digits else "hr-custom"


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem, ext = path.stem, path.suffix
    n = 2
    while True:
        candidate = path.with_name(f"{stem}_{n}{ext}")
        if not candidate.exists():
            return candidate
        n += 1


def add_tag_to_filename(name: str, tag: str) -> str:
    suffix = f"_{tag}"
    stem, dot, ext = name.rpartition(".")
    if dot:
        if stem.endswith(suffix):
            return name
        return f"{stem}{suffix}.{ext}"
    else:
        if name.endswith(suffix):
            return name
        return f"{name}{suffix}"


def list_entries(folder: Path):
    """Return sorted entries with a previewed tag for files (cycling hr4/8/24/48)."""
    entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
    result = []
    tag_index = 0
    for entry in entries:
        is_dir = entry.is_dir()
        preview_tag = None
        if not is_dir:
            preview_tag = TAGS[tag_index % len(TAGS)]
            tag_index += 1
        result.append({
            "name": entry.name,
            "is_dir": is_dir,
            "preview_tag": preview_tag,
            "preview_tag_class": tag_css_class(preview_tag) if preview_tag else None,
            "path": str(entry),
        })
    return result


def breadcrumb_for(root: Path, current: Path):
    """Build clickable breadcrumb parts from root down to current."""
    crumbs = [{"name": root.name or str(root), "path": str(root)}]
    if current == root:
        return crumbs
    rel = current.relative_to(root)
    acc = root
    for part in rel.parts:
        acc = acc / part
        crumbs.append({"name": part, "path": str(acc)})
    return crumbs


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    history = load_history()
    return render_template("index.html", history=history)


@app.route("/scan", methods=["POST"])
def scan():
    raw_path = request.form.get("folder_path", "").strip().strip('"').strip("'")
    if not raw_path:
        flash("Please enter a folder path.", "error")
        return redirect(url_for("index"))

    path = Path(raw_path).expanduser().resolve()
    if not path.is_dir():
        flash(f"'{path}' is not a valid folder on this computer.", "error")
        return redirect(url_for("index"))

    session["root"] = str(path)
    return redirect(url_for("browse", path=str(path)))


@app.route("/browse", methods=["GET"])
def browse():
    root = session.get("root")
    path_str = request.args.get("path")
    if not path_str:
        return redirect(url_for("index"))

    current = Path(path_str)
    if not current.is_dir():
        flash(f"'{current}' no longer exists.", "error")
        return redirect(url_for("index"))

    root_path = Path(root) if root else current
    try:
        current.relative_to(root_path)
    except ValueError:
        # The requested path (e.g. from an older history entry) isn't under
        # the currently active root - treat it as a fresh root instead of
        # crashing, so history links always work even across sessions.
        root_path = current

    session["root"] = str(root_path)

    entries = list_entries(current)
    crumbs = breadcrumb_for(root_path, current)
    parent = str(current.parent) if current != root_path else None

    history = load_history()
    return render_template(
        "browse.html",
        entries=entries,
        crumbs=crumbs,
        current_path=str(current),
        parent_path=parent,
        history=history,
        tags=TAGS,
    )


@app.route("/apply", methods=["POST"])
def apply():
    current_path = request.form.get("current_path")
    if not current_path:
        return redirect(url_for("index"))

    current = Path(current_path)
    if not current.is_dir():
        flash(f"'{current}' no longer exists.", "error")
        return redirect(url_for("index"))

    original_names = request.form.getlist("original_name")
    new_names = request.form.getlist("new_name")
    is_dir_flags = request.form.getlist("is_dir")
    tag_choices = request.form.getlist("tag_choice")

    changes = []

    for original_name, new_name, is_dir_flag, tag_choice in zip(
        original_names, new_names, is_dir_flags, tag_choices
    ):
        source = current / original_name
        if not source.exists():
            continue  # may have been renamed already as a side effect

        is_dir = is_dir_flag == "1"
        new_name = new_name.strip()

        if is_dir:
            if new_name:
                target_path = source.with_name(new_name)
                if target_path != source:
                    target = unique_path(target_path)
                    source.rename(target)
                    changes.append({"old": original_name, "new": target.name, "type": "folder", "tag": None})
            continue

        # file: rename first (preserving extension if user dropped it), then tag
        original_ext = source.suffix
        base = source
        if new_name and new_name != source.name:
            candidate_name = new_name
            if original_ext and "." not in candidate_name:
                candidate_name = f"{candidate_name}{original_ext}"
            target = source.with_name(candidate_name)
            if target != source:
                target = unique_path(target)
                source.rename(target)
                base = target

        # Use whatever tag the person left selected (auto-cycled default,
        # or their manual override) - fall back to the first tag if the
        # submitted value is somehow invalid.
        tag = tag_choice if tag_choice in TAGS else TAGS[0]
        tagged_name = add_tag_to_filename(base.name, tag)
        if tagged_name != base.name:
            final = unique_path(base.with_name(tagged_name))
            base.rename(final)
        else:
            final = base

        if final.name != original_name:
            changes.append({"old": original_name, "new": final.name, "type": "file", "tag": tag, "tag_class": tag_css_class(tag)})

    if changes:
        add_history_entry(str(current), changes)
        flash(f"Renamed {len(changes)} item(s) inside '{current.name}'.", "success")
    else:
        flash("No changes were made.", "info")

    return redirect(url_for("browse", path=str(current)))


@app.route("/rename_folder", methods=["POST"])
def rename_folder_route():
    current_path = request.form.get("current_path")
    new_name = request.form.get("current_folder_new_name", "").strip()

    if not current_path:
        return redirect(url_for("index"))

    current = Path(current_path)
    if not current.is_dir():
        flash(f"'{current}' no longer exists.", "error")
        return redirect(url_for("index"))

    if not new_name:
        flash("No change made to the folder name.", "info")
        return redirect(url_for("browse", path=str(current)))

    target_path = current.with_name(new_name)
    if target_path == current:
        flash("No change made to the folder name.", "info")
        return redirect(url_for("browse", path=str(current)))

    target = unique_path(target_path)
    current.rename(target)

    # If we just renamed the root folder (the one originally scanned),
    # keep the session's root pointer in sync so breadcrumbs still work.
    root = session.get("root")
    if root and Path(root) == current:
        session["root"] = str(target)

    flash(f"Renamed folder '{current.name}' → '{target.name}'.", "success")
    return redirect(url_for("browse", path=str(target)))


@app.route("/history/<entry_id>")
def history_detail(entry_id):
    entries = load_history()
    entry = next((e for e in entries if e["id"] == entry_id), None)
    if not entry:
        flash("That history entry no longer exists.", "error")
        return redirect(url_for("index"))
    return render_template("history_detail.html", entry=entry)


if __name__ == "__main__":
    app.run(debug=True)
