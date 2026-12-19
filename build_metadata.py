#!/usr/bin/env python3
# make_metadata.py — builds train/test JSON + class_labels_indices.csv

import os, re, csv, json
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_DIR    = PROJECT_ROOT / "DatasetIndus" / "train_data"
TEST_DIR     = PROJECT_ROOT / "DatasetIndus" / "test_data"
OUT_DIR      = PROJECT_ROOT / "metadata"
AUDIO_EXTS   = {".wav", ".flac", ".ogg", ".mp3"}

# ---------- helpers ----------
def to_display_label(folder_name: str) -> str:
    # dog_bark -> DogBark, car-horn -> CarHorn, Sneeze/Cough -> SneezeCough
    parts = re.split(r"[^A-Za-z0-9]+", folder_name)
    return "".join(p.capitalize() for p in parts if p)

def list_audio(dir_: Path):
    return sorted(p.resolve() for p in dir_.rglob("*")
                  if p.is_file() and p.suffix.lower() in AUDIO_EXTS)

def build_per_class(split_root: Path) -> dict[str, list[Path]]:
    if not split_root.is_dir():
        raise SystemExit(f"Missing split folder: {split_root}")
    per = defaultdict(list)
    for cdir in sorted(p for p in split_root.iterdir() if p.is_dir()):
        files = list_audio(cdir)
        if files:
            per[cdir.name].extend(files)
    if not per:
        raise SystemExit(f"No audio found under: {split_root}")
    return dict(per)

def rows_from_per_class(per_class: dict[str, list[Path]], label_map: dict[str, str]):
    rows = []
    for cls, files in sorted(per_class.items()):
        label = label_map.get(cls, cls)
        for f in files:
            rows.append({"wav": str(f), "text": label})
    return rows

def filter_existing(rows):
    ok, bad = [], []
    for r in rows:
        p = Path(r["wav"])
        (ok if (p.exists() and os.access(p, os.R_OK)) else bad).append(r)
    return ok, bad

def write_json(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

def write_class_csv_name_style(path: Path, class_names: list[str]):
    """Writes: raw_name,DisplayName (no header), e.g., dog_bark,DogBark"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for raw in class_names:
            w.writerow([raw, to_display_label(raw)])

def write_class_csv_index_style(path: Path, class_names: list[str]):
    """Writes: index,display_name (with header)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "display_name"])
        for i, raw in enumerate(class_names):
            w.writerow([i, to_display_label(raw)])

# ---------- main ----------
if __name__ == "__main__":
    print(f"[info] root  = {PROJECT_ROOT}")
    print(f"[info] train = {TRAIN_DIR}")
    print(f"[info] test  = {TEST_DIR}")
    print(f"[info] out   = {OUT_DIR}")

    train_pc = build_per_class(TRAIN_DIR)
    test_pc  = build_per_class(TEST_DIR)
    classes  = sorted(set(train_pc.keys()) | set(test_pc.keys()))

    # folder -> Display form
    label_map = {c: to_display_label(c) for c in classes}

    # JSON rows: use Display form in "text"
    train_rows = rows_from_per_class(train_pc, label_map)
    test_rows  = rows_from_per_class(test_pc,  label_map)

    train_ok, train_bad = filter_existing(train_rows)
    test_ok,  test_bad  = filter_existing(test_rows)
    if train_bad or test_bad:
        print(f"[warn] Dropping {len(train_bad)} bad train and {len(test_bad)} bad test paths.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(OUT_DIR / "train_data.json", train_ok)
    write_json(OUT_DIR / "test_data.json",  test_ok)

    # —— choose your CSV style here ——
    # 1) Reference style (no header): raw_name,DisplayName
    write_class_csv_name_style(OUT_DIR / "class_labels_indices.csv", classes)

    # If you ever need the index format instead, comment the line above and
    # uncomment the following:
    # write_class_csv_index_style(OUT_DIR / "class_labels_indices.csv", classes)

    print(f"[done] train_data.json  -> {OUT_DIR/'train_data.json'}  ({len(train_ok)} rows)")
    print(f"[done] test_data.json   -> {OUT_DIR/'test_data.json'}   ({len(test_ok)} rows)")
    print(f"[done] class_labels_indices.csv -> {OUT_DIR/'class_labels_indices.csv'} ({len(classes)} classes)")
