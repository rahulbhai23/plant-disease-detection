"""Step 1: audit both datasets, clean them and create train/val/test splits."""
import hashlib
import json

import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

import config as c

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def clean_folder(folder, label, source, seen, issues):
    """Save readable, non-duplicate images of one class as RGB JPEG."""
    rows = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        try:
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception:
            issues.append({"file": str(path), "problem": "unreadable"})
            continue
        key = hashlib.md5(image.tobytes()).hexdigest()
        if key in seen:
            problem = "duplicate" if seen[key] == label else "duplicate with different label"
            issues.append({"file": str(path), "problem": problem})
            continue
        seen[key] = label
        out = c.PROCESSED / source / label / f"{key}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        image.resize((256, 256)).save(out, quality=95)
        rows.append({"path": out.relative_to(c.ROOT).as_posix(), "label": label})
    return rows


def split(frame, test_size):
    return train_test_split(frame, test_size=test_size, stratify=frame.label, random_state=c.SEED)


def main():
    for folder in (c.VILLAGE_DIR, c.DOC_DIR / "train", c.DOC_DIR / "test"):
        if not folder.is_dir():
            raise SystemExit(f"Dataset folder not found: {folder}\nSee the README, step 2.")

    c.PROCESSED.mkdir(parents=True, exist_ok=True)
    c.MODELS.mkdir(exist_ok=True)
    c.REPORTS.mkdir(exist_ok=True)
    issues, seen = [], {}

    village = []
    for folder in sorted(p for p in c.VILLAGE_DIR.iterdir() if p.is_dir()):
        village += clean_folder(folder, folder.name, "village", seen, issues)
    village = pd.DataFrame(village)
    classes = sorted(village.label.unique())

    # Test is read first, so a photo present in both splits stays only in test.
    doc = {}
    for part in ("test", "train"):
        rows = []
        for name, label in c.DOC_TO_VILLAGE.items():
            folder = c.DOC_DIR / part / name
            if folder.is_dir():
                rows += clean_folder(folder, label, "doc", seen, issues)
        doc[part] = pd.DataFrame(rows)

    train, rest = split(village, 0.30)
    val, test = split(rest, 0.50)
    # A class needs at least 2 images to be split; tiny classes stay in training.
    counts = doc["train"].label.value_counts()
    tiny = doc["train"].label.map(counts) < 5
    field_train, field_val = split(doc["train"][~tiny], 0.20)
    field_train = pd.concat([field_train, doc["train"][tiny]])

    splits = {"train": train, "val": val, "test": test, "field_train": field_train,
              "field_val": field_val, "field_test": doc["test"]}
    for name, frame in splits.items():
        frame.to_csv(c.PROCESSED / f"{name}.csv", index=False)
        print(f"{name:12s} {len(frame):6d} images")

    (c.MODELS / "classes.json").write_text(json.dumps(classes, indent=2))
    table = pd.DataFrame({n: f.label.value_counts() for n, f in splits.items()}).fillna(0).astype(int)
    table.to_csv(c.REPORTS / "class_distribution.csv")
    pd.DataFrame(issues, columns=["file", "problem"]).to_csv(c.REPORTS / "data_issues.csv", index=False)
    print(f"{len(classes)} classes, {len(issues)} problem files (see reports/data_issues.csv)")


if __name__ == "__main__":
    main()
