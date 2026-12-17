"""Read-only check of the House Price project.

Run from the project root (the folder containing api.py):
    python inspect_project.py
Writes two new files: inspection_report.txt and location_candidates.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(".")
MODEL = ROOT / "models" / "final_extra_trees_model.joblib"
SKIP = {".venv", "venv", "env", ".git", "node_modules", "__pycache__", "site-packages"}
NEEDED = ["city", "location_grouped", "latitude", "longitude"]
lines = []


def log(text=""):
    print(text)
    lines.append(str(text))


def project_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not SKIP.intersection(p.parts):
            yield p


def walk(est, cols=None):
    """Find fitted encoders inside the pipeline and print their categories."""
    if hasattr(est, "transformers_"):  # ColumnTransformer
        names = list(getattr(est, "feature_names_in_", []))
        for _, sub, sel in est.transformers_:
            if isinstance(sub, str):  # "drop" or "passthrough"
                continue
            sel = [sel] if isinstance(sel, (str, int)) else list(sel)
            walk(sub, [names[c] if isinstance(c, int) and names else c for c in sel])
    elif hasattr(est, "steps"):  # Pipeline
        for _, sub in est.steps:
            walk(sub, cols)
    elif hasattr(est, "categories_"):
        labels = cols or list(getattr(est, "feature_names_in_", []))
        for i, cats in enumerate(est.categories_):
            name = labels[i] if i < len(labels) else f"column {i}"
            log(f"\n[{type(est).__name__}] {name}: {len(cats)} categories")
            log(", ".join(map(str, cats)))


log("=== PROJECT FILES ===")
files = sorted(project_files())
for f in files:
    log(f"{f.as_posix()}  ({f.stat().st_size:,} bytes)")

log("\n=== MODEL ===")
try:
    import joblib
    import sklearn

    log(f"scikit-learn {sklearn.__version__}")
    model = joblib.load(MODEL)
    log(f"Type: {type(model).__name__}")
    log(f"Input columns: {list(getattr(model, 'feature_names_in_', []))}")
    walk(model)
except Exception as e:
    log(f"Could not inspect model: {type(e).__name__}: {e}")

log("\n=== DATASETS WITH LOCATION COLUMNS ===")
found = []
for f in files:
    if f.suffix.lower() != ".csv" or f.name == "location_candidates.csv":
        continue
    try:
        header = pd.read_csv(f, nrows=0).columns
        if set(NEEDED) <= set(header):
            df = pd.read_csv(f, usecols=NEEDED)
            found.append((f, df))
            log(f"{f.as_posix()}: {len(df):,} rows")
        else:
            log(f"{f.as_posix()}: columns = {list(header)}")
    except Exception as e:
        log(f"{f.as_posix()}: unreadable ({e})")

if found:
    # Use the smallest matching file: usually the cleaned training data.
    source, df = min(found, key=lambda item: len(item[1]))
    table = (
        df.dropna()
        .groupby(["city", "location_grouped"])
        .agg(
            rows=("latitude", "size"),
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            lat_min=("latitude", "min"),
            lat_max=("latitude", "max"),
            lon_min=("longitude", "min"),
            lon_max=("longitude", "max"),
        )
        .reset_index()
    )
    table.to_csv("location_candidates.csv", index=False)
    log(f"\nSaved {len(table)} city/location pairs from {source.as_posix()}")
else:
    log("No CSV has all of: " + ", ".join(NEEDED))

Path("inspection_report.txt").write_text("\n".join(lines), encoding="utf-8")