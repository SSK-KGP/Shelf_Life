import re
from pathlib import Path
import pandas as pd

DATA_ROOT = Path("Dataset/TR-6/Classified")
OUTPUT_CSV = Path("tr6_manifest.csv")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Matches YYYYMMDD_HHMMSS with optional _temp1_temp2 at the end
FILENAME_PATTERN = re.compile(
    r"(?P<date>\d{8})_(?P<time>\d{6})"
    r"(?:[_\-\s]+(?P<t1>-?\d+(?:\.\d+)?)\s*°?\s*[Cc]?"
    r"[_\-\s]+(?P<t2>-?\d+(?:\.\d+)?)\s*°?\s*[Cc]?)?"
)

KNOWN_FRUITS = {
    "banana", "carrot", "guava",
    "indian_gooseberry", "mango", "tomato"
}

def infer_fruit(rel_parts):
    for part in rel_parts:
        if part.lower() in KNOWN_FRUITS:
            return part
    return rel_parts[0] if rel_parts else "Unknown"

def infer_status(parts_lower):
    if "not_spoiled" in parts_lower or "not spoiled" in parts_lower:
        return "Not_spoiled"
    if "spoiled" in parts_lower:
        return "Spoiled"
    return "Unknown"

def infer_type(parts_lower):
    joined = "/".join(parts_lower)
    if "ir_fusion" in joined or "thermal" in joined or "/ir/" in f"/{joined}/":
        return "IR"
    if "srgb" in joined or "rgb" in joined:
        return "RGB"
    return "Unknown"

rows = []

for img_path in sorted(DATA_ROOT.rglob("*")):
    if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
        continue

    rel_parts = img_path.relative_to(DATA_ROOT).parts
    parts_lower = [p.lower() for p in rel_parts]

    fruit = infer_fruit(rel_parts)
    status = infer_status(parts_lower)
    img_type = infer_type(parts_lower)

    match = FILENAME_PATTERN.search(img_path.stem)
    date_str = None
    time_str = None
    min_temp = None
    max_temp = None
    temp = None

    if match:
        d = match.group("date")
        t = match.group("time")
        date_str = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        time_str = f"{t[:2]}:{t[2:4]}:{t[4:6]}"

        t1, t2 = match.group("t1"), match.group("t2")
        if t1 is not None and t2 is not None:
            v1, v2 = float(t1), float(t2)
            min_temp = min(v1, v2)
            max_temp = max(v1, v2)
            temp = round((min_temp + max_temp) / 2, 2)

    rows.append({
        "Fruit": fruit,
        "Status": status,
        "Date": date_str,
        "Time Stamp": time_str,
        "Mean Temperature": temp,
        "Type (RGB or IR)": img_type,
        "Minimum Surface Temperature": min_temp,
        "Maximum Surface Temperature": max_temp,
        "Image path": str(img_path),
    })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)

print(f"Saved {len(df):,} rows to {OUTPUT_CSV}\n")
print("=== Counts by Fruit & Type ===")
print(pd.crosstab(df["Fruit"], df["Type (RGB or IR)"], margins=True))

print("\n=== Counts by Status ===")
print(df["Status"].value_counts(dropna=False))

print("\n=== Timestamp / Temp Coverage by Type ===")
df["_has_ts"] = df["Time Stamp"].notna()
df["_has_temp"] = df["Minimum Surface Temperature"].notna()
print(df.groupby(["Type (RGB or IR)", "_has_ts", "_has_temp"]).size())