"""Convert Kaggle's Mobile Price Classification train.csv into the format common.py reads.

Run: python mobile_price/prepare_data.py [path/to/train.csv]
(default input: mobile_price/data/raw/train.csv; output: mobile_price/data/mobile_price.csv)

- The six yes/no attributes get a `_cat` suffix so common.py one-hot encodes them;
  the other 14 attributes stay numeric (standardized by common.py).
- `price_range` (0-3) becomes the `label` column.
Kaggle's test.csv has no labels, so only train.csv (2000 phones) is used.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CATEGORICAL = {"blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"}
LABEL = "price_range"


def main(src):
    with open(src, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if r]

    out_header = ["label" if h == LABEL else h + "_cat" if h in CATEGORICAL else h for h in header]
    missing = (CATEGORICAL | {LABEL}) - set(header)
    if missing:
        sys.exit(f"{src} is missing columns: {sorted(missing)}")

    dst = os.path.join(HERE, "data", "mobile_price.csv")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(out_header)
        writer.writerows(rows)
    print(f"wrote {dst}: {len(rows)} rows, {len(header) - 1} attributes "
          f"({len(CATEGORICAL)} categorical, {len(header) - 1 - len(CATEGORICAL)} numeric)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "raw", "train.csv"))
