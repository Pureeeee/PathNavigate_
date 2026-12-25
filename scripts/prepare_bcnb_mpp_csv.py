"""Prepare the wsi,mpp manifest used by TRIDENT for BCNB's single-level JPGs."""

import argparse
import csv
from pathlib import Path


def write_manifest(slides, output):
    jpgs = sorted(slides.glob("*.jpg"), key=lambda path: int(path.stem))
    if not jpgs:
        raise ValueError(f"No numeric BCNB .jpg files in {slides}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["wsi", "mpp"])
        # The original BCNB extraction used 0.5 microns per pixel at native 20x.
        writer.writerows((path.name, 0.5) for path in jpgs)
    print(f"Wrote {len(jpgs)} BCNB slide names to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slides", type=Path, help="Directory containing 1.jpg, 2.jpg, ...")
    parser.add_argument("output", type=Path, help="Output CSV path")
    args = parser.parse_args()
    write_manifest(args.slides, args.output)
