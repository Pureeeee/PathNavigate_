"""Run TRIDENT segmentation, patching and CONCH v1.5 extraction at 5x and 20x."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import h5py

from prepare_bcnb_mpp_csv import write_manifest


def check_features(slides, directory):
    problems = []
    for slide in slides:
        path = directory / (slide.stem + ".h5")
        try:
            with h5py.File(path, "r") as handle:
                features = handle["features"]
                coords = handle["coords"]
                if (features.ndim != 2 or features.shape[1] != 768 or
                        features.shape[0] == 0 or coords.shape != (features.shape[0], 2)):
                    problems.append(f"{path}: features={features.shape}, coords={coords.shape}")
        except (OSError, KeyError) as exc:
            problems.append(f"{path}: {exc}")
    print(f"{directory}: {len(slides) - len(problems)}/{len(slides)} slides passed")
    for message in problems:
        print(message, file=sys.stderr)
    return len(problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("wsivqa", "bcnb"))
    parser.add_argument("--slides", required=True, type=Path, help="Flat .svs or numeric .jpg directory")
    parser.add_argument("--out", required=True, type=Path, help="Job root for this dataset")
    parser.add_argument("--trident", type=Path, default=os.environ.get("TRIDENT_DIR"),
                        help="TRIDENT checkout containing run_batch_of_slides.py")
    parser.add_argument("--checkpoint", type=Path, help="Optional local CONCH v1.5 vision checkpoint")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, help="Override the feature extraction batch size")
    parser.add_argument("--mag", type=int, nargs="+", choices=(5, 20), default=[5, 20])
    parser.add_argument("--check-only", action="store_true", help="Inspect existing H5 files without running TRIDENT")
    args = parser.parse_args()

    bcnb = args.dataset == "bcnb"
    ext = ".jpg" if bcnb else ".svs"
    slides = sorted(p for p in args.slides.glob("*" + ext) if p.is_file())
    if not slides:
        parser.error(f"No {ext} slides in {args.slides}")
    if bcnb and any(not p.stem.isdecimal() for p in slides):
        parser.error("BCNB expects numeric slide names such as 1.jpg")
    if not args.check_only:
        if not args.trident or not (args.trident / "run_batch_of_slides.py").is_file():
            parser.error("Set TRIDENT_DIR or pass --trident pointing to the TRIDENT checkout")
        if args.checkpoint and not args.checkpoint.is_file():
            parser.error(f"Missing CONCH checkpoint: {args.checkpoint}")
        if bcnb:
            manifest = args.out / "bcnb_wsi_list.csv"
            write_manifest(args.slides, manifest)

    failed = 0
    for mag in args.mag:
        job = args.out / f"{mag}x"
        directory = job / f"{mag}.0x_512px_0px_overlap" / "features_conch_v15"
        if not args.check_only:
            command = [
                sys.executable, str(args.trident / "run_batch_of_slides.py"),
                "--task", "all", "--wsi_dir", str(args.slides), "--wsi_ext", ext,
                "--job_dir", str(job), "--patch_encoder", "conch_v15",
                "--mag", str(mag), "--patch_size", "512", "--overlap", "0",
                "--gpu", str(args.gpu), "--max_workers", str(args.workers),
                "--seg_batch_size", "128" if bcnb else "64",
                "--feat_batch_size", str(args.batch_size or (128 if bcnb else 256)),
                "--skip_errors",
            ]
            if bcnb:
                command.extend(["--custom_list_of_wsis", str(manifest)])
            if args.checkpoint:
                command.extend(["--patch_encoder_ckpt_path", str(args.checkpoint)])
            subprocess.run(command, check=True)
        failed += check_features(slides, directory)
        print(f"FEATURE_DIR_{mag}X={directory.resolve()}")
    if failed:
        raise SystemExit(f"Missing or invalid slide/magnification pairs: {failed}. Inspect the TRIDENT logs.")


if __name__ == "__main__":
    main()
