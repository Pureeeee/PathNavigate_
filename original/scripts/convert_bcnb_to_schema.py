"""
Convert SlideBench-VQA-BCNB.csv (SlideBench evaluation subset, 7274 MCQs,
1058 unique slides, breast cancer) into our JSON schema.

Input CSV columns:
    ID, Slide (int id 1..1058), Task, Question, A, B, C, D, Answer

BCNB specifics:
    - All single-cancer (breast core-needle biopsy)
    - 7 tasks per slide: Tumor, ER, PR, HER2, HER2 Expression,
                         Histological grading, Molecular subtype
    - 3-way MCQ (A/B/C; D is empty for most questions)
    - GT answers are single letters A/B/C/D

Output JSON schema (matches what main_bcnb_v2.py's load_all_vqa_pairs expects):
    {
      "long_id"      : "<slide_id>"              (string integer 1..1058)
      "wsi_full_id"  : "<slide_id>"              (same)
      "question"     : text
      "choices"      : "A. <text> B. <text> C. <text>" (3-way; D dropped if empty)
      "ground_truth" : A/B/C/D letter
      "q_type"       : "clinical" | "morphology" (mapped from Task)
      "is_mcq"       : True
      "task"         : original Task name (Tumor / ER / PR / HER2 / ...)
      "dataset"      : "bcnb"
    }

Run with --help for input and output paths.
"""
import argparse
import csv
import json
import os
from collections import Counter

# BCNB task → our q_type bucket.
# Morphology: image-based histology (type, grading, subtype)
# Clinical: biomarker/receptor questions that typically need IHC info
_TASK_TO_QTYPE = {
    "Tumor":                "morphology",   # IDC vs ILC vs Other
    "Histological grading": "morphology",   # Grade 1/2/3 by histology
    "Molecular subtype":    "morphology",   # Luminal A/B, HER2+, Triple negative
    "ER":                   "clinical",     # ER status (IHC)
    "PR":                   "clinical",     # PR status (IHC)
    "HER2":                 "clinical",     # HER2 status
    "HER2 Expression":      "clinical",     # HER2 expression level 0/1+/2+/3+
}


def main():
    parser = argparse.ArgumentParser(description="Convert the SlideBench BCNB CSV to the original question schema.")
    parser.add_argument("--csv", required=True, help="SlideBench-VQA-BCNB.csv")
    parser.add_argument("--features-5x", required=True, help="Directory of per-slide 5x H5 files")
    parser.add_argument("--output", required=True, help="Output JSON file")
    args = parser.parse_args()
    CSV_IN = args.csv
    FEAT_5X_DIR = args.features_5x
    JSON_OUT = os.path.abspath(args.output)
    MISSING_OUT = os.path.splitext(JSON_OUT)[0] + "_missing.txt"
    if not os.path.isdir(FEAT_5X_DIR):
        parser.error(f"Missing 5x feature directory: {FEAT_5X_DIR}")
    # Build slide-id -> h5 presence set (ignore missing feature slides)
    slides_with_feats = set()
    if os.path.isdir(FEAT_5X_DIR):
        for fn in os.listdir(FEAT_5X_DIR):
            if fn.endswith(".h5"):
                slides_with_feats.add(fn[:-3])  # strip .h5
    print(f"slides with features : {len(slides_with_feats)} at {FEAT_5X_DIR}")

    if not slides_with_feats:
        parser.error("No H5 files found in the 5x feature directory")

    out = []
    missing = set()
    dropped = 0
    per_qtype = Counter()
    per_task = Counter()

    with open(CSV_IN, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            slide_id = str(row["Slide"]).strip()
            if slide_id not in slides_with_feats:
                missing.add(slide_id)
                dropped += 1
                continue

            task = row.get("Task", "").strip()
            question = row.get("Question", "").strip()
            A = row.get("A", "").strip()
            B = row.get("B", "").strip()
            C = row.get("C", "").strip()
            D = row.get("D", "").strip()
            answer = row.get("Answer", "").strip().upper()

            # Build choices string (skip empty D for 3-way MCQ)
            choice_parts = []
            if A: choice_parts.append(f"A. {A}")
            if B: choice_parts.append(f"B. {B}")
            if C: choice_parts.append(f"C. {C}")
            if D: choice_parts.append(f"D. {D}")
            choices_str = " ".join(choice_parts)

            qtype = _TASK_TO_QTYPE.get(task, "other")
            per_qtype[qtype] += 1
            per_task[task] += 1

            out.append({
                "long_id":      slide_id,
                "wsi_full_id":  slide_id,
                "question":     question,
                "choices":      choices_str,
                "ground_truth": answer,
                "q_type":       qtype,
                "is_mcq":       True,
                "task":         task,
                "dataset":      "bcnb",
            })

    os.makedirs(os.path.dirname(JSON_OUT), exist_ok=True)
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    with open(MISSING_OUT, "w") as f:
        for s in sorted(missing, key=lambda x: int(x) if x.isdigit() else 99999):
            f.write(s + "\n")

    total_csv = len(out) + dropped
    print()
    print(f"wrote {len(out)} questions to {JSON_OUT}")
    print(f"dropped {dropped} Qs from {len(missing)} slides missing features")
    print(f"  loss rate: {dropped/max(total_csv,1)*100:.1f}%")
    print(f"missing slide list -> {MISSING_OUT}")
    print()
    print("q_type distribution:")
    for k, v in per_qtype.most_common():
        print(f"  {k:12s} {v}")
    print()
    print("task distribution:")
    for k, v in per_task.most_common():
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
