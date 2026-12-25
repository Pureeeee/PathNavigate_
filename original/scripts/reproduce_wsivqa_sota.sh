#!/usr/bin/env bash
# The original two-pass procedure with configurable paths and devices.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

pass1="$results/wsivqa-pass1-no-prior"
pass2="$results/wsivqa-pass2-cancer-prior"

echo "Pass 1 / MCQ"
"$python_bin" "$original_dir/main.py" "${common[@]}" --save_dir "$pass1"
echo "Pass 2 / open-ended"
"$python_bin" "$original_dir/main.py" "${common[@]}" --open_ended_cancer_prior --save_dir "$pass2"
echo "Evaluate the intersection of the two passes"
"$python_bin" "$original_dir/scripts/ensemble_eval.py" "$pass1" "$pass2"
