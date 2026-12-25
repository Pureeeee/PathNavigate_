"""
Unified eval script — same metric (PathAgent's metics.py logic) on any result dir.

Reproduces the official PathAgent eval (BLEU + ROUGE + SequenceMatcher MCQ +
substring Open-acc) so SurpriseNav and PathAgent runs can be compared apples-to-apples
on WSI-VQA / WSI-Bench / SlideBench.

Skips METEOR (no Java) — BLEU/ROUGE are sufficient for fair comparison.

Handles two result formats:
- PathAgent: pred_answer is full text, choices is a list, long_id present
- SurpriseNav: pred_answer is letter "A"/"D" for MCQ, choices is "A. xxx B. yyy" string,
  uses wsi_full_id; letters are expanded to text before SequenceMatcher.

Choice-string parser preserves trailing commas (matches earlier reported numbers).

Usage:
    python eval_pathagent_metrics.py \\
        "outputs/wsivqa-pass1-no-prior=SurpriseNav W1-06 (WSI-VQA)" \\
        "outputs/wsi-vqa=PathAgent original" \\
        "outputs/pathagent-qwen35-vllm-shard0=PathAgent+Qwen3.5 shard0"

Or in shard-merge mode (combine multiple dirs into one eval):
    python eval_pathagent_metrics.py --merge \\
        "label=SurpriseNav W1-06 SlideBench" \\
        outputs/slidebench-tcga-W1-06-shard{0..5}
"""
import os, json, hashlib, difflib, sys, re, argparse
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge


def make_unique_id(long_id, q):
    return f"{long_id}_{hashlib.md5(q.encode('utf-8')).hexdigest()[:8]}"


def acc_of_seq(choices, gt, res):
    """PathAgent metics.py official MCQ accuracy: pred is closest to gt among choices."""
    if not choices:
        return None
    score = difflib.SequenceMatcher(None, res, gt).quick_ratio()
    for item in choices:
        if difflib.SequenceMatcher(None, res, item).quick_ratio() > score:
            return False
    return True


def parse_choices_str(s):
    """Parse 'A. xxx, B. yyy, C. zzz, D. www' → list, preserving trailing commas (matches earlier reports)."""
    if isinstance(s, list):
        return s
    if not isinstance(s, str) or not s.strip():
        return None
    parts = re.findall(r'[A-H]\.\s*([^A-H]*?)(?=\s+[A-H]\.|$)', s)
    return [p.strip() for p in parts] if parts else None


def expand_letter(text, cl):
    """If pred is a single letter A-H and we have a choice list, expand to full text."""
    if not cl:
        return text
    t = text.strip().upper()
    if len(t) == 1 and t in 'ABCDEFGH':
        idx = ord(t) - ord('A')
        if 0 <= idx < len(cl):
            return cl[idx]
    return text


def collect(files_iter):
    gts, res = {}, {}
    mcq_n = mcq_c = 0
    open_n = open_sub_c = 0
    n_files = 0
    for path in files_iter:
        n_files += 1
        with open(path) as f:
            s = json.load(f)
        long_id = s.get('long_id') or s.get('wsi_full_id')
        if not long_id:
            continue
        cid = make_unique_id(long_id, s.get('question', ''))
        gt = str(s.get('ground_truth', '')).strip()
        pred = str(s.get('pred_answer', '')).strip()
        cs = s.get('choices')
        cl = cs if isinstance(cs, list) else parse_choices_str(cs)

        gt_e = expand_letter(gt, cl)
        pred_e = expand_letter(pred, cl)

        if gt_e and pred_e:
            gts[cid] = [gt_e]
            res[cid] = [pred_e]

        if cl and len(cl) > 0:
            mcq_n += 1
            # Detect empty/placeholder predictions to avoid SequenceMatcher degenerate case
            _p = (pred or '').strip()
            if _p in ('?', '', None) or len(_p) == 0:
                pass  # counted as wrong
            elif acc_of_seq(cl, gt_e, pred_e):
                mcq_c += 1
        else:
            open_n += 1
            if gt and pred and (pred.lower() in gt.lower() or gt.lower() in pred.lower()):
                open_sub_c += 1
    return gts, res, mcq_n, mcq_c, open_n, open_sub_c, n_files


def eval_files(files, label):
    gts, res, mcq_n, mcq_c, open_n, open_sub_c, n_files = collect(files)
    bleu, _ = Bleu(4).compute_score(gts, res)
    rouge, _ = Rouge().compute_score(gts, res)
    total_c = mcq_c + open_sub_c
    total_n = mcq_n + open_n
    print(f"\n=== {label} ===")
    print(f"files: {n_files}, eval: {len(gts)}")
    print(f"Total:   {total_c}/{total_n} = {total_c/max(total_n,1)*100:.2f}%")
    print(f"  MCQ (SeqMatcher):  {mcq_c}/{mcq_n} = {mcq_c/max(mcq_n,1)*100:.2f}%")
    print(f"  Open (substring):  {open_sub_c}/{open_n} = {open_sub_c/max(open_n,1)*100:.2f}%")
    print(f"BLEU-1: {bleu[0]:.4f}  BLEU-4: {bleu[3]:.4f}  ROUGE-L: {rouge:.4f}")


def files_in(d):
    return [
        os.path.join(d, f)
        for f in sorted(os.listdir(d))
        if f.endswith('.json') and '_summary' not in f
    ]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--merge', action='store_true',
                    help='Merge mode: first arg is "label=...", rest are dirs to combine')
    ap.add_argument('targets', nargs='+',
                    help='Either "DIR=LABEL" pairs (default mode), or "label=..." then dir paths (--merge)')
    args = ap.parse_args()

    if args.merge:
        label = args.targets[0].split('=', 1)[1] if '=' in args.targets[0] else 'merged'
        dirs = args.targets[1:]
        files = []
        for d in dirs:
            files.extend(files_in(d))
        eval_files(files, label)
    else:
        for arg in args.targets:
            d, lbl = arg.split('=', 1)
            eval_files(files_in(d), lbl)
