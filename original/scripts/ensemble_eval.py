"""
Original two-pass ensemble evaluation for WSI-VQA.

Pass 1: run main.py WITHOUT --open_ended_cancer_prior   → generates MCQ predictions
Pass 2: run main.py WITH    --open_ended_cancer_prior   → generates Open-ended predictions

Per-question deterministic rule:
    if is_mcq:  use pass1 prediction (baseline, no cancer bias)
    else:       use pass2 prediction (cancer prior helps histology-type Qs)

Invalid pred ('?' / empty) counted as wrong (fixes SequenceMatcher short-text artifact).

Usage:
    python ensemble_eval.py <pass1_dir> <pass2_dir>
    python ensemble_eval.py                                       # uses defaults (W1-06 + W1b-01)
"""
import os, json, sys, hashlib, difflib, re
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge


def parse_choices_str(s):
    if isinstance(s, list): return s
    if not isinstance(s, str) or not s.strip(): return None
    parts = re.findall(r'[A-H]\.\s*([^A-H]*?)(?=\s+[A-H]\.|$)', s)
    return [p.strip() for p in parts] if parts else None


def expand_letter(text, cl):
    if not cl: return text
    t = text.strip().upper()
    if len(t) == 1 and t in 'ABCDEFGH':
        idx = ord(t) - ord('A')
        if 0 <= idx < len(cl): return cl[idx]
    return text


def acc_of_seq(choices, gt, res):
    if not choices: return None
    score = difflib.SequenceMatcher(None, res, gt).quick_ratio()
    for item in choices:
        if difflib.SequenceMatcher(None, res, item).quick_ratio() > score: return False
    return True


def make_key(long_id, q):
    return f"{long_id}_{hashlib.md5(q.encode()).hexdigest()[:8]}"


def load(d):
    out = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.json') or '_summary' in fn: continue
        s = json.load(open(os.path.join(d, fn)))
        lid = s.get('long_id') or s.get('wsi_full_id')
        k = make_key(lid, s['question'])
        out[k] = s
    return out


def main(pass1_dir, pass2_dir):
    p1 = load(pass1_dir)
    p2 = load(pass2_dir)
    common = set(p1.keys()) & set(p2.keys())
    print(f"Pass 1 (no-prior):     {len(p1)} cases  [{pass1_dir}]")
    print(f"Pass 2 (cancer-prior): {len(p2)} cases  [{pass2_dir}]")
    print(f"Common cases:          {len(common)}")

    gts, res = {}, {}
    mcq_n = mcq_c = open_n = open_c = 0
    for k in common:
        d1 = p1[k]; d2 = p2[k]
        gt = str(d1.get('ground_truth', '')).strip()
        cs = d1.get('choices')
        cl = cs if isinstance(cs, list) else parse_choices_str(cs)
        is_mcq = bool(cl and len(cl) > 0)

        # Deterministic pick: MCQ from pass1, Open from pass2
        pick = d1 if is_mcq else d2
        pred = str(pick.get('pred_answer', '')).strip()

        gt_e = expand_letter(gt, cl)
        pred_e = expand_letter(pred, cl)
        if gt_e and pred_e:
            gts[k] = [gt_e]; res[k] = [pred_e]

        if is_mcq:
            mcq_n += 1
            if pred in ('?', '') or len(pred) == 0: pass  # invalid → wrong
            elif acc_of_seq(cl, gt_e, pred_e): mcq_c += 1
        else:
            open_n += 1
            if gt and pred and pred != '?' and (pred.lower() in gt.lower() or gt.lower() in pred.lower()):
                open_c += 1

    bleu, _ = Bleu(4).compute_score(gts, res)
    rouge, _ = Rouge().compute_score(gts, res)
    tot_c = mcq_c + open_c
    tot_n = mcq_n + open_n

    print(f"\n===== Ensemble Result =====")
    print(f"Total:  {tot_c}/{tot_n} = {tot_c/tot_n*100:.2f}%")
    print(f"  MCQ:  {mcq_c}/{mcq_n} = {mcq_c/max(mcq_n,1)*100:.2f}% (from pass1)")
    print(f"  Open: {open_c}/{open_n} = {open_c/max(open_n,1)*100:.2f}% (from pass2)")
    print(f"BLEU-1: {bleu[0]:.4f}  BLEU-4: {bleu[3]:.4f}  ROUGE-L: {rouge:.4f}")


if __name__ == '__main__':
    if len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 1:
        # Default directories produced by the two-pass launcher
        main(
            'outputs/wsivqa-pass1-no-prior',
            'outputs/wsivqa-pass2-cancer-prior',
        )
    else:
        print(__doc__)
        sys.exit(1)
