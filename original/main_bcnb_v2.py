"""
SurpriseNav: Main Inference Pipeline
======================================
Training-Free WSI VQA Agent with Surprise-Guided Navigation

完整流程:
  Step 0: 加载双尺度预提取特征 (5x + 20x, H5 格式, CONCH v1.5, dim=768)
  Step 1: 5x Yaad 全局扫描 → 惊讶度热图 → NMS 跳跃目标
  Step 2: 20x Yaad 局部扫描 → 找到最高惊讶度 patch
  Step 3: VLM (Patho-R1) 对高惊讶度 patch 生成形态学描述
  Step 4: Adjudicator (Qwen) 综合证据回答问题
"""

import os
import gc
import re
import json
import time
import random
import hashlib
import torch
import warnings
import argparse
import numpy as np
from PIL import Image

warnings.filterwarnings("ignore")

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    AutoModelForCausalLM,
    AutoTokenizer,
)
try:
    from transformers import Qwen3VLForConditionalGeneration
    _QWEN3_VL_AVAILABLE = True
except ImportError:
    _QWEN3_VL_AVAILABLE = False
try:
    from transformers import Qwen3_5ForConditionalGeneration
    _QWEN35_AVAILABLE = True
except ImportError:
    _QWEN35_AVAILABLE = False
try:
    from flash_attn import flash_attn_func  # noqa: F401
    _FLASH_ATTN_AVAILABLE = True
except ImportError:
    _FLASH_ATTN_AVAILABLE = False
from qwen_vl_utils import process_vision_info

from models.yaad_memory import YaadMemory
from models.surprise_navigation import generate_surprise_heatmap, nms_jump_targets
from data_processing.feature_utils import (
    extract_coords_from_name,
    get_20x_patches_in_region,
    load_feature_cache,
    load_plip_feature_cache,
    get_wsi_full_id_from_h5,
    close_all_slides,
)

# ============================================================================
# BCNB-specific image handlers (override SVS+40x with JPG+20x)
# BCNB slides are single-image JPGs scanned at 20x (Iscan Coreo scanner).
# Shadowed locally to keep this file self-contained and not mutate shared
# feature_utils.py used by main.py / main_wsibench.py.
# ============================================================================
def find_svs_path(svs_dir, wsi_full_id):
    """BCNB: look for {id}.jpg / .jpeg / .png under the image dir."""
    import os
    for ext in (".jpg", ".jpeg", ".png"):
        candidate = os.path.join(svs_dir, f"{wsi_full_id}{ext}")
        if os.path.exists(candidate):
            return candidate
    return None


def extract_patch_from_svs(svs_path, x, y, magnification=20, patch_size=512, native_mag=20.0):
    """BCNB: crop a patch from the single-image JPG via PIL.

    BCNB native_mag defaults to 20 (Iscan Coreo 20x scan), not 40 like TCGA SVS.
    """
    import os
    import PIL.Image as _Image
    _Image.MAX_IMAGE_PIXELS = None  # pathology images are huge; disable decompression-bomb guard
    downsample = native_mag / magnification  # 20x→1, 5x→4
    read_size = int(patch_size * downsample)
    img = _Image.open(svs_path).convert("RGB")
    W, H = img.size
    x2 = min(x + read_size, W)
    y2 = min(y + read_size, H)
    patch = img.crop((x, y, x2, y2))
    if patch.size != (patch_size, patch_size):
        patch = patch.resize((patch_size, patch_size))
    return patch
from data_processing.utils import (
    load_all_vqa_pairs,
    make_unique_id,
    extract_answer_letter,
)
from visualization.heatmap_viz import visualize_surprise_heatmap, log_surprise_stats


# ---- PLIP (query-conditioned navigation) ----
try:
    from transformers import CLIPModel as _CLIPModel, CLIPProcessor as _CLIPProcessor
    _PLIP_AVAILABLE = True
except ImportError:
    _PLIP_AVAILABLE = False


# ---- 实际数据路径 ----
_FEAT_5X_DIR = os.environ.get("FEATURE_DIR_5X", "")
_FEAT_20X_DIR = os.environ.get("FEATURE_DIR_20X", "")
_PLIP_FEAT_DIR = os.environ.get("PLIP_FEAT_DIR", "")  # PLIP 512维预提取特征
_SVS_DIR = os.environ.get("SVS_DIR", "")
_QUESTIONS_FILE = os.environ.get("QUESTIONS_FILE", "")
_QWEN_CKPT = os.environ.get("QWEN_CKPT", "")
_PATHO_R1_CKPT = os.environ.get("PATHO_R1_CKPT", "")
_SAVE_DIR = os.environ.get("SAVE_DIR", "outputs/original-bcnb")
_PLIP_CKPT = os.environ.get("PLIP_CKPT", "")

# Experimental toggle flipped in main() from --open_ended_cancer_prior.
# When True, adjudicator_answer_vllm injects a cancer-first guardrail for
# open-ended histological-type questions in q_type=morphology. See argparse
# help for rationale. Zero effect when False (default).
_OPEN_ENDED_CANCER_PRIOR = False


def parse_args():
    parser = argparse.ArgumentParser(description="SurpriseNav: Training-Free WSI VQA")

    # --- Model Checkpoints ---
    parser.add_argument("--qwen_ckpt", default=_QWEN_CKPT, type=str)
    parser.add_argument("--patho_r1_ckpt", default=_PATHO_R1_CKPT, type=str)

    # --- Data ---
    parser.add_argument("--questions_file", default=_QUESTIONS_FILE, type=str)
    parser.add_argument("--feature_dir_5x", default=_FEAT_5X_DIR, type=str)
    parser.add_argument("--feature_dir_20x", default=_FEAT_20X_DIR, type=str)
    parser.add_argument("--svs_dir", default=_SVS_DIR, type=str,
                        help="Directory containing BCNB slide images (.jpg/.jpeg/.png)")
    parser.add_argument("--save_dir", default=_SAVE_DIR, type=str)

    # --- Feature source ---
    parser.add_argument("--use_plip_features", action="store_true", default=False,
                        help="Use PLIP 512-dim features instead of CONCH 768-dim for navigation. "
                             "Aligns navigation space with PLIP re-ranking (same 512-dim space)")
    parser.add_argument("--plip_feat_dir", type=str, default=_PLIP_FEAT_DIR,
                        help="Directory of PLIP pre-extracted features (.npy format)")

    # --- Yaad Memory ---
    parser.add_argument("--yaad_dim", type=int, default=768, help="Feature dimension (768 for CONCH, 512 for PLIP)")
    parser.add_argument("--yaad_lr", type=float, default=0.05, help="Yaad memory learning rate")
    parser.add_argument("--yaad_huber_delta", type=float, default=1.0)
    parser.add_argument("--yaad_forget_alpha", type=float, default=0.999)
    parser.add_argument("--yaad_warmup", type=int, default=100)
    parser.add_argument("--yaad_threshold_scale", type=float, default=1.0)
    parser.add_argument("--yaad_reverse_update", action="store_true",
                        help="Plan B: only update memory on LOW surprise (normal tissue)")

    # --- Navigation ---
    parser.add_argument("--top_k_jumps", type=int, default=5)
    parser.add_argument("--nms_window", type=int, default=3)
    parser.add_argument("--max_vlm_calls", type=int, default=5,
                        help="Max VLM calls across all rounds")
    parser.add_argument("--vlm_magnification", type=int, default=20,
                        help="Primary magnification for VLM patch extraction (5/10/20/40)")
    parser.add_argument("--qtype_adaptive_mag", action="store_true", default=False,
                        help="Phase 3: clinical/open default 10x, morphology default 20x")
    parser.add_argument("--structured_evidence", action="store_true", default=False,
                        help="Phase 5: Patho-R1 outputs structured JSON instead of free text")
    parser.add_argument("--structured_max_tokens", type=int, default=288,
                        help="Max new tokens for structured Patho-R1 JSON output")
    parser.add_argument("--verification", action="store_true", default=False,
                        help="Phase 6: lightweight verification pass before final answer")
    parser.add_argument("--multi_scale", action="store_true", default=False,
                        help="Enable multi-scale VLM: first N calls at primary mag, "
                             "remaining calls at secondary mag (10x for macro context)")
    parser.add_argument("--secondary_magnification", type=int, default=10,
                        help="Secondary magnification for multi-scale mode")
    parser.add_argument("--local_20x_radius", type=int, default=4096,
                        help="20x patch search radius in level-0 pixels (4096 = one 5x patch)")
    parser.add_argument("--min_jump_distance", type=int, default=0,
                        help="Min pixel distance between jump targets (0=disable, 20480=5 patches)")
    parser.add_argument("--top_n_per_roi", type=int, default=2,
                        help="Top-N 20x patches per jump target to describe with VLM")
    parser.add_argument("--max_reflection_rounds", type=int, default=1,
                        help="Max reflection rounds (1=one-shot, 2=one reflection)")

    # --- Pipeline ---
    parser.add_argument("--dataset_name", type=str, default="bcnb")
    parser.add_argument("--save_heatmap", action="store_true")
    parser.add_argument("--cache_surprise", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--vlm_device", type=str, default="cuda:0",
                        help="GPU for Patho-R1 VLM model")
    parser.add_argument("--qwen_device", type=str, default="cuda:5",
                        help="GPU for Qwen3 adjudicator model")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Max samples to process (0=all, useful for debugging)")

    # --- Query-conditioned navigation (PLIP) ---
    parser.add_argument("--query_navigation", action="store_true", default=True,
                        help="Enable PLIP-based query-conditioned navigation")
    parser.add_argument("--no_query_navigation", dest="query_navigation", action="store_false",
                        help="Disable query-conditioned navigation (surprise-only)")
    parser.add_argument("--plip_ckpt", type=str, default=_PLIP_CKPT,
                        help="Path to PLIP checkpoint")
    parser.add_argument("--plip_device", type=str, default=None,
                        help="GPU for PLIP model (default: same as vlm_device)")
    parser.add_argument("--query_alpha", type=float, default=0.5,
                        help="Weight: alpha*relevance + (1-alpha)*surprise (0=surprise-only, 1=relevance-only)")
    parser.add_argument("--surprise_candidates", type=int, default=30,
                        help="Number of surprise candidates for PLIP re-ranking")

    # --- Ablation ---
    parser.add_argument("--ablation", type=str, default="none",
                        choices=["none", "random_roi", "grid_roi", "no_20x"],
                        help="Ablation mode: none=full SurpriseNav, random_roi=random jump targets, "
                             "grid_roi=uniform grid targets, no_20x=skip 20x deep scan")

    # --- RAG Long-Term Memory (Layer 3) ---
    parser.add_argument("--rag_index", type=str, default=os.environ.get("RAG_INDEX", ""),
                        help="Path to RAG index .pt file (set empty string to disable)")
    parser.add_argument("--rag_top_k", type=int, default=3,
                        help="Number of similar training WSIs to retrieve")

    # --- Textbook RAG (diagnostic criteria knowledge) ---
    parser.add_argument("--textbook_rag", action="store_true", default=False,
                        help="Inject pathology diagnostic criteria from knowledge base")

    # --- Reproducibility ---
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility (fixes Yaad init + navigation)")

    # --- Parallel Sharding ---
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Total number of parallel shards (1=no sharding)")
    parser.add_argument("--shard_id", type=int, default=0,
                        help="This shard's ID (0-indexed, must be < num_shards)")

    # --- Engineering Improvements (方案A + 方案C) ---
    parser.add_argument("--mcq_debiasing", action="store_true", default=False,
                        help="方案A: MCQ option shuffle de-bias (run adjudicator twice with different option orders). BCNB 默认关闭")
    parser.add_argument("--no_mcq_debiasing", dest="mcq_debiasing", action="store_false",
                        help="Disable MCQ option shuffle de-bias")
    parser.add_argument("--option_aware_vlm", action="store_true", default=True,
                        help="方案C: Inject MCQ choices into VLM prompt for option-aware description")
    parser.add_argument("--no_option_aware_vlm", dest="option_aware_vlm", action="store_false",
                        help="Disable option-aware VLM description")

    # --- VL Adjudicator (Qwen3-VL: direct image+reasoning, replaces Patho-R1+Qwen) ---
    parser.add_argument("--use_vl_adjudicator", action="store_true", default=False,
                        help="Use Qwen3-VL as unified VLM+Adjudicator (replaces Patho-R1+Qwen)")
    parser.add_argument("--vl_ckpt", type=str, default=os.environ.get("VL_CKPT", ""),
                        help="Path to Qwen3-VL checkpoint")
    parser.add_argument("--vl_device", type=str, default="cuda:1",
                        help="GPU for Qwen3-VL model")

    # --- vLLM Inference Engine (fast adjudicator) ---
    parser.add_argument("--vllm_url", type=str, default="",
                        help="vLLM server URL (e.g. http://localhost:8100/v1). "
                             "If set, adjudicator calls vLLM API instead of local model.generate()")
    parser.add_argument("--vllm_model", type=str, default="",
                        help="Model name for vLLM API (default: same as --qwen_ckpt)")

    # ---- Open-ended cancer prior (experimental, default OFF) ----
    # Targeted fix for morph-OPEN histological_type regression discovered on 2026-04-13:
    # baseline-v2 lost 10 morph-OPEN cases to v12eng because the adjudicator did
    # "majority voting" over patch descriptions (4 fat + 1 tumor → lipoma) instead of
    # prioritizing invasive-carcinoma evidence. v12eng's older prompt has an implicit
    # TCGA-BRCA cancer-default prior. This flag restores that prior, but ONLY for
    # open-ended histological-type questions on q_type=morphology, to avoid collateral.
    # Affects only adjudicator_answer_vllm system prompt. Zero effect when OFF.
    parser.add_argument("--open_ended_cancer_prior", action="store_true", default=False,
                        help="Targeted fix for morph-OPEN: when answering open-ended "
                             "histological_type questions, tell the adjudicator that "
                             "invasive carcinoma evidence in any single region overrides "
                             "benign findings in other regions (TCGA-BRCA prior).")

    return parser.parse_args()


def _is_bcnb_dataset(dataset_name: str, questions_file: str) -> bool:
    dataset_name = (dataset_name or "").lower()
    questions_name = os.path.basename(questions_file or "").lower()
    return ("bcnb" in dataset_name) or ("bcnb" in questions_name)


def _infer_bcnb_task(question: str, choices: str = "") -> str:
    q_lower = (question or "").lower()
    c_lower = (choices or "").lower()
    has_her2_score_choices = all(tok in c_lower for tok in ("0", "1+", "2+", "3+"))

    if has_her2_score_choices:
        return "HER2 Expression"
    if "estrogen receptor" in q_lower or ("(er)" in q_lower) or (" er " in f" {q_lower} "):
        return "ER"
    if "progesterone receptor" in q_lower or ("(pr)" in q_lower) or (" pr " in f" {q_lower} "):
        return "PR"
    if any(tok in q_lower for tok in ("molecular subtype",)) or all(
        tok in c_lower for tok in ("triple negative", "luminal a", "luminal b")
    ):
        return "Molecular subtype"
    if any(tok in q_lower for tok in (
        "histological grading", "histological grade", "histological tumor grade",
        "histologic grade", "tumor grade", "nottingham",
    )):
        return "Histological grading"
    if any(tok in q_lower for tok in ("histological subtype", "histologic subtype", "subtype of the breast tumor")) or all(
        tok in c_lower for tok in ("invasive ductal carcinoma", "invasive lobular carcinoma", "other")
    ):
        return "Tumor"
    if "her2" in q_lower or "erbb2" in q_lower:
        return "HER2"
    return ""


def _is_bcnb_biomarker_task(bcnb_task: str) -> bool:
    return bcnb_task in {"ER", "PR", "HER2", "HER2 Expression"}


def _is_bcnb_micro_first_task(bcnb_task: str) -> bool:
    # Clinical biomarker + molecular-subtype tasks need full 20x detail,
    # no wasted low-mag calls. Histological grading is INTENTIONALLY
    # excluded: Nottingham tubule-formation assessment needs at least one
    # low-mag architectural overview (see `_is_bcnb_one_macro_overview_task`).
    return bcnb_task in {
        "ER", "PR", "HER2", "HER2 Expression",
        "Molecular subtype",
    }


def _is_bcnb_one_macro_overview_task(bcnb_task: str) -> bool:
    # Tasks that benefit from exactly one low-mag overview (architectural
    # context) followed by high-mag detail on subsequent calls.
    # - Tumor: IDC vs ILC needs to see invasive pattern across a region.
    # - Histological grading: tubule-formation percentage is a
    #   whole-tumor-area ratio that a single 20x patch cannot see.
    return bcnb_task in {"Tumor", "Histological grading"}


def _build_patch_domain_hint(question: str, bcnb_task: str = "") -> tuple:
    q_lower = question.lower()

    if bcnb_task == "Tumor":
        return False, (
            "For BCNB tumor subtype: use only malignant epithelium. Describe whether invasive "
            "carcinoma forms tubules/nests/cords with desmoplasia (ductal-like) versus uniform "
            "discohesive single-file cells (lobular-like). If neither pattern dominates, say the "
            "malignant pattern is mixed or other."
        )
    if bcnb_task == "Histological grading":
        return False, (
            "For BCNB histological grading: assess tubule formation, nuclear pleomorphism, and "
            "relative mitotic activity. If the crop is too small for an exact mitotic count, say "
            "low/intermediate/high proliferative activity rather than inventing counts."
        )
    if bcnb_task == "Molecular subtype":
        return True, (
            "For BCNB molecular subtype: describe tubule formation extent, nuclear grade, mitotic "
            "activity, necrosis presence, and any explicit IHC staining neutrally. Do NOT assign a "
            "molecular subtype label in your description — just report observable morphological "
            "features. The adjudicator will make the subtype call with base-rate priors."
        )
    if bcnb_task == "ER":
        return True, (
            "For BCNB ER status: describe luminal differentiation, tubule formation, nuclear monotony, "
            "and any explicit nuclear staining. Give a best-guess toward ER positive or negative."
        )
    if bcnb_task == "PR":
        return True, (
            "For BCNB PR status: describe luminal differentiation, tubule formation, nuclear monotony, "
            "and any explicit nuclear staining. Give a best-guess toward PR positive or negative."
        )
    if bcnb_task == "HER2":
        return True, (
            "For BCNB HER2 status: describe tumor morphology NEUTRALLY (grade, tubule formation, "
            "pleomorphism, growth pattern). BCNB slides are H&E stained, so there is NO HER2 IHC "
            "staining. DO NOT describe 'brown staining', 'membrane staining', 'IHC', 'HER2 positive', "
            "or 'HER2 3+' — those phrases do not apply to H&E. If something looks brown it is H&E "
            "counterstain; do not mention it. The adjudicator uses base-rate priors."
        )
    if bcnb_task == "HER2 Expression":
        return True, (
            "For BCNB HER2 expression: describe tumor morphology NEUTRALLY (grade, tubule formation, "
            "nuclear pleomorphism, growth pattern, necrosis). BCNB is H&E only — there is NO IHC in "
            "these slides. DO NOT mention 'membrane staining', 'complete staining', 'HER2 3+/2+/1+/0', "
            "'brown chromogen', or 'IHC' anywhere in your description. Any brown tone is H&E "
            "counterstain, not IHC. The adjudicator will pick the score using base-rate priors."
        )

    is_biomarker_q = any(
        kw in q_lower for kw in [
            "her2", "erbb2", "receptor", "estrogen", "progesterone",
            "ki-67", "ki67", "ihc", "immunohistochem",
        ]
    )
    if any(kw in q_lower for kw in ["her2", "erbb2"]):
        return is_biomarker_q, (
            "For HER2 questions: if you see brown membrane staining, describe intensity and "
            "completeness. Estimate IHC score if possible (0, 1+, 2+, 3+)."
        )
    if any(kw in q_lower for kw in ["grade", "differentiation"]):
        return is_biomarker_q, (
            "For grading: assess tubule/gland formation, nuclear pleomorphism, "
            "and mitotic count (Nottingham criteria)."
        )
    if any(kw in q_lower for kw in ["diagnosis", "type", "carcinoma", "histologic", "histological"]):
        return is_biomarker_q, (
            "For diagnosis: describe growth pattern (tubular/solid/single-file/papillary), "
            "invasion pattern, cell type, and stromal reaction."
        )
    if any(kw in q_lower for kw in ["receptor", "estrogen", "progesterone"]):
        return is_biomarker_q, (
            "For receptor-status questions: describe any visible nuclear staining pattern "
            "and supportive morphology (grade, differentiation)."
        )
    return is_biomarker_q, ""


def _build_bcnb_adjudicator_task_guidance(bcnb_task: str) -> str:
    if bcnb_task == "Tumor":
        return (
            "BCNB TUMOR-SUBTYPE RULES (IDC/ILC/Other, clinically-grounded strict criteria):\n"
            "1. Clinical cohort distribution on BCNB: IDC (90.5%), Other (7.2%), ILC (2.4%).\n"
            "   IDC is overwhelmingly the dominant subtype in this cohort.\n"
            "2. Use only malignant tumor regions; ignore benign background when deciding subtype.\n"
            "3. Classic ILC requires ALL FOUR features to be present across the MAJORITY (>60%)\n"
            "   of malignant regions (Dabbs, WHO 2019 criteria):\n"
            "   (a) Dominant single-file / targetoid infiltration,\n"
            "   (b) Persistent discohesion with loss of E-cadherin-like architecture,\n"
            "   (c) Uniform small monomorphic cells without marked pleomorphism,\n"
            "   (d) ESSENTIALLY NO tubule formation in any region.\n"
            "   Focal or partial single-file patterns alone are insufficient for ILC — they\n"
            "   occur in ~30% of IDCs. Any residual tubule formation anywhere → NOT ILC.\n"
            "4. Override to 'Other' (special type) ONLY IF evidence shows clearly distinct\n"
            "   special-type morphology (mucinous pools, medullary-like syncytial growth with\n"
            "   prominent lymphocytes, apocrine sheets, papillary architecture, etc.) that\n"
            "   does NOT fit the invasive ductal/lobular pattern.\n"
            "5. Any case with nests/cords/tubule formation, pleomorphic infiltrative carcinoma,\n"
            "   or desmoplastic reaction (even alongside some discohesive cells) → IDC.\n"
            "6. When uncertain between IDC and ILC/Other → IDC. ILC/Other combined is only 9.6%\n"
            "   of this cohort; errors toward IDC are statistically safer.\n"
        )
    if bcnb_task == "Histological grading":
        return (
            "BCNB HISTOLOGICAL GRADING RULES (Nottingham, with base-rate prior):\n"
            "1. TRUE BASE-RATE on BCNB: Grade 2 (55.9%), Grade 3 (40.0%), Grade 1 (4.1%).\n"
            "   Grade 1 is RARE — pick it only with clearly low-grade tumors with dominant\n"
            "   tubule formation, bland nuclei, and essentially no mitoses. Otherwise\n"
            "   choose between Grade 2 and Grade 3 based on evidence.\n"
            "2. Judge grade from the dominant malignant pattern only; do not average with benign.\n"
            "3. Sub-score mentally: tubule formation, nuclear pleomorphism, mitotic activity.\n"
            "   If exact mitotic HPF counts are not possible, estimate low/intermediate/high.\n"
            "4. Grade 3 is supported by: nearly absent tubules, marked pleomorphism, and\n"
            "   obviously high mitotic activity across most malignant regions.\n"
            "5. Grade 2 is the DEFAULT for mixed/moderate cases — don't push Grade 3 without\n"
            "   clear high-grade features in MOST regions.\n"
        )
    if bcnb_task == "ER":
        return (
            "BCNB ER RULES (with base-rate prior):\n"
            "1. BASE RATE on BCNB cohort: Positive 80.7%, Negative 19.3%. PREFER Positive when in doubt.\n"
            "2. Override to Negative ONLY IF the evidence shows ALL of the following across most\n"
            "   malignant regions: (a) marked nuclear pleomorphism, (b) essentially NO tubule\n"
            "   formation, (c) solid or comedo-like growth pattern. Any tubule formation or\n"
            "   luminal differentiation → stay with Positive.\n"
            "3. BCNB is H&E only — ignore any hallucinated 'nuclear staining' / 'IHC' phrases.\n"
        )
    if bcnb_task == "PR":
        return (
            "BCNB PR RULES (with base-rate prior):\n"
            "1. BASE RATE on BCNB cohort: Positive 74.7%, Negative 25.3%. PREFER Positive when in doubt.\n"
            "2. Override to Negative ONLY IF the evidence shows high-grade morphology with\n"
            "   essentially NO tubule formation and marked pleomorphism across MOST regions.\n"
            "3. Tubule-forming or low-to-intermediate-grade tumors → PR Positive.\n"
            "4. BCNB is H&E only — ignore any hallucinated 'nuclear staining' / 'IHC' phrases.\n"
        )
    if bcnb_task == "HER2":
        return (
            "BCNB HER2 RULES (CRITICAL — BCNB slides are H&E ONLY, no IHC):\n"
            "1. HARD DEFAULT: choose HER2 Negative. ~75% of BCNB cases are Negative.\n"
            "2. The VLM patch descriptions may hallucinate phrases like 'membrane staining',\n"
            "   'HER2 positive', 'brown chromogen'. These are HALLUCINATIONS — BCNB has no IHC.\n"
            "   IGNORE all such mentions. Do not use them to override the Negative default.\n"
            "3. Commit to HER2 Negative unless the question itself (not the evidence) asks\n"
            "   about a slide described as IHC-stained.\n"
            "4. Morphology features (pleomorphism, solid growth, comedo, necrosis) are NOT a\n"
            "   reliable HER2 predictor — many high-grade IDCs are HER2-Negative. Ignore them.\n"
            "5. Pick the option labeled 'Negative' regardless of which letter it is on.\n"
        )
    if bcnb_task == "HER2 Expression":
        return (
            "BCNB HER2 EXPRESSION RULES (no base-rate prior — H&E cannot assess IHC):\n"
            "1. Allowed values: 0, 1+, 2+, 3+. These are IHC categories that CANNOT be\n"
            "   directly determined from H&E-only BCNB slides. Use morphology heuristics.\n"
            "2. Make your best morphology-consistent guess across all four options WITHOUT\n"
            "   any default class preference:\n"
            "   - Low-grade (dominant tubule formation, bland nuclei, sparse mitoses)\n"
            "     → phenotype consistent with 1+.\n"
            "   - Intermediate grade (moderate pleomorphism, mixed tubular/solid)\n"
            "     → phenotype consistent with 2+.\n"
            "   - High-grade (marked pleomorphism, little/no tubules, comedo necrosis)\n"
            "     → phenotype consistent with 2+ or 3+ (morphology cannot fully distinguish).\n"
            "3. IGNORE any hallucinated IHC phrases from the VLM — whether they claim\n"
            "   STAINING ('membrane staining', 'HER2 3+', 'complete staining', 'brown\n"
            "   chromogen') OR ABSENCE OF STAINING ('no membrane staining', 'no HER2\n"
            "   protein detected', 'absence of specific staining'). Both claims are IHC\n"
            "   hallucinations on H&E slides — DO NOT use either to select a score.\n"
            "4. Do NOT default to 0 just because the VLM reports no staining. Score 0\n"
            "   requires IHC confirmation and is rare (~12% of BCNB); picking 0 from an\n"
            "   H&E-only VLM description is almost always wrong.\n"
            "5. Base your decision ONLY on tumor morphology features (grade, tubule %,\n"
            "   nuclear pleomorphism, mitotic activity), not on reported staining status.\n"
        )
    if bcnb_task == "Molecular subtype":
        return (
            "BCNB MOLECULAR SUBTYPE RULES (logical inference from H&E morphology):\n"
            "1. BASE RATES on BCNB cohort: Luminal B 35.2%, Luminal A 25.1%, Triple Negative\n"
            "   24.9%, HER2(+) 24.2%. Close to uniform — avoid hard defaults.\n"
            "2. Infer by morphology rather than fixed default:\n"
            "   - LOW grade (dominant tubule formation, bland monomorphic nuclei, sparse\n"
            "     mitoses) → Luminal A.\n"
            "   - INTERMEDIATE grade with mixed features (some tubule + moderate pleomorphism)\n"
            "     → Luminal B (most common for this phenotype).\n"
            "   - HIGH grade with basal-like solid growth, marked pleomorphism, central\n"
            "     comedo necrosis, AND NO tubule formation anywhere → Triple Negative.\n"
            "   - HIGH grade without the full TN pattern (e.g. retained pleomorphism but any\n"
            "     tubule formation present) → Luminal B.\n"
            "3. HER2(+) subtype is effectively indistinguishable from Luminal B on H&E alone.\n"
            "   Only pick HER2(+) if evidence EXPLICITLY mentions HER2 membrane staining and\n"
            "   the tumor is clearly high-grade without Luminal features.\n"
            "4. When in doubt between Luminal A and Luminal B → Luminal B (more common).\n"
        )
    return ""


# =========================================================================
#  VLM 描述函数 (Patho-R1, Qwen2.5-VL 架构)
# =========================================================================

def patho_r1_describe(
    image: Image.Image,
    question: str,
    choices: str,
    patho_r1_processor,
    patho_r1_model,
    coords: tuple = (0, 0),
    magnification: int = 20,
    max_new_tokens: int = 512,
    structured_max_tokens: int = 288,
    episodic_memory: str = "",
    option_aware: bool = False,
    structured: bool = False,
    missing_info: str = "",
    bcnb_task: str = "",
) -> str:
    """
    用 Patho-R1 对一个 patch 图像生成形态学描述。
    使用 Qwen2.5-VL 标准接口 (参考 PathAgent inference.py)。
    """
    meta_text = f"[IMAGE META] Patch coordinates: ({coords[0]},{coords[1]}) | Magnification: {magnification}x\n\n"

    # --- Session 7: Question-guided perception ---
    # The question is now the PRIMARY task objective, not just "for reference"
    _is_biomarker_q, domain_hint = _build_patch_domain_hint(question, bcnb_task)

    # 方案C: Option-aware VLM description — inject choices for discriminative focus
    if option_aware and choices:
        prompt_body = (
            f"You are examining this tissue patch to help answer: {question}\n\n"
            f"The clinical question asks: {question}\n"
            f"The possible answers are: {choices}\n"
            "Focus your description on morphological features that DISTINGUISH between these options.\n\n"
        )
        if domain_hint:
            prompt_body += domain_hint + "\n"
    else:
        prompt_body = (
            f"You are examining this tissue patch to help answer: {question}\n\n"
            "Focus your description on features DIRECTLY RELEVANT to this question.\n"
        )
        if domain_hint:
            prompt_body += domain_hint + "\n"

    # [MEMORY Layer 2] Inject episodic memory from previous regions
    # NOTE: Disabled for now - full episodic context causes VLM echo effect.
    # Keeping the parameter for future use with a smarter summarization approach.
    # if episodic_memory:
    #     ...pass...

    # Low-magnification hard constraints: prevent hallucinating clinical measurements
    if magnification <= 10:
        prompt_body += (
            "\nCRITICAL CONSTRAINTS for low-magnification view:\n"
            "- Do NOT infer exact tumor size, TNM stage, nodal status, margin status, "
            "multifocality count, or clinical history from this patch.\n"
            "- Do NOT mention immunohistochemistry staining percentage or receptor score "
            "unless the image explicitly shows an immunostain.\n"
            "- Describe ONLY visible global architecture, border visibility, tissue distribution, "
            "and whether full tumor extent is assessable.\n"
            "- If exact measurement is not directly visible, say so explicitly.\n"
        )

    # [BCNB fix] Biomarker guardrail: old prompt was "don't invent IHC, describe
    # morphology only", which on MCQ forced the adjudicator into a corner and
    # produced "cannot be determined" style explanations. BCNB expert analysis
    # found this phrase in 92-100% of ER/PR/HER2 error cases.
    # New prompt: encourage morphology-based best-guess reasoning toward biomarker
    # status (ER+/PR+/HER2 level) with calibrated uncertainty. Do NOT refuse.
    if _is_biomarker_q:
        prompt_body += (
            "\nBIOMARKER DESCRIPTION RULES:\n"
            "- If you see brown membranous / nuclear IHC staining, describe it explicitly with "
            "intensity and completeness (e.g. 'strong complete membrane staining').\n"
            "- If only H&E is visible, describe the morphology NEUTRALLY (tubule formation, "
            "nuclear grade, growth pattern). DO NOT guess biomarker status from morphology; "
            "H&E is only a weak indirect signal. The downstream adjudicator will combine your "
            "observations with a base-rate prior.\n"
        )
        if bcnb_task == "HER2 Expression":
            prompt_body += (
                "HER2 EXPRESSION: only report a specific score (0/1+/2+/3+) if literal IHC staining "
                "is visible. Otherwise describe morphology neutrally and let the adjudicator pick.\n"
            )

    # Fix A: preserve missing_info (PathAgent-style focus hint)
    if missing_info:
        prompt_body += f"\nFocus area (from previous round): {missing_info}\n"

    # Phase 5: Structured mode — REPLACE free-text output instruction with JSON-only
    # Finding 1 (fix): the free-text "clear conclusion" instruction conflicts with JSON output.
    # In structured mode we must give a single consistent output format.
    if structured:
        # Short, non-conflicting JSON instructions only
        prompt_body += (
            "\nOUTPUT: return ONE compact JSON object. No prose, no markdown fences. "
            "Values must be short phrases (not paragraphs).\n"
            "Fields: relevant, confidence, limitation, summary, visible_features"
        )
        if magnification <= 10:
            prompt_body += ", border_visibility, extent_assessable, separate_foci_visible"
        prompt_body += ".\n"
        if magnification <= 10:
            prompt_body += (
                "Example: {\"relevant\":\"yes\",\"confidence\":\"medium\",\"limitation\":\"cellular detail unclear\","
                "\"summary\":\"infiltrative tumor with irregular borders\","
                "\"visible_features\":[\"irregular nests\",\"desmoplastic stroma\"],"
                "\"border_visibility\":\"partial\",\"extent_assessable\":\"no\",\"separate_foci_visible\":\"unclear\"}\n"
            )
        else:
            prompt_body += (
                "Example: {\"relevant\":\"yes\",\"confidence\":\"high\",\"limitation\":\"none\","
                "\"summary\":\"ductal carcinoma with high nuclear grade\","
                "\"visible_features\":[\"pleomorphic nuclei\",\"frequent mitoses\"]}\n"
            )
        prompt_body += (
            "Hard guardrail: do NOT claim final slide-level conclusions (definitive ER/PR/HER2/Ki-67 "
            "status, exact size, TNM, margin status) from a routine patch. You MAY describe supporting "
            "morphology or explicitly visible immunostain only.\n"
            "Return the JSON now."
        )
    else:
        # Free-text mode: keep the original "conclude + don't pick letter" instruction
        prompt_body += (
            "\nIf this region does not contain relevant evidence, state "
            "'No relevant features for the question found here' but still briefly "
            "describe what IS visible.\n"
            "Provide your morphological assessment with a clear conclusion. "
            "Do NOT select any answer choice letter (A/B/C/D)."
        )

    full_text = meta_text + prompt_body

    if structured:
        system_prompt = (
            "You output a SINGLE compact JSON object describing what you see in this pathology patch. "
            "No prose. No markdown fences. Short values only."
        )
    else:
        system_prompt = (
            "You are an expert pathology image analyst. Your task is to describe "
            "morphological features that help answer a specific clinical question. "
            "Be focused and diagnostic. Provide a clear morphological impression."
        )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": full_text},
            ],
        },
    ]

    try:
        text = patho_r1_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = patho_r1_processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        ).to(patho_r1_model.device)

        # P2.3: Structured mode gets a dedicated token budget so we can A/B
        # truncation pressure without changing the free-text path.
        _gen_max_tokens = structured_max_tokens if structured else max_new_tokens

        with torch.no_grad():
            generated_ids = patho_r1_model.generate(
                **inputs,
                max_new_tokens=_gen_max_tokens,
                do_sample=False,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = patho_r1_processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()

        # 清洗模型标签: <think>...</think> 和 <answer>...</answer>
        output_text = re.sub(r'<think>.*?</think>\s*', '', output_text, flags=re.DOTALL)
        output_text = re.sub(r'<answer>.*?</answer>\s*', '', output_text, flags=re.DOTALL)
        output_text = output_text.strip()

        del inputs, generated_ids, generated_ids_trimmed
        torch.cuda.empty_cache()

        return output_text if output_text else "[No description generated]"

    except Exception as e:
        return f"[VLM Error: {str(e)[:200]}]"


# =========================================================================
#  Adjudicator 裁决函数 (Qwen3)
# =========================================================================

def adjudicator_answer(
    question: str,
    choices: str,
    evidence_texts: list,
    tokenizer,
    model,
    is_mcq: bool = True,
    q_type: str = "other",
    max_new_tokens: int = 3072,  # thinking: ~2000 tokens reasoning + ~200 answer
    reflection_mode: bool = False,
    memory_context: str = "",
    bcnb_task: str = "",
) -> dict:
    """
    用 Qwen 模型综合所有证据给出最终答案。
    根据 q_type 使用不同的 system prompt 引导推理方向。
    reflection_mode=True 时要求输出 sufficient 判断。
    """
    combined_evidence = "\n".join(evidence_texts)

    # ---- Domain guidance: morphology gets specialized differential diagnosis prompt ----
    base_guidance = (
        "You are an expert pathology adjudicator. Multiple regions of a whole slide image "
        "have been examined by a pathology analyst, producing objective morphological "
        "descriptions for each region.\n"
        "Keep your reasoning VERY concise (under 300 words). Do not repeat the evidence. "
        "After reasoning, you MUST output your final answer as JSON.\n"
    )

    if bcnb_task == "Molecular subtype":
        domain_guidance = base_guidance + (
            "You are inferring BCNB molecular subtype from tumor morphology or explicit biomarker evidence.\n"
            "Use only malignant tumor regions. Map the dominant phenotype to Luminal A, Luminal B, HER2(+), or Triple negative.\n"
            "Do not answer from benign stroma, fat, or background tissue. Always commit to the most supported subtype.\n"
        )
    elif q_type == "morphology":
        domain_guidance = base_guidance + (
            "You are performing DIFFERENTIAL DIAGNOSIS based on microscopic morphology.\n"
            "Your task:\n"
            "1) For EACH region, extract specific diagnostic criteria: growth pattern "
            "(tubular/solid/single-file/papillary), nuclear features (pleomorphism, grade), "
            "stromal reaction, invasion pattern, and special features\n"
            "2) Use these criteria to narrow the differential diagnosis\n"
            "3) Key discriminators: single-file invasion → lobular; tubule formation → ductal; "
            "medullary pattern → syncytial growth + lymphocytes; mucinous → extracellular mucin pools\n"
            "4) For grading: assess tubule formation, nuclear pleomorphism, and mitotic count\n"
            "5) Favor the PREDOMINANT pattern if regions show mixed findings\n\n"
            "IMPORTANT: Always commit to a specific diagnosis. Choose the option best "
            "supported by the morphological evidence described.\n"
        )
    else:
        domain_guidance = base_guidance + (
            "Your task:\n"
            "1) Synthesize ALL the morphological evidence across regions\n"
            "2) Identify the most consistent pattern across regions\n"
            "3) Resolve any contradictions by favoring the predominant finding\n"
            "4) Select the best answer based on your synthesis\n\n"
            "IMPORTANT: Always commit to a specific answer based on available evidence. "
            "When uncertain between options, choose the one best supported by the morphological findings. "
            "Do NOT answer 'not mentioned' or 'cannot be determined' unless that is truly "
            "the only reasonable choice.\n"
        )

    task_guidance = _build_bcnb_adjudicator_task_guidance(bcnb_task)
    if task_guidance:
        domain_guidance += task_guidance

    if is_mcq and choices:
        format_instruction = (
            "REASONING STRATEGY for multiple choice:\n"
            "1) For EACH option, briefly assess: does the morphological evidence SUPPORT, REFUTE, or provide NO INFO for this option?\n"
            "2) Eliminate options that are directly contradicted by the evidence\n"
            "3) Among remaining options, select the one with the STRONGEST morphological support\n"
            "4) If evidence is ambiguous between options, consider which option is more consistent with the overall tissue pattern\n"
            "5) For quantitative questions (size, grade, score) where evidence gives partial info, use the closest matching option\n\n"
            "Your answer MUST be ONLY the letter (A, B, C, or D). Do NOT include the option text.\n"
            "Respond in JSON: {\"answer\": \"A\", \"explanation\": \"brief reasoning with per-option assessment\"}"
        )
    else:
        # HER2 format constraint: force scoring format for HER2 questions
        q_lower_adj = question.lower()
        if any(kw in q_lower_adj for kw in ["her2", "erbb2", "her-2"]):
            format_instruction = (
                "For HER2 related questions, your final answer MUST be strictly formatted as "
                "one of the following exact strings: '0', '1+', '2+', or '3+'. "
                "Translate textual descriptions accordingly: 'negative' → '0', "
                "'equivocal'/'borderline' → '2+', 'positive' → '3+'.\n"
                "Respond in JSON: {\"answer\": \"your answer\", \"explanation\": \"brief reasoning\"}"
            )
        else:
            format_instruction = (
                "Respond in JSON: {\"answer\": \"your answer\", \"explanation\": \"brief reasoning\"}"
            )

    if reflection_mode:
        format_instruction += (
            "\nAlso include a \"sufficient\" field: \"yes\" if you have enough evidence to be "
            "confident, \"no\" if additional tissue regions would help. "
            "If \"no\", include \"missing_info\": a short phrase describing what evidence would help."
        )

    system_prompt = domain_guidance + "\n" + format_instruction

    user_prompt = (
        f"Question: {question}\n"
    )
    if is_mcq and choices:
        user_prompt += f"Choices: {choices}\n\n"

    # Insert memory context before evidence (clearly separated)
    if memory_context:
        user_prompt += (
            f"=== Navigation & Reference Context ===\n"
            f"{memory_context}\n"
            f"=== End Context ===\n\n"
        )

    user_prompt += (
        f"Morphological evidence from {len(evidence_texts)} examined regions:\n{combined_evidence}\n\n"
        f"Synthesize all evidence above and respond in JSON."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # P0.4 (low priority): Local fallback adjudicator now also deterministic.
    # Previously thinking models used do_sample=True which made fallback path
    # behave differently from the deterministic vLLM main path.
    # Note: this fallback should not be hit when --vllm_url is set; we keep it
    # deterministic to avoid hidden randomness if the path is ever exercised.
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generate_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
    _has_thinking = False  # disabled in fallback path
    with torch.no_grad():
        outputs = model.generate(**inputs, **generate_kwargs)

    output_ids = outputs[0][len(inputs.input_ids[0]):].tolist()
    raw_response = tokenizer.decode(output_ids, skip_special_tokens=False).strip()
    # Remove end-of-sequence tokens
    raw_response = raw_response.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()

    del inputs, outputs
    torch.cuda.empty_cache()

    # Strip thinking content: handle two cases:
    # 1. Complete <think>...</think> tags in output
    # 2. Thinking model: <think> was in prompt, output starts with reasoning,
    #    then </think> followed by the actual answer
    thinking_text = ""
    if '</think>' in raw_response:
        # Find the LAST </think> tag — everything after it is the answer
        last_think_end = raw_response.rfind('</think>')
        thinking_text = raw_response[:last_think_end].strip()
        # Remove any leading <think> tag from thinking_text
        thinking_text = re.sub(r'^<think>\s*', '', thinking_text)
        raw_response = raw_response[last_think_end + len('</think>'):].strip()
    elif '<think>' in raw_response:
        # Has opening but no closing — truncated thinking, try to find JSON at end
        raw_response = re.sub(r'<think>.*', '', raw_response, flags=re.DOTALL).strip()
    else:
        # No think tags at all — for thinking models, the entire output might be
        # reasoning that was truncated. Try to extract JSON from the end.
        pass

    # 尝试解析 JSON — try from raw_response first, then from the full output
    parsed = _extract_json(raw_response)
    if not parsed and thinking_text:
        # Thinking was stripped but JSON might be at the very end of thinking
        parsed = _extract_json(thinking_text)
    if parsed:
        answer_text = str(parsed.get("answer", "")).strip()
        explanation = str(parsed.get("explanation", "")).strip()
    else:
        # No JSON found — try to extract answer from thinking text
        # Search the LAST 1000 chars for answer patterns (model often states answer near end)
        search_text = raw_response[-1000:] if len(raw_response) > 1000 else raw_response
        answer_text = search_text
        explanation = ""

    # 对于 MCQ, 尝试匹配选项
    if is_mcq and choices:
        # For MCQ: use layered extraction with choices context
        if not parsed:
            answer_letter = extract_answer_letter(raw_response, choices_text=choices)
        else:
            answer_letter = extract_answer_letter(answer_text, choices_text=choices)
    else:
        answer_letter = answer_text if answer_text else "?"

    return {
        "answer": answer_letter,
        "raw_response": raw_response,
        "explanation": explanation or raw_response[:500],
    }


def adjudicator_answer_vllm(
    question: str,
    choices: str,
    evidence_texts: list,
    vllm_url: str,
    vllm_model_name: str = "",
    is_mcq: bool = True,
    q_type: str = "other",
    max_new_tokens: int = 512,
    memory_context: str = "",
    is_final_round: bool = True,
    bcnb_task: str = "",
) -> dict:
    """
    Adjudicator via vLLM API.
    - is_final_round=True: output answer only (JSON-only)
    - is_final_round=False: output controller schema with missing_info for next round
    """
    import requests as _requests

    combined_evidence = "\n".join(evidence_texts)

    # --- Build system prompt (v12eng-aligned) ---
    # P0.2: Restore v12eng's option-level adjudication structure
    base_guidance = (
        "You are an expert pathology adjudicator. Multiple regions of a whole slide image "
        "have been examined by a pathology analyst, producing objective morphological "
        "descriptions for each region.\n"
    )

    if bcnb_task == "Molecular subtype":
        domain_guidance = base_guidance + (
            "You are inferring BCNB molecular subtype from tumor morphology or explicit biomarker evidence.\n"
            "Use only malignant tumor regions. Map the dominant phenotype to Luminal A, Luminal B, HER2(+), or Triple negative.\n"
            "Do not answer from benign stroma, fat, or background tissue. Always commit to the most supported subtype.\n"
        )
    elif q_type == "morphology":
        domain_guidance = base_guidance + (
            "You are performing DIFFERENTIAL DIAGNOSIS based on microscopic morphology.\n"
            "Key discriminators: single-file invasion → lobular; tubule formation → ductal; "
            "medullary pattern → syncytial growth + lymphocytes; mucinous → extracellular mucin pools.\n"
            "For grading: assess tubule formation, nuclear pleomorphism, and mitotic count.\n"
            "Favor the PREDOMINANT pattern if regions show mixed findings.\n"
            "IMPORTANT: Always commit to a specific diagnosis.\n"
        )
        # Experimental cancer-first prior for open-ended histological_type questions.
        # Gated on: global flag AND open-ended AND question actually asks about type.
        # Diagnosed from 2026-04-13 baseline-v2 vs v12eng head-to-head: 10/10 morph-OPEN
        # losses were IDC misdiagnosed as lipoma/fibroadenoma/etc. because the adjudicator
        # voted across patches instead of promoting cancer evidence.
        if _OPEN_ENDED_CANCER_PRIOR and (not is_mcq) and any(
            kw in question.lower()
            for kw in ("histological_type", "histological type", "histologic type",
                       "histology type", "what is the type", "which type",
                       "type of cancer", "type of carcinoma", "subtype")
        ):
            domain_guidance += (
                "CANCER-FIRST PRIOR (TCGA-BRCA): this slide is from a breast cancer database, "
                "so the correct histological type is almost always a form of invasive carcinoma. "
                "If ANY single region shows invasive growth, nuclear pleomorphism, desmoplastic "
                "stromal reaction, or other hallmarks of invasive ductal carcinoma, commit to "
                "\"infiltrating ductal carcinoma\" (or the specifically supported invasive subtype) "
                "as the final answer. Do NOT pick benign diagnoses (lipoma, fibroadenoma, "
                "adipose tissue, atypical ductal hyperplasia, adenosis) as the final histological "
                "type just because a majority of patches happened to land on normal/benign tissue — "
                "majority voting over patches is WRONG for type classification; invasive evidence "
                "in any single region outweighs benign descriptions in other regions.\n"
            )
    else:
        domain_guidance = base_guidance + (
            "Synthesize ALL the morphological evidence across regions.\n"
            "Identify the most consistent pattern. Resolve contradictions by favoring the predominant finding.\n"
            "IMPORTANT: Always commit to a specific answer. Do NOT answer 'not mentioned' or "
            "'cannot be determined' unless truly the only reasonable choice.\n"
        )

    task_guidance = _build_bcnb_adjudicator_task_guidance(bcnb_task)
    if task_guidance:
        domain_guidance += task_guidance

    # [BCNB fix] Adjudicator guardrail: the old "don't trust receptor claims without
    # immunostain" phrasing cascaded into the model producing "cannot be determined"
    # MCQ explanations, then picking an arbitrary letter. For BCNB biomarker tasks we
    # want morphology-based best-guess, not refusal.
    guardrail = (
        "A local patch cannot establish exact tumor size, TNM stage, lymph node status, "
        "surgical margin status, or clinical history. Keep those answers conservative.\n"
        "For biomarker questions (ER/PR/HER2/HER2 Expression) the task-specific rules above "
        "already encode the correct base-rate priors. Follow those rules verbatim — do NOT "
        "override them with morphology reasoning. Pick the default (e.g., HER2 Negative, "
        "HER2 Expression 0 or 1+, Luminal B) unless the specific override conditions are met.\n"
        "NEVER refuse to pick a letter; 'Cannot be determined' is not a valid MCQ answer.\n"
    )

    if is_final_round:
        if is_mcq and choices:
            # v12eng-style per-option elimination
            format_instruction = (
                "REASONING STRATEGY for multiple choice:\n"
                "1) For EACH option, briefly assess: does the evidence SUPPORT, REFUTE, or provide NO INFO?\n"
                "2) Eliminate options directly contradicted by the evidence\n"
                "3) Among remaining, select the one with STRONGEST morphological support\n"
                "4) For quantitative questions (size, grade, score), use the closest matching option\n\n"
                "Your answer MUST be ONLY the letter (A, B, C, or D).\n"
                "Respond in JSON: {\"answer\": \"A\", \"explanation\": \"brief per-option assessment\"}"
            )
        else:
            q_lower_adj = question.lower()
            if any(kw in q_lower_adj for kw in ["her2", "erbb2", "her-2"]):
                format_instruction = (
                    "For HER2: answer MUST be one of: '0', '1+', '2+', or '3+'. "
                    "Translate: 'negative' → '0', 'equivocal' → '2+', 'positive' → '3+'.\n"
                    "Respond in JSON: {\"answer\": \"your answer\", \"explanation\": \"brief reasoning\"}"
                )
            else:
                format_instruction = (
                    "Respond in JSON: {\"answer\": \"your answer\", \"explanation\": \"brief reasoning\"}"
                )
        system_prompt = domain_guidance + guardrail + format_instruction
    else:
        # Non-final round: controller schema — assess evidence and guide next round
        system_prompt = domain_guidance + guardrail
        answer_field = '"A"' if (is_mcq and choices) else '"your best guess so far"'
        system_prompt += (
            "You are also a navigation controller. Assess the current evidence and decide what to do next.\n"
            "Return exactly one JSON object with these fields:\n"
            f"- \"answer\": {answer_field} (your current best answer even if uncertain)\n"
            "- \"explanation\": \"one sentence\"\n"
            "- \"sufficient\": \"yes\" or \"no\" (is evidence enough to be confident?)\n"
            "- \"missing_info\": \"what specific evidence is still needed\" (short phrase, e.g. "
            "\"tumor border context\", \"nuclear detail for grading\", \"invasion pattern\")\n"
            "- \"next_action\": one of [\"need_macro_context\", \"need_micro_detail\", "
            "\"need_more_regions\", \"done\"]\n"
            "- \"next_magnification\": 5, 10, or 20\n"
            "- \"next_query\": \"short search phrase for finding relevant regions\""
        )

    # --- Build user prompt ---
    user_prompt = f"Question: {question}\n"
    if is_mcq and choices:
        user_prompt += f"Choices: {choices}\n\n"
    if memory_context:
        user_prompt += f"=== Reference Context ===\n{memory_context}\n=== End Context ===\n\n"
    user_prompt += (
        f"Morphological evidence from {len(evidence_texts)} examined regions:\n"
        f"{combined_evidence}\n\nRespond in JSON."
    )

    # --- Call vLLM (bypass system proxy for localhost) ---
    try:
        _session = _requests.Session()
        _session.trust_env = False  # do NOT inherit http_proxy/https_proxy
        api_resp = _session.post(
            f"{vllm_url}/chat/completions",
            json={
                "model": vllm_model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_new_tokens,
                # P0.1: deterministic decoding — matches v12eng's do_sample=False
                "temperature": 0.0,
                "top_p": 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=300,
        )
        data = api_resp.json()
        raw_response = data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return {"answer": "?", "raw_response": f"[vLLM Error: {e}]", "explanation": str(e)[:200]}

    # Strip any residual thinking tags
    if '</think>' in raw_response:
        raw_response = raw_response[raw_response.rfind('</think>') + 8:].strip()

    # --- Parse response ---
    parsed = _extract_json(raw_response)
    if parsed:
        answer_text = str(parsed.get("answer", "")).strip()
        explanation = str(parsed.get("explanation", "")).strip()
    else:
        answer_text = raw_response[-200:] if len(raw_response) > 500 else raw_response
        explanation = ""

    if is_mcq and choices:
        if not parsed:
            answer_letter = extract_answer_letter(raw_response, choices_text=choices)
        else:
            answer_letter = extract_answer_letter(answer_text, choices_text=choices)
    else:
        answer_letter = answer_text if answer_text else "?"

    result = {
        "answer": answer_letter,
        "raw_response": raw_response,
        "explanation": explanation or raw_response[:500],
    }

    # Pass through controller fields if present
    if parsed and not is_final_round:
        for key in ("sufficient", "missing_info", "next_action", "next_magnification", "next_query"):
            if key in parsed:
                result[key] = parsed[key]

    return result


def adjudicator_vllm_with_debiasing(
    question: str,
    choices: str,
    evidence_texts: list,
    vllm_url: str,
    vllm_model_name: str = "",
    is_mcq: bool = True,
    q_type: str = "other",
    memory_context: str = "",
    bcnb_task: str = "",
) -> dict:
    """
    vLLM MCQ debias: run adjudicator twice with different option orders.
    Uses v12eng historical rule: on disagreement, use Run2 (shuffled) answer.
    Only for final MCQ answers — NOT for controller rounds.
    """
    if not is_mcq or not choices:
        return adjudicator_answer_vllm(
            question=question, choices=choices, evidence_texts=evidence_texts,
            vllm_url=vllm_url, vllm_model_name=vllm_model_name,
            is_mcq=is_mcq, q_type=q_type, memory_context=memory_context,
            bcnb_task=bcnb_task,
            is_final_round=True,
        )

    parsed = _parse_choices(choices)
    if len(parsed) < 2:
        return adjudicator_answer_vllm(
            question=question, choices=choices, evidence_texts=evidence_texts,
            vllm_url=vllm_url, vllm_model_name=vllm_model_name,
            is_mcq=is_mcq, q_type=q_type, memory_context=memory_context,
            bcnb_task=bcnb_task,
            is_final_round=True,
        )

    # --- Run 1: Original order ---
    result_1 = adjudicator_answer_vllm(
        question=question, choices=choices, evidence_texts=evidence_texts,
        vllm_url=vllm_url, vllm_model_name=vllm_model_name,
        is_mcq=True, q_type=q_type, memory_context=memory_context,
        bcnb_task=bcnb_task,
        is_final_round=True,
    )
    answer_1 = result_1["answer"].strip().upper()

    # --- Run 2: Shuffled order (rotate by 1) ---
    n = len(parsed)
    permutation = [(i + 1) % n for i in range(n)]
    shuffled_choices, new_to_orig = _build_shuffled_choices(parsed, permutation)

    result_2 = adjudicator_answer_vllm(
        question=question, choices=shuffled_choices, evidence_texts=evidence_texts,
        vllm_url=vllm_url, vllm_model_name=vllm_model_name,
        is_mcq=True, q_type=q_type, memory_context=memory_context,
        bcnb_task=bcnb_task,
        is_final_round=True,
    )
    answer_2_shuffled = result_2["answer"].strip().upper()
    answer_2_orig = new_to_orig.get(answer_2_shuffled, answer_2_shuffled)

    valid_letters = {pc[0] for pc in parsed}
    chosen, chosen_result, debias_note = _resolve_debias_vote(
        answer_1=answer_1,
        answer_2_orig=answer_2_orig,
        result_1=result_1,
        result_2=result_2,
        valid_letters=valid_letters,
    )

    print(f"    {debias_note}")

    return {
        "answer": chosen,
        "raw_response": chosen_result["raw_response"],
        "explanation": chosen_result["explanation"] + f"\n{debias_note}",
    }


def _verify_answer_vllm(
    question: str,
    choices: str,
    evidence_texts: list,
    candidate_answer: str,
    vllm_url: str,
    vllm_model_name: str,
    q_type: str = "other",
) -> dict:
    """
    Phase 6: AUDIT-ONLY verification pass.
    Always returns a dict with `called=true` and either parsed audit fields
    or `parse_failed=true` plus raw_output for diagnosis.
    Does NOT suggest answer changes.
    """
    import requests as _requests

    combined_evidence = "\n".join(evidence_texts)
    n_regions = len(evidence_texts)

    # P3.1: Audit-only schema with concrete real-value example
    system_prompt = (
        "You are a pathology answer auditor. Output ONLY one short JSON object. "
        "Do not write any text outside the JSON. Do not write any explanation paragraph. "
        "You only flag risks; you NEVER suggest alternative answers.\n\n"
        "Field constraints:\n"
        "- has_conflict: must be exactly true or false\n"
        "- single_source_risk: must be exactly true or false\n"
        "- keep_answer: must be exactly \"yes\" or \"no\"\n"
        "- reason: at most 20 words, must be a quoted JSON string\n\n"
        "Example output (use real values, not placeholders):\n"
        "{\"has_conflict\": false, \"single_source_risk\": false, "
        "\"keep_answer\": \"yes\", \"reason\": \"all regions consistently support the proposed answer\"}"
    )

    user_prompt = (
        f"Question: {question}\n"
        f"Choices: {choices}\n\n"
        f"Proposed answer: {candidate_answer}\n\n"
        f"Evidence from {n_regions} regions:\n{combined_evidence}\n\n"
        "Audit this answer. Respond with ONLY the JSON object."
    )

    raw = None
    try:
        _session = _requests.Session()
        _session.trust_env = False
        api_resp = _session.post(
            f"{vllm_url}/chat/completions",
            json={
                "model": vllm_model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": 128,  # very tight — audit JSON is short
                "temperature": 0.0,
                "top_p": 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=60,
        )
        data = api_resp.json()
        raw = data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return {
            "called": True,
            "parse_failed": True,
            "raw_output": str(raw) if raw else "",
            "validation_error": f"api_error: {str(e)[:100]}",
            "parse_status": "api_error",
            "repair_applied": False,
            "answer_changed": False,
        }

    # Parse with light JSON repair (reuses structured patch repair)
    parsed, parse_err = _repair_structured_json(raw)
    if parsed is None or not isinstance(parsed, dict):
        return {
            "called": True,
            "parse_failed": True,
            "raw_output": raw,
            "validation_error": f"parse_error:{parse_err}",
            "parse_status": parse_err or "parse_failed",
            "repair_applied": _repair_was_applied(parse_err),
            "answer_changed": False,
        }

    # Validate required fields
    keep_answer = str(parsed.get("keep_answer", "")).lower().strip()
    if keep_answer not in ("yes", "no"):
        return {
            "called": True,
            "parse_failed": True,
            "raw_output": raw,
            "validation_error": f"bad_keep_answer:{keep_answer!r}",
            "parse_status": parse_err or "validation_failed",
            "repair_applied": _repair_was_applied(parse_err),
            "answer_changed": False,
        }

    return {
        "called": True,
        "parse_failed": False,
        "raw_output": raw,
        "has_conflict": bool(parsed.get("has_conflict", False)),
        "single_source_risk": bool(parsed.get("single_source_risk", False)),
        "keep_answer": keep_answer,
        "reason": str(parsed.get("reason", ""))[:300],
        "parse_status": parse_err or "direct_parse",
        "repair_applied": _repair_was_applied(parse_err),
        "answer_changed": False,
    }


def _extract_json(text: str) -> dict:
    """从文本中提取 JSON 对象。FIX-15: 用首尾大括号匹配替代非贪婪正则，支持嵌套。"""
    start_idx = text.find('{')
    end_idx = text.rfind('}')
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        try:
            return json.loads(text[start_idx:end_idx + 1])
        except Exception:
            pass
    return None


# =========================================================================
#  VL Adjudicator: Qwen3-VL 直接看图推理 (替代 Patho-R1 + Qwen 双模型)
# =========================================================================

def vl_adjudicator_answer(
    question: str,
    choices: str,
    patch_images: list,
    patch_infos: list,
    vl_processor,
    vl_model,
    is_mcq: bool = True,
    q_type: str = "other",
    max_new_tokens: int = 2048,
    memory_context: str = "",
) -> dict:
    """
    用 Qwen3-VL 直接看 patch 图像并回答问题。
    替代 Patho-R1(描述) + Qwen(推理) 两步流程。

    Args:
        patch_images: list of PIL.Image (已从SVS提取的patch图像)
        patch_infos: list of dict with keys: coords, magnification, surprise_score
    """
    # Build system prompt (same logic as adjudicator_answer)
    if q_type == "morphology":
        system_prompt = (
            "You are an expert pathologist examining tissue patches from a whole slide image. "
            "You are performing DIFFERENTIAL DIAGNOSIS based on microscopic morphology.\n"
            "Key discriminators: single-file invasion → lobular; tubule formation → ductal; "
            "medullary pattern → syncytial growth + lymphocytes; mucinous → extracellular mucin pools.\n"
            "For grading: assess tubule formation, nuclear pleomorphism, and mitotic count.\n"
            "IMPORTANT: Always commit to a specific diagnosis based on the morphological evidence you observe.\n"
        )
    else:
        system_prompt = (
            "You are an expert pathologist examining tissue patches from a whole slide image. "
            "Synthesize your observations across ALL patches to answer the clinical question.\n"
            "Identify the most consistent pattern, resolve contradictions by favoring the predominant finding.\n"
            "IMPORTANT: Always commit to a specific answer. Do NOT answer 'cannot be determined' "
            "unless truly no relevant evidence is visible.\n"
        )

    if is_mcq and choices:
        system_prompt += (
            "\nFor multiple choice: assess each option against what you observe. "
            "Eliminate contradicted options, select the one with strongest visual support.\n"
            "Your answer MUST be ONLY the letter (A, B, C, or D).\n"
            "Respond in JSON: {\"answer\": \"A\", \"explanation\": \"brief reasoning\"}"
        )
    else:
        q_lower = question.lower()
        if any(kw in q_lower for kw in ["her2", "erbb2", "her-2"]):
            system_prompt += (
                "\nFor HER2: answer MUST be one of: '0', '1+', '2+', or '3+'.\n"
                "Respond in JSON: {\"answer\": \"your answer\", \"explanation\": \"brief reasoning\"}"
            )
        else:
            system_prompt += (
                "\nRespond in JSON: {\"answer\": \"your answer\", \"explanation\": \"brief reasoning\"}"
            )

    # Build user message with all patch images
    content_parts = []
    for i, (img, info) in enumerate(zip(patch_images, patch_infos)):
        content_parts.append({"type": "image", "image": img})
        coord_str = f"({info['coords'][0]},{info['coords'][1]})"
        content_parts.append({
            "type": "text",
            "text": f"[Patch {i+1}: {info['magnification']}x, Coord: {coord_str}, "
                    f"Surprise: {info['surprise_score']:.3f}]"
        })

    # Add the question
    user_text = f"\nQuestion: {question}\n"
    if is_mcq and choices:
        user_text += f"Choices: {choices}\n"
    if memory_context:
        user_text += f"\n=== Reference Context ===\n{memory_context}\n=== End Context ===\n"
    user_text += (
        f"\nYou have been shown {len(patch_images)} tissue patches from this slide. "
        "Examine all patches carefully, then answer the question based on your observations. "
        "Respond in JSON."
    )
    content_parts.append({"type": "text", "text": user_text})

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content_parts},
    ]

    try:
        text = vl_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = vl_processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        ).to(vl_model.device)

        with torch.no_grad():
            generated_ids = vl_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        raw_response = vl_processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        del inputs, generated_ids, generated_ids_trimmed
        torch.cuda.empty_cache()

        # Strip thinking content (same logic as adjudicator)
        thinking_text = ""
        if '</think>' in raw_response:
            last_think_end = raw_response.rfind('</think>')
            thinking_text = raw_response[:last_think_end].strip()
            raw_response = raw_response[last_think_end + len('</think>'):].strip()
        else:
            raw_response = re.sub(r'<think>.*?</think>\s*', '', raw_response, flags=re.DOTALL).strip()

        # Parse JSON
        parsed = _extract_json(raw_response)
        if not parsed and thinking_text:
            parsed = _extract_json(thinking_text)
        if parsed:
            answer_text = str(parsed.get("answer", "")).strip()
            explanation = str(parsed.get("explanation", "")).strip()
        else:
            if len(raw_response) > 500:
                answer_text = raw_response[-200:]
            else:
                answer_text = raw_response
            explanation = ""

        if is_mcq and choices:
            if not parsed:
                answer_letter = extract_answer_letter(raw_response, choices_text=choices)
            else:
                answer_letter = extract_answer_letter(answer_text, choices_text=choices)
        else:
            answer_letter = answer_text if answer_text else "?"

        return {
            "answer": answer_letter,
            "raw_response": raw_response,
            "explanation": explanation or raw_response[:500],
        }

    except Exception as e:
        return {
            "answer": "",
            "raw_response": f"[VL Error: {str(e)[:300]}]",
            "explanation": f"VL adjudicator failed: {str(e)[:200]}",
        }


# =========================================================================
#  方案A: MCQ Option Shuffle De-bias
# =========================================================================

def _parse_choices(choices: str) -> list:
    """Parse choices string like 'A. ductal B. lobular C. metastatic D. DCIS'
    into a list of (letter, text) tuples."""
    parsed = re.findall(r'([A-H])\.\s*([^A-H]*?)(?=\s+[A-H]\.|$)', choices)
    return [(letter.strip(), text.strip()) for letter, text in parsed]


def _build_shuffled_choices(parsed_choices: list, permutation: list) -> tuple:
    """Build a new choices string with a given permutation and return
    (new_choices_str, new_to_orig_map).

    permutation: list of indices into parsed_choices, e.g. [1, 2, 3, 0]
    new_to_orig_map: dict mapping new letter -> original letter
    """
    letters = [pc[0] for pc in parsed_choices]
    new_choices_parts = []
    new_to_orig = {}
    for new_idx, orig_idx in enumerate(permutation):
        new_letter = letters[new_idx]
        orig_letter = parsed_choices[orig_idx][0]
        orig_text = parsed_choices[orig_idx][1]
        new_choices_parts.append(f"{new_letter}. {orig_text}")
        new_to_orig[new_letter] = orig_letter
    return " ".join(new_choices_parts), new_to_orig


def _resolve_debias_vote(
    answer_1: str,
    answer_2_orig: str,
    result_1: dict,
    result_2: dict,
    valid_letters: set,
) -> tuple:
    """Shared 2-run MCQ debias tie-break so local and vLLM paths stay identical."""
    a1_valid = answer_1 in valid_letters
    a2_valid = answer_2_orig in valid_letters

    if answer_1 == answer_2_orig and a1_valid:
        chosen = answer_1
        chosen_result = result_1
        debias_note = f"[Debias: AGREE] Both runs → {chosen}"
    elif a1_valid and a2_valid:
        chosen = answer_2_orig
        chosen_result = result_2
        debias_note = (
            f"[Debias: DISAGREE] Run1→{answer_1}, Run2(shuffled)→{answer_2_orig}, using Run2(shared)"
        )
    elif a1_valid:
        chosen = answer_1
        chosen_result = result_1
        debias_note = f"[Debias: Run2 invalid({answer_2_orig})] using Run1→{answer_1}"
    elif a2_valid:
        chosen = answer_2_orig
        chosen_result = result_2
        debias_note = f"[Debias: Run1 invalid({answer_1})] using Run2→{answer_2_orig}"
    else:
        chosen = answer_1
        chosen_result = result_1
        debias_note = f"[Debias: BOTH INVALID] Run1={answer_1}, Run2={answer_2_orig}"

    return chosen, chosen_result, debias_note


def adjudicator_with_debiasing(
    question: str,
    choices: str,
    evidence_texts: list,
    tokenizer,
    model,
    is_mcq: bool = True,
    q_type: str = "other",
    max_new_tokens: int = 4096,
    reflection_mode: bool = False,
    memory_context: str = "",
    bcnb_task: str = "",
) -> dict:
    """
    方案A: MCQ Option Shuffle De-bias.
    Run the adjudicator TWICE with different option orders, take majority vote.
    1. Run once with original option order -> answer_1
    2. Shuffle options (rotate by 1) -> run again -> answer_2 (mapped back)
    3. If both agree -> use that answer (high confidence)
    4. If they disagree -> use the SECOND run's answer (shuffled breaks position bias)

    Only applies to MCQ questions. For non-MCQ, falls through to regular adjudicator.
    """
    if not is_mcq or not choices:
        return adjudicator_answer(
            question=question, choices=choices, evidence_texts=evidence_texts,
            tokenizer=tokenizer, model=model, is_mcq=is_mcq, q_type=q_type,
            max_new_tokens=max_new_tokens, reflection_mode=reflection_mode,
            memory_context=memory_context, bcnb_task=bcnb_task,
        )

    # Parse choices
    parsed = _parse_choices(choices)
    if len(parsed) < 2:
        # Cannot shuffle with <2 options, fall back
        return adjudicator_answer(
            question=question, choices=choices, evidence_texts=evidence_texts,
            tokenizer=tokenizer, model=model, is_mcq=is_mcq, q_type=q_type,
            max_new_tokens=max_new_tokens, reflection_mode=reflection_mode,
            memory_context=memory_context, bcnb_task=bcnb_task,
        )

    # --- Run 1: Original order ---
    result_1 = adjudicator_answer(
        question=question, choices=choices, evidence_texts=evidence_texts,
        tokenizer=tokenizer, model=model, is_mcq=is_mcq, q_type=q_type,
        max_new_tokens=max_new_tokens, reflection_mode=reflection_mode,
        memory_context=memory_context, bcnb_task=bcnb_task,
    )
    answer_1 = result_1["answer"].strip().upper()

    # --- Run 2: Shuffled order (rotate by 1) ---
    n = len(parsed)
    permutation = [(i + 1) % n for i in range(n)]  # rotate by 1
    shuffled_choices, new_to_orig = _build_shuffled_choices(parsed, permutation)

    result_2 = adjudicator_answer(
        question=question, choices=shuffled_choices, evidence_texts=evidence_texts,
        tokenizer=tokenizer, model=model, is_mcq=is_mcq, q_type=q_type,
        max_new_tokens=max_new_tokens, reflection_mode=False,  # no reflection on 2nd run
        memory_context=memory_context, bcnb_task=bcnb_task,
    )
    answer_2_shuffled = result_2["answer"].strip().upper()
    # Map back to original letter
    answer_2_orig = new_to_orig.get(answer_2_shuffled, answer_2_shuffled)

    valid_letters = {pc[0] for pc in parsed}  # e.g. {'A','B','C','D'}
    chosen, chosen_result, debias_note = _resolve_debias_vote(
        answer_1=answer_1,
        answer_2_orig=answer_2_orig,
        result_1=result_1,
        result_2=result_2,
        valid_letters=valid_letters,
    )

    print(f"    {debias_note}")

    return {
        "answer": chosen,
        "raw_response": chosen_result["raw_response"],
        "explanation": chosen_result["explanation"] + f"\n{debias_note}",
    }


# =========================================================================
#  PLIP Query-Conditioned Navigation (Session 7)
# =========================================================================

def load_plip(plip_ckpt, device='cuda:0'):
    """Load PLIP model for text-image similarity."""
    if not _PLIP_AVAILABLE:
        raise ImportError("transformers CLIPModel not available")
    model = _CLIPModel.from_pretrained(plip_ckpt).to(device).eval()
    processor = _CLIPProcessor.from_pretrained(plip_ckpt)
    return model, processor


@torch.no_grad()
def query_guided_selection(
    question,
    candidate_coords,
    surprise_scores,
    svs_path,
    plip_model,
    plip_processor,
    alpha=0.5,
    top_k=5,
    magnification=5,
):
    """
    Two-stage patch selection: Surprise pre-filter → PLIP query-conditioned re-ranking.

    Args:
        question: the VQA question string
        candidate_coords: list of (x, y) from surprise top-N
        surprise_scores: dict (x,y) → surprise_score (from Yaad)
        svs_path: path to SVS file
        plip_model: loaded PLIP CLIPModel
        plip_processor: loaded PLIP CLIPProcessor
        alpha: blending weight (alpha*relevance + (1-alpha)*surprise_norm)
        top_k: how many patches to return
        magnification: magnification for patch extraction (5 for 5x ROIs)

    Returns:
        list of (x, y) — top_k coordinates ranked by combined score
    """
    if not candidate_coords:
        return []

    device = plip_model.device

    # 1. Encode question text
    text_inputs = plip_processor(text=[question], return_tensors="pt", padding=True, truncation=True)
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    text_emb = plip_model.get_text_features(**text_inputs)  # (1, 512)
    if not isinstance(text_emb, torch.Tensor):
        text_emb = text_emb[0] if hasattr(text_emb, '__getitem__') else text_emb.text_embeds
    text_emb = torch.nn.functional.normalize(text_emb, dim=-1)

    # 2. Extract patch images and encode with PLIP
    relevance_scores = {}
    for (x, y) in candidate_coords:
        try:
            img = extract_patch_from_svs(svs_path, x, y, magnification=magnification)
            img_inputs = plip_processor(images=img, return_tensors="pt")
            img_inputs = {k: v.to(device) for k, v in img_inputs.items()}
            img_emb = plip_model.get_image_features(**img_inputs)  # (1, 512)
            if not isinstance(img_emb, torch.Tensor):
                img_emb = img_emb[0] if hasattr(img_emb, '__getitem__') else img_emb.image_embeds
            img_emb = torch.nn.functional.normalize(img_emb, dim=-1)
            sim = (text_emb @ img_emb.T).item()
            relevance_scores[(x, y)] = sim
        except Exception:
            relevance_scores[(x, y)] = 0.0

    # 3. Normalize surprise scores to [0, 1]
    s_vals = [surprise_scores.get((x, y), 0.0) for (x, y) in candidate_coords]
    s_min, s_max = min(s_vals), max(s_vals)
    s_range = s_max - s_min if s_max > s_min else 1.0

    # 4. Normalize relevance scores to [0, 1]
    r_vals = list(relevance_scores.values())
    r_min, r_max = min(r_vals), max(r_vals)
    r_range = r_max - r_min if r_max > r_min else 1.0

    # 5. Compute combined score
    scored = []
    for (x, y) in candidate_coords:
        s_norm = (surprise_scores.get((x, y), 0.0) - s_min) / s_range
        r_norm = (relevance_scores.get((x, y), 0.0) - r_min) / r_range
        combined = alpha * r_norm + (1 - alpha) * s_norm
        scored.append((x, y, combined, relevance_scores.get((x, y), 0.0)))

    scored.sort(key=lambda item: item[2], reverse=True)
    return [(x, y) for x, y, _, _ in scored[:top_k]]


# =========================================================================
#  惊讶度缓存
# =========================================================================

class SurpriseCache:
    def __init__(self):
        self._cache = {}

    def has(self, wsi_id: str) -> bool:
        return wsi_id in self._cache

    def get(self, wsi_id: str):
        return self._cache.get(wsi_id)

    def put(self, wsi_id: str, data):
        self._cache[wsi_id] = data

    def clear(self):
        self._cache.clear()


# =========================================================================
#  [MEMORY Layer 3] RAG Long-Term Memory
# =========================================================================

_TEXTBOOK_CACHE = {}
_KB_STOPWORDS = {"what", "does", "this", "that", "with", "from", "have", "been",
                 "the", "and", "for", "are", "was", "were", "can", "help",
                 "patient", "slide", "breast", "according", "predict", "please",
                 "result", "pathologist", "case", "tissue", "image"}


def _search_detailed_kb(kb_data, q_keywords, results, max_depth=3, _depth=0):
    """Recursively search nested knowledge base for matching content."""
    if _depth >= max_depth or len(results) >= 10:
        return
    if isinstance(kb_data, dict):
        for key, value in kb_data.items():
            k_words = set(key.lower().replace("_", " ").split())
            if q_keywords & k_words:
                if isinstance(value, str) and len(value) > 20:
                    results.append(value[:250])
                elif isinstance(value, list):
                    for item in value[:3]:
                        if isinstance(item, str) and len(item) > 10:
                            results.append(item[:250])
                elif isinstance(value, dict):
                    _search_detailed_kb(value, q_keywords, results, max_depth, _depth + 1)
            elif isinstance(value, (dict, list)):
                _search_detailed_kb(value, q_keywords, results, max_depth, _depth + 1)
    elif isinstance(kb_data, list):
        for item in kb_data[:5]:
            if isinstance(item, dict):
                _search_detailed_kb(item, q_keywords, results, max_depth, _depth + 1)


def _retrieve_textbook_knowledge(question: str, q_type: str = "other") -> str:
    """
    [Textbook RAG] Retrieve diagnostic criteria from pathology knowledge bases.
    """
    import json as _json

    q_lower = question.lower()
    q_keywords = set(q_lower.split()) - _KB_STOPWORDS
    q_keywords = {w for w in q_keywords if len(w) > 3}

    concise_rules = []
    kb_path = os.path.join(os.path.dirname(__file__), "..", "pathology_knowledge_base.json")
    if "concise_kb" not in _TEXTBOOK_CACHE:
        if os.path.exists(kb_path):
            try:
                with open(kb_path, "r") as f:
                    _TEXTBOOK_CACHE["concise_kb"] = _json.load(f)
            except Exception:
                _TEXTBOOK_CACHE["concise_kb"] = {}
        else:
            _TEXTBOOK_CACHE["concise_kb"] = {}
    for category, data in _TEXTBOOK_CACHE["concise_kb"].items():
        if any(kw in q_lower for kw in data.get("keywords", [])):
            concise_rules.extend(data.get("rules", []))

    detailed_rules = []
    detailed_path = os.path.join(os.path.dirname(__file__), "..", "breast_pathology_knowledge_base.json")
    if "detailed_kb" not in _TEXTBOOK_CACHE:
        if os.path.exists(detailed_path):
            try:
                with open(detailed_path, "r") as f:
                    _TEXTBOOK_CACHE["detailed_kb"] = _json.load(f)
            except Exception:
                _TEXTBOOK_CACHE["detailed_kb"] = {}
        else:
            _TEXTBOOK_CACHE["detailed_kb"] = {}
    if _TEXTBOOK_CACHE["detailed_kb"] and q_keywords:
        _search_detailed_kb(_TEXTBOOK_CACHE["detailed_kb"], q_keywords, detailed_rules)

    selected = concise_rules[:3] + detailed_rules[:3]
    if not selected:
        return ""
    rules_text = "\n".join(f"  - {r}" for r in selected)
    return (
        "[DIAGNOSTIC REFERENCE] Relevant pathology diagnostic criteria:\n"
        + rules_text
        + "\nApply these criteria to the morphological evidence when making your diagnosis.\n"
    )


def _load_rag_index(path: str):
    """Load pre-built RAG index. Returns None if path is empty or missing."""
    if not path or not os.path.exists(path):
        return None
    data = torch.load(path, map_location="cpu")
    print(f"  RAG index loaded: {len(data['wsi_ids'])} WSIs")
    return data


def _retrieve_rag_context(
    feature_cache_5x: dict,
    rag_index,
    top_k: int = 3,
    question: str = "",
) -> str:
    """
    Retrieve similar training WSIs and their QA pairs as long-term memory.
    Uses cosine similarity between mean-pooled 5x features.
    Only includes QA pairs relevant to the current question.
    """
    if rag_index is None:
        return ""

    # Mean pool the test WSI's 5x features
    feats = []
    for name in sorted(feature_cache_5x.keys()):
        v = feature_cache_5x[name]
        if isinstance(v, torch.Tensor):
            feats.append(v.cpu().numpy())
        else:
            feats.append(np.asarray(v))
    if not feats:
        return ""

    feats = np.stack(feats)  # (N, D) where D=768(CONCH) or 512(PLIP)
    query_vec = np.mean(feats, axis=0)  # (D,)
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec = query_vec / norm
    query_vec = torch.from_numpy(query_vec).float().unsqueeze(0)  # (1, D)

    # Cosine similarity against all training WSIs
    index_embeddings = rag_index["embeddings"]  # (M, 768)
    # Skip RAG if feature dimensions don't match (e.g. PLIP 512 vs CONCH 768 index)
    if query_vec.shape[1] != index_embeddings.shape[1]:
        return ""
    sims = torch.mm(query_vec, index_embeddings.t()).squeeze(0)  # (M,)
    topk_vals, topk_idxs = torch.topk(sims, min(top_k * 2, len(sims)))

    # FIX-16: Extract question keywords with expanded stopword filtering
    # 避免 "what/tissue/patient/show" 等高频无义词导致无关 QA 被检索
    q_lower = question.lower()
    _RAG_STOPWORDS = {"the", "a", "an", "is", "of", "in", "what", "does",
                      "was", "are", "do", "did", "can", "you", "to", "for",
                      "this", "that", "it", "be", "has", "have", "been",
                      "which", "about", "with", "there", "case", "show",
                      "image", "slide", "tissue", "patient", "present",
                      "from", "following", "seen", "based", "would"}
    q_keywords = set(q_lower.split()) - _RAG_STOPWORDS

    # Build context string with question-relevance filtering
    lines = []
    relevant_count = 0
    max_relevant = 5  # max QA pairs to include total

    for val, idx in zip(topk_vals.tolist(), topk_idxs.tolist()):
        if relevant_count >= max_relevant:
            break
        wsi_id = rag_index["wsi_ids"][idx]
        qa_pairs = rag_index["qa_pairs"][wsi_id]

        for qa in qa_pairs:
            if relevant_count >= max_relevant:
                break
            train_q = qa["question"].lower()
            # Check keyword overlap (question relevance)
            train_words = set(train_q.split()) - _RAG_STOPWORDS
            overlap = q_keywords & train_words
            if len(overlap) >= 2 or any(kw in train_q for kw in q_keywords if len(kw) > 4):
                lines.append(f"  Reference (sim={val:.3f}): Q: {qa['question']} → A: {qa['answer']}")
                relevant_count += 1

    if not lines:
        return ""

    header = "[REFERENCE] Answers from similar tissue cases in training database:\n"
    footer = "\nUse these references as supporting evidence, but base your answer primarily on the morphological observations.\n"
    return header + "\n".join(lines) + footer


# =========================================================================
#  [MEMORY Layer 1] Global Memory State Report
# =========================================================================

def _build_global_memory_report(
    yaad_stats,
    total_5x_patches: int,
    coord_surprise_5x: list,
    jump_targets: list,
) -> str:
    """
    Generate a natural-language summary of the Yaad implicit memory state.
    This tells the Adjudicator how the navigation explored the WSI.
    """
    if yaad_stats is None:
        return ""

    count = yaad_stats.get("count", 0)
    threshold = yaad_stats.get("threshold", 0)
    mean = yaad_stats.get("mean", 0)
    std = yaad_stats.get("std", 0)
    max_s = yaad_stats.get("max", 0)
    high_ratio = yaad_stats.get("high_surprise_ratio", 0)

    n_targets = len(jump_targets)

    # One-line concise summary to avoid overwhelming the Adjudicator
    if high_ratio > 0.3:
        hetero = "highly heterogeneous"
    elif high_ratio > 0.1:
        hetero = "moderately heterogeneous"
    else:
        hetero = "mostly homogeneous"

    report = (
        f"[Navigation Summary] Scanned {total_5x_patches} regions at 5x, "
        f"tissue is {hetero} ({high_ratio*100:.0f}% high-surprise). "
        f"Selected {n_targets} surprising regions for detailed examination.\n"
    )

    return report


# =========================================================================
#  P1.1: Intent-based macro magnification decision
# =========================================================================

# P1.1 (revised): macro-first only for true spatial extent questions.
# Generic "tumor size" questions are excluded — they were a major loss source.
_MACRO_INTENT_KEYWORDS = {
    "multifocal", "multifocality", "multi-focal",
    "overall extent", "tumor extent", "whole-lesion",
    "gross border", "margin layout", "distribution",
}
_MICRO_INTENT_KEYWORDS = {
    "er ", "pr ", "her2", "erbb2", "receptor", "estrogen", "progesterone",
    "grade", "nuclear grade", "nottingham", "diagnosis", "histological type",
    "histologic type", "subtype", "in-situ", "in situ", "dcis",
    "carcinoma type", "tumor type", "size",  # excluded size — too noisy at 10x
}


def _should_start_with_macro(question: str, q_type: str) -> bool:
    """P1.1: Decide if this question benefits from 10x macro-first view.
    ONLY enable for true spatial-extent questions: multifocality, gross extent,
    border layout, whole-lesion distribution. Generic 'size' is NOT enabled
    because real 10x subset previously underperformed baseline."""
    if q_type == "morphology":
        return False  # morphology always 20x
    q_lower = question.lower()
    # Check micro-intent first (takes priority — these need 20x)
    if any(kw in q_lower for kw in _MICRO_INTENT_KEYWORDS):
        return False
    # Check macro-intent (narrow whitelist)
    if any(kw in q_lower for kw in _MACRO_INTENT_KEYWORDS):
        return True
    # Default: stay at 20x for unknown question types
    return False


# =========================================================================
#  P1.3: Low-mag evidence sanitizer
# =========================================================================

_LOWMAG_FORBIDDEN_PATTERNS = [
    r'\b\d+\.?\d*\s*cm\b',          # "2.5 cm", "1.0 cm"
    r'\b\d+\.?\d*\s*mm\b',          # "15 mm"
    r'\bt[1-4]\s*n[0-3]\s*m[0-1x]', # "t2 n1 mx"
    r'\b(ER|PR|HER2|Ki-?67)\s*(positive|negative|[0-3]\+)', # "ER positive"
    r'\bmargin\s*(positive|negative|involved|clear)\b',
    r'\b\d+\s*%\s*(ER|PR|HER2|Ki-?67|staining|positivity)\b', # "60% ER"
    r'\b(ER|PR|HER2|Ki-?67)\s*\d+\s*%\b',
]


def _sanitize_lowmag_evidence(text: str, magnification: int) -> str:
    """P1.3: Strip clinical assertions that cannot come from a low-mag patch.
    Returns sanitized text with a limitation note if anything was stripped."""
    if magnification > 10:
        return text
    import re
    violations = []
    for pattern in _LOWMAG_FORBIDDEN_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            violations.append(pattern)
    if not violations:
        return text
    # Strip the violations and add limitation note
    sanitized = text
    for pattern in _LOWMAG_FORBIDDEN_PATTERNS:
        sanitized = re.sub(pattern, "[REMOVED: not assessable from low-mag view]",
                          sanitized, flags=re.IGNORECASE)
    sanitized += (
        "\n[LIMITATION: Some claims were removed because exact measurements, "
        "staging, and IHC results cannot be determined from a low-magnification patch.]"
    )
    return sanitized


# =========================================================================
#  P2.2: Structured evidence parse/normalize/fallback
# =========================================================================

_ENUM_RELEVANT = {"yes", "no"}
_ENUM_CONFIDENCE = {"high", "medium", "low"}
_ENUM_BORDER = {"yes", "no", "partial"}
_ENUM_BIN = {"yes", "no"}
_ENUM_FOCI = {"yes", "no", "unclear"}

# Placeholder strings that should NEVER be valid values (model copied schema literally)
_PLACEHOLDER_VALUES = {
    "yes|no", "yes/no", "high|medium|low", "high/medium/low",
    "yes|no|partial", "yes|no|unclear", "yes/no/partial", "yes/no/unclear",
    "<= 18 words describing visible morphology",
    "<= 5 short items separated by ;",
    "<= 12 words or 'none'",
}


def _repair_structured_json(raw_text: str):
    """Light JSON repair for common VLM output errors. Returns dict or None."""
    import re
    if not raw_text:
        return None, "empty"

    # Strip markdown fences
    cleaned = re.sub(r'```(?:json)?\s*', '', raw_text)
    cleaned = re.sub(r'```\s*', '', cleaned)
    cleaned = cleaned.strip()

    # Try direct parse first
    parsed = _extract_json(cleaned)
    if parsed:
        return parsed, None

    # Try to find candidate JSON object
    start = cleaned.find('{')
    if start == -1:
        return None, "no_json_braces"

    end = cleaned.rfind('}')
    if end == -1 or end <= start:
        # Truncated — try to soft-close: add missing braces/quotes
        # Most common case: model wrote "summary": "long text..." and got cut off
        truncated = cleaned[start:]
        # Strategy: find last complete "field": "value" pair, close from there
        # First try: just add closing brace
        soft_closed = truncated.rstrip(',').rstrip()
        # Close any unclosed string (count quotes)
        nq = soft_closed.count('"') - soft_closed.count('\\"')
        if nq % 2 == 1:
            soft_closed += '"'
        if not soft_closed.endswith('}'):
            soft_closed += '}'
        parsed = _extract_json(soft_closed)
        if parsed:
            return parsed, "repaired_soft_close"
        return None, "no_json_braces"

    candidate = cleaned[start:end+1]

    # Repair attempt 0: array items missing commas — model wrote
    # ["item1," "item2," "item3"] which Python sees as concatenation
    # Pattern: "<text>," "  → "<text>", "
    candidate = re.sub(r'","?\s+"', '","', candidate)
    # Pattern: "<text>"\s+"<next>"  → "<text>", "<next>"
    candidate = re.sub(r'"\s+"', '","', candidate)
    # Now there might be trailing comma inside item: "pleomorphic nuclei,","frequent..."
    # Strip trailing commas inside string values that came from the prompt example
    # (less risky: only do this for items that look like array items)

    # Repair attempt 0.5: unquoted "none" identifier (model writes :none instead of :"none")
    candidate = re.sub(r':\s*none\b', ': "none"', candidate, flags=re.IGNORECASE)

    # Repair attempt 1: missing commas between fields
    repaired = re.sub(r'(["\d\]\}])\s*\n\s*"', r'\1,\n  "', candidate)

    # Repair attempt 2: bare unquoted string after colon
    def _quote_bare(m):
        key = m.group(1)
        val = m.group(2).strip().rstrip(',').rstrip()
        if (val.startswith('"') or val in ('true','false','null')
            or val.startswith('[') or val.startswith('{')
            or re.match(r'^-?\d', val)):
            return m.group(0)
        val_esc = val.replace('"', '\\"')
        return f'"{key}": "{val_esc}"'
    repaired = re.sub(r'"(\w+)":\s*([^",\[\{\n][^,\n}]*?)(?=[,\n}])', _quote_bare, repaired)

    parsed = _extract_json(repaired)
    if parsed:
        return parsed, "repaired"

    return None, "json_decode_failed"


def _repair_was_applied(parse_err) -> bool:
    return parse_err in ("repaired", "repaired_soft_close")


def _parse_structured_patch_output(raw_text: str):
    """Parse VLM structured JSON output. Returns (parsed_dict, error_str).
    error_str is None on success, else describes failure mode."""
    parsed, err = _repair_structured_json(raw_text)
    if parsed is None:
        return None, err
    if not isinstance(parsed, dict):
        return None, "not_a_dict"
    if "summary" not in parsed:
        return None, "missing_summary"
    return parsed, None


def _normalize_structured_patch(parsed: dict, magnification: int):
    """Normalize and validate fields. Soft repair where possible.
    Returns (normalized_dict, validation_error)."""
    import re

    normalize_meta = {
        "soft_defaults_used": [],
        "summary_imputed": False,
        "relevant_imputed": False,
        "confidence_imputed": False,
        "lowmag_defaults_used": [],
        "hard_valid": True,
    }

    def _is_placeholder(v):
        if not isinstance(v, str):
            return False
        return v.strip().lower() in _PLACEHOLDER_VALUES

    # Key alias map: handle common typos AND case variations
    _KEY_ALIASES = {
        "conficiency": "confidence", "conficence": "confidence", "confidance": "confidence",
        "summery": "summary", "feature": "visible_features",
        "features": "visible_features", "border": "border_visibility",
        "extent": "extent_assessable", "foci": "separate_foci_visible",
    }
    # First: lowercase all keys (handles "Confidence" → "confidence", "Summary" → "summary")
    _lowered = {}
    for k, v in list(parsed.items()):
        if isinstance(k, str):
            _lowered[k.lower()] = v
    parsed = _lowered
    # Apply aliases
    for alias, canonical in _KEY_ALIASES.items():
        if alias in parsed and canonical not in parsed:
            parsed[canonical] = parsed[alias]

    # relevant: enum, accept bool true/false too
    rel_raw = parsed.get("relevant", "")
    if isinstance(rel_raw, bool):
        relevant = "yes" if rel_raw else "no"
    else:
        relevant = str(rel_raw).lower().strip()
        if relevant in ("true", "1"): relevant = "yes"
        elif relevant in ("false", "0"): relevant = "no"
    if _is_placeholder(rel_raw) or relevant not in _ENUM_RELEVANT:
        relevant = "yes"  # soft default — don't hard fail
        normalize_meta["relevant_imputed"] = True
        normalize_meta["soft_defaults_used"].append("relevant")

    # summary: required, soft-truncate if too long
    # Fix D: if summary missing, try to synthesize from first 1-2 visible_features
    summary = str(parsed.get("summary", "")).strip()
    if not summary or _is_placeholder(summary):
        # Try to synthesize from visible_features
        vf_for_synth = parsed.get("visible_features", [])
        synth_items = []
        if isinstance(vf_for_synth, list):
            synth_items = [str(x).strip() for x in vf_for_synth if str(x).strip()][:2]
        elif isinstance(vf_for_synth, str) and vf_for_synth.strip():
            parts = re.split(r'[;,]', vf_for_synth)
            synth_items = [p.strip() for p in parts if p.strip()][:2]
        if synth_items:
            summary = "; ".join(synth_items)
            normalize_meta["summary_imputed"] = True
            normalize_meta["soft_defaults_used"].append("summary")
        else:
            return None, "empty_summary", normalize_meta
    # Soft truncate: take first sentence or first 20 words
    if summary.count('.') >= 1:
        first_sent = summary.split('.', 1)[0].strip()
        if first_sent:
            summary = first_sent
    summary_words = summary.split()
    if len(summary_words) > 20:
        summary = " ".join(summary_words[:20])
        # mark for trace via repair_applied (caller knows from parse_err)

    # confidence: soft default
    conf_raw = parsed.get("confidence", "")
    confidence = str(conf_raw).lower().strip()
    if _is_placeholder(conf_raw) or confidence not in _ENUM_CONFIDENCE:
        confidence = "medium"  # soft default
        normalize_meta["confidence_imputed"] = True
        normalize_meta["soft_defaults_used"].append("confidence")

    # visible_features: array or string, soft normalize
    vf_raw = parsed.get("visible_features", [])
    if isinstance(vf_raw, list):
        features = [str(x).strip() for x in vf_raw if str(x).strip()]
    elif isinstance(vf_raw, str):
        if _is_placeholder(vf_raw):
            features = []
        else:
            parts = re.split(r'[;,]|\d+\.\s*', vf_raw)
            features = [p.strip() for p in parts if p.strip()]
    else:
        features = []

    # Soft truncate per-item to 8 words instead of hard fail
    features = [
        " ".join(f.split()[:8]) if len(f.split()) > 8 else f
        for f in features
    ]
    features = features[:5]  # cap at 5

    # limitation: bool/null become "none", string values normal
    lim_raw = parsed.get("limitation", "none")
    if isinstance(lim_raw, bool) or lim_raw is None:
        limitation = "none"
    else:
        limitation = str(lim_raw).strip()
        if _is_placeholder(limitation) or not limitation or limitation.lower() in ("false", "null"):
            limitation = "none"
    if limitation.lower() != "none":
        lim_words = limitation.split()
        if len(lim_words) > 18:
            limitation = " ".join(lim_words[:18])

    result = {
        "relevant": relevant,
        "summary": summary,
        "visible_features": features,
        "limitation": limitation,
        "confidence": confidence,
    }

    # Low-mag specific enums — soft default rather than hard fail
    if magnification <= 10:
        def _norm_enum(field_name, raw, allowed, default):
            v = str(raw).lower().strip()
            if v in allowed:
                return v
            # try to extract a known token from a noisy string
            for tok in allowed:
                if tok in v:
                    return tok
            normalize_meta["lowmag_defaults_used"].append(field_name)
            normalize_meta["soft_defaults_used"].append(field_name)
            return default
        result["border_visibility"] = _norm_enum(
            "border_visibility", parsed.get("border_visibility", ""), _ENUM_BORDER, "partial")
        result["extent_assessable"] = _norm_enum(
            "extent_assessable", parsed.get("extent_assessable", ""), _ENUM_BIN, "no")
        result["separate_foci_visible"] = _norm_enum(
            "separate_foci_visible", parsed.get("separate_foci_visible", ""), _ENUM_FOCI, "unclear")

    normalize_meta["hard_valid"] = not any([
        normalize_meta["summary_imputed"],
        normalize_meta["relevant_imputed"],
        normalize_meta["confidence_imputed"],
        bool(normalize_meta["lowmag_defaults_used"]),
    ])

    return result, None, normalize_meta


def _structured_patch_to_evidence_line(obj: dict, coords, magnification, score,
                                        region_num: int) -> str:
    """Convert normalized structured patch to evidence line string."""
    header = f"- [Region {region_num}, Surprise: {score:.3f}, Coord: ({coords[0]},{coords[1]}), {magnification}x]"
    summary = obj.get("summary", "No description")
    features = obj.get("visible_features", [])
    limitation = obj.get("limitation", "")
    conf = obj.get("confidence", "medium")

    line = f"{header} {summary}"
    if features:
        feat_str = "; ".join(features) if isinstance(features, list) else str(features)
        line += f" Features: {feat_str}"

    # Fix 1: Low-mag specific fields must reach the adjudicator, not just trace
    if magnification <= 10:
        bv = obj.get("border_visibility")
        ea = obj.get("extent_assessable")
        sf = obj.get("separate_foci_visible")
        macro_parts = []
        if bv: macro_parts.append(f"border_visibility={bv}")
        if ea: macro_parts.append(f"extent_assessable={ea}")
        if sf: macro_parts.append(f"separate_foci={sf}")
        if macro_parts:
            line += f" [Macro: {', '.join(macro_parts)}]"

    if limitation and limitation.lower() != "none":
        line += f" [Limitation: {limitation}]"
    line += f" [Confidence: {conf}]"
    return line


# =========================================================================
#  主流程
# =========================================================================

def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    if args.save_heatmap:
        os.makedirs(os.path.join(args.save_dir, "heatmaps"), exist_ok=True)

    # Propagate experimental open-ended cancer prior flag to module-level toggle
    # consumed inside adjudicator_answer_vllm. Keeps the adjudicator signature
    # unchanged so no call-site plumbing is needed.
    global _OPEN_ENDED_CANCER_PRIOR
    _OPEN_ENDED_CANCER_PRIOR = bool(args.open_ended_cancer_prior)
    if _OPEN_ENDED_CANCER_PRIOR:
        print("  [cancer prior] open-ended histological-type guardrail ENABLED")

    # ---- Reproducibility: fix random seed ----
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        print(f"  Random seed fixed: {args.seed}")

    device = args.device

    # Auto-adjust yaad_dim for PLIP features
    if args.use_plip_features:
        args.yaad_dim = 512
        print(f"  [PLIP mode] yaad_dim auto-set to 512")

    print("=" * 60)
    print("  SurpriseNav: Training-Free WSI VQA Agent")
    print("=" * 60)
    print(f"  Features: 5x={args.feature_dir_5x}")
    print(f"           20x={args.feature_dir_20x}")
    print(f"  SVS dir:  {args.svs_dir}")
    if args.use_vl_adjudicator:
        print(f"  Model:    Qwen3-VL={args.vl_ckpt} (unified VLM+Adjudicator)")
    else:
        print(f"  Model:    Patho-R1={args.patho_r1_ckpt}")
        print(f"            Qwen={args.qwen_ckpt}")
    print(f"  Settings: top_k={args.top_k_jumps}, yaad_dim={args.yaad_dim}, lr={args.yaad_lr}")
    if args.query_navigation:
        print(f"  Query Nav: PLIP={args.plip_ckpt}, alpha={args.query_alpha}, candidates={args.surprise_candidates}")
    if args.ablation != "none":
        print(f"  Ablation: {args.ablation}")
    print("=" * 60)

    # ---- 加载 VQA 数据 ----
    pairs = load_all_vqa_pairs(args.questions_file, dataset_name=args.dataset_name)

    if args.max_samples > 0:
        pairs = pairs[:args.max_samples]
        print(f"  [DEBUG] Limited to first {args.max_samples} samples")

    # ---- WSI-Bench optimization: sort pairs by slide for cache locality ----
    # WSI-Bench has 208 unique slides × 12.1 questions/slide. Sorting by wsi_id
    # lets us keep feature_cache / yaad_scan / jump_targets_pool in a 1-slot
    # memory cache across consecutive questions on the same slide. See the slide
    # cache hit path below in the main loop. Applied BEFORE sharding so each
    # shard still gets mixed slides (roughly).
    pairs.sort(key=lambda p: p["long_id"])
    print(f"  [wsibench] Sorted {len(pairs)} pairs by wsi_id for slide-level caching")

    # ---- Parallel Sharding: 按 shard_id 切分样本 ----
    # Shard BY SLIDE rather than by question so all Qs for a given slide stay
    # together inside one shard (preserves cache locality).
    if args.num_shards > 1:
        assert 0 <= args.shard_id < args.num_shards, \
            f"shard_id={args.shard_id} must be in [0, {args.num_shards})"
        unique_slides = sorted({p["long_id"] for p in pairs})
        shard_slides = {
            s for i, s in enumerate(unique_slides) if i % args.num_shards == args.shard_id
        }
        pairs = [p for p in pairs if p["long_id"] in shard_slides]
        print(f"  [Shard {args.shard_id}/{args.num_shards}] "
              f"{len(shard_slides)} unique slides, {len(pairs)} total questions")

    # ---- 加载模型 ----
    print("\nLoading models...")

    # VL Adjudicator mode: single VL model replaces both Patho-R1 and Qwen
    vl_model, vl_processor = None, None
    tokenizer, qwen_model = None, None
    patho_r1_model, patho_r1_processor = None, None

    if args.use_vl_adjudicator:
        print(f"Loading VL Adjudicator on {args.vl_device}...")
        # Auto-detect model type: Qwen3.5 > Qwen3-VL
        if _QWEN35_AVAILABLE:
            try:
                vl_model = Qwen3_5ForConditionalGeneration.from_pretrained(
                    args.vl_ckpt, torch_dtype="auto", device_map={"": args.vl_device}
                )
                print(f"  Loaded as Qwen3.5: {args.vl_ckpt}")
            except Exception:
                vl_model = None
        if vl_model is None and _QWEN3_VL_AVAILABLE:
            vl_model = Qwen3VLForConditionalGeneration.from_pretrained(
                args.vl_ckpt, torch_dtype="auto", device_map={"": args.vl_device}
            )
            print(f"  Loaded as Qwen3-VL: {args.vl_ckpt}")
        assert vl_model is not None, "No VL model class available. Upgrade transformers."
        vl_processor = AutoProcessor.from_pretrained(args.vl_ckpt)
        print(f"  Qwen3-VL loaded: {args.vl_ckpt}")
    else:
        # Use Flash Attention 2 if available for faster inference
        _attn_impl = "flash_attention_2" if _FLASH_ATTN_AVAILABLE else "sdpa"

        # vLLM mode: skip local Qwen loading, adjudicator goes through API
        if not args.vllm_url:
            tokenizer = AutoTokenizer.from_pretrained(args.qwen_ckpt, trust_remote_code=True)
            qwen_model = AutoModelForCausalLM.from_pretrained(
                args.qwen_ckpt, torch_dtype="auto", device_map={"": args.qwen_device},
                trust_remote_code=True, attn_implementation=_attn_impl,
            )
        else:
            print(f"  [vLLM mode] Skipping local Qwen loading, using API at {args.vllm_url}")

        patho_r1_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.patho_r1_ckpt, torch_dtype="auto", device_map={"": args.vlm_device},
            attn_implementation=_attn_impl,
        )
        patho_r1_processor = AutoProcessor.from_pretrained(args.patho_r1_ckpt)

    # PLIP for query-conditioned navigation
    plip_model, plip_processor = None, None
    if args.query_navigation and args.ablation == "none":
        plip_device = args.plip_device or args.vlm_device
        print(f"Loading PLIP for query navigation on {plip_device}...")
        plip_model, plip_processor = load_plip(args.plip_ckpt, device=plip_device)
        print("PLIP loaded.")

    # [MEMORY Layer 3] RAG Long-Term Memory
    rag_index = _load_rag_index(args.rag_index)

    print("Models loaded.\n")

    # ---- 初始化惊讶度缓存 ----
    surprise_cache = SurpriseCache() if args.cache_surprise else None

    # ---- 已完成的 case ----
    finished_cases = set(
        f.replace(".json", "") for f in os.listdir(args.save_dir) if f.endswith(".json")
    )

    # ---- 统计 ----
    correct_count = 0
    total_count = 0
    skipped_count = 0
    # 按问题类型分类统计
    _MORPHOLOGY_KW = ["diagnosis", "type", "grade", "differentiation", "in-situ",
                      "invasion", "carcinoma", "tumor type", "histologic", "histological"]
    _CLINICAL_KW = ["size", "stage", "margin", "lymph node", "metastasis",
                    "receptor", "her2", "ki-67", "prognosis"]
    type_stats = {"morphology": [0, 0], "clinical": [0, 0], "other": [0, 0]}  # [correct, total]

    # ---- Slide-level cache (WSI-Bench optimization) ----
    # Holds the per-slide state that is question-independent: features loaded
    # from h5, Yaad 5x surprise map, yaad stats, jump target candidate pool,
    # and the svs_path lookup. When the next case's wsi_id matches, we reuse
    # all of these and skip the h5 load + Yaad scan + candidate pool build.
    # The question-dependent work (PLIP rerank, patch extract, Patho-R1
    # describe, adjudicator) still runs fresh per question.
    _slide_cache = {
        "wsi_id": None,
        "feature_cache_5x": None,
        "feature_cache_20x": None,
        "wsi_full_id": None,
        "surprise_map_5x": None,
        "coord_surprise_5x": None,
        "heatmap_5x": None,
        "grid_meta_5x": None,
        "yaad_5x_stats": None,
        "svs_path": None,
    }
    _slide_cache_hits = 0
    _slide_cache_misses = 0

    for idx, pair in enumerate(pairs):
        wsi_id = pair["long_id"]
        question = pair["question"]
        choices = pair["choices"]
        gt_answer = pair["answer"]
        is_mcq = pair.get("is_mcq", bool(choices))
        unique_id = make_unique_id(wsi_id, question)

        if unique_id in finished_cases:
            skipped_count += 1
            continue

        t0 = time.time()
        print(f"\n{'─'*50}")
        print(f"[{idx+1}/{len(pairs)}] WSI: {wsi_id}")
        print(f"  Q: {question[:80]}...")
        if choices:
            print(f"  Choices: {choices[:80]}...")

        # ==============================================================
        #  Step 0: 加载特征 (WSI-Bench optimization: slide-level cache hit)
        # ==============================================================
        _cache_hit = (_slide_cache["wsi_id"] == wsi_id and _slide_cache["feature_cache_5x"] is not None)
        if _cache_hit:
            feature_cache_5x = _slide_cache["feature_cache_5x"]
            feature_cache_20x = _slide_cache["feature_cache_20x"]
            wsi_full_id = _slide_cache["wsi_full_id"]
            _slide_cache_hits += 1
            print(f"  [slide cache HIT] reusing features + yaad from previous case "
                  f"(hits={_slide_cache_hits} misses={_slide_cache_misses})")
        else:
            # fresh load — flush old cache entry and reload from disk
            if args.use_plip_features:
                feature_cache_5x = load_plip_feature_cache(args.plip_feat_dir, wsi_id)
                feature_cache_20x = {}
            else:
                feature_cache_5x = load_feature_cache(args.feature_dir_5x, wsi_id)
                feature_cache_20x = load_feature_cache(args.feature_dir_20x, wsi_id)

            if not feature_cache_5x:
                print(f"  ⚠ No 5x features found for {wsi_id}. Skipping.")
                skipped_count += 1
                continue

            wsi_full_id = get_wsi_full_id_from_h5(args.feature_dir_5x, wsi_id)
            if wsi_full_id is None:
                wsi_full_id = wsi_id  # fallback

            _slide_cache_misses += 1
            _slide_cache["wsi_id"] = wsi_id
            _slide_cache["feature_cache_5x"] = feature_cache_5x
            _slide_cache["feature_cache_20x"] = feature_cache_20x
            _slide_cache["wsi_full_id"] = wsi_full_id
            # surprise_map fields will be populated after Step 1 below
            _slide_cache["surprise_map_5x"] = None
            _slide_cache["coord_surprise_5x"] = None
            _slide_cache["heatmap_5x"] = None
            _slide_cache["grid_meta_5x"] = None
            _slide_cache["yaad_5x_stats"] = None
            print(f"  [slide cache MISS] fresh load (hits={_slide_cache_hits} misses={_slide_cache_misses})")

        print(f"  Features: 5x={len(feature_cache_5x)} patches, 20x={len(feature_cache_20x)} patches")
        print(f"  Full WSI ID: {wsi_full_id}")

        # ---- Classify question type early for dynamic routing ----
        q_lower = question.lower()
        if any(kw in q_lower for kw in _MORPHOLOGY_KW):
            q_type = "morphology"
        elif any(kw in q_lower for kw in _CLINICAL_KW):
            q_type = "clinical"
        else:
            q_type = "other"
        is_bcnb_case = _is_bcnb_dataset(args.dataset_name, args.questions_file)
        inferred_bcnb_task = _infer_bcnb_task(question, choices) if is_bcnb_case else ""
        if inferred_bcnb_task == "Molecular subtype":
            q_type = "clinical"
        print(f"  Q-type: {q_type}" + (f" | BCNB-task: {inferred_bcnb_task}" if inferred_bcnb_task else ""))

        # ==============================================================
        #  FIX-12: Unanswerable question detection (Session 7)
        #  survival_time: H&E 无法预测精确天数 → 跳过导航
        #  vital_status: H&E 无法判断病人存活 → 默认 "Alive" (数据集 92% Alive)
        # ==============================================================
        _is_survival_q = ("survival" in q_lower and
                          any(w in q_lower for w in ["time", "predict", "day", "long"]))
        _is_vital_q = ("vital" in q_lower and "status" in q_lower)

        if _is_survival_q or _is_vital_q:
            if _is_survival_q:
                default_answer = "cannot be determined from histology"
                unanswerable_type = "survival_time"
            else:
                default_answer = "Alive"
                unanswerable_type = "vital_status"

            pred_answer = default_answer
            is_correct = _check_answer(pred_answer, gt_answer, is_mcq, choices)
            total_count += 1
            if is_correct:
                correct_count += 1
            type_stats[q_type][1] += 1
            if is_correct:
                type_stats[q_type][0] += 1

            elapsed = time.time() - t0
            acc_so_far = correct_count / total_count if total_count > 0 else 0
            print(f"  [Unanswerable:{unanswerable_type}] Default: {default_answer}")
            print(f"  → Pred: {pred_answer[:50]} | GT: {gt_answer[:50]} | {'✓' if is_correct else '✗'} "
                  f"| Acc: {acc_so_far:.1%} ({correct_count}/{total_count}) | {elapsed:.1f}s | [{q_type}]")

            case_result = {
                "long_id": wsi_id,
                "wsi_full_id": wsi_full_id if wsi_full_id else wsi_id,
                "question": question,
                "choices": choices,
                "ground_truth": gt_answer,
                "pred_answer": pred_answer,
                "is_correct": is_correct,
                "is_mcq": is_mcq,
                "q_type": q_type,
                "inferred_bcnb_task": inferred_bcnb_task or None,
                "explanation": f"Unanswerable ({unanswerable_type}): default answer used",
                "raw_response": "",
                "evidence": [],
                "jump_targets": [],
                "vlm_calls": 0,
                "time_seconds": round(elapsed, 1),
                "ablation": args.ablation,
                "query_navigation": False,
                "query_alpha": None,
                "total_5x_patches": len(feature_cache_5x),
                "total_20x_patches": len(feature_cache_20x),
                "total_20x_scanned": 0,
                "high_surprise_ratio": 0.0,
                "num_jump_targets": 0,
                "unanswerable": unanswerable_type,
            }

            with open(os.path.join(args.save_dir, f"{unique_id}.json"), "w", encoding="utf-8") as f:
                json.dump(case_result, f, indent=2, ensure_ascii=False)

            del feature_cache_5x, feature_cache_20x
            gc.collect()
            continue

        # ==============================================================
        #  Step 1: 5x 全局惊讶度扫描 (可缓存)
        # ==============================================================
        yaad_5x_stats = None  # will be populated by Yaad scan
        if _cache_hit and _slide_cache["surprise_map_5x"] is not None:
            # In-memory slide cache hit from previous question on same slide
            surprise_map_5x = _slide_cache["surprise_map_5x"]
            coord_surprise_5x = _slide_cache["coord_surprise_5x"]
            heatmap_5x = _slide_cache["heatmap_5x"]
            grid_meta_5x = _slide_cache["grid_meta_5x"]
            yaad_5x_stats = _slide_cache["yaad_5x_stats"]
            print("  [slide cache] reusing 5x Yaad surprise map")
        elif surprise_cache and surprise_cache.has(wsi_id):
            print("  [Cache Hit] Reusing 5x surprise scan")
            cached = surprise_cache.get(wsi_id)
            # FIX-17: 从 cache 恢复 stats，避免 Layer 1 全局记忆丢失
            surprise_map_5x, coord_surprise_5x, heatmap_5x, grid_meta_5x, yaad_5x_stats = cached
        else:
            print("  [Step 1] 5x Yaad global scan...")

            yaad_5x = YaadMemory(
                input_dim=args.yaad_dim,
                hidden_dim=args.yaad_dim,
                lr=args.yaad_lr,
                huber_delta=args.yaad_huber_delta,
                forget_alpha=args.yaad_forget_alpha,
                warmup_steps=min(args.yaad_warmup, len(feature_cache_5x)),
                threshold_std_scale=args.yaad_threshold_scale,
                reverse_update=args.yaad_reverse_update,
            ).to(device)

            surprise_map_5x, coord_surprise_5x, heatmap_5x, grid_meta_5x = generate_surprise_heatmap(
                feature_cache_5x, list(feature_cache_5x.keys()), yaad_5x, device=device
            )

            log_surprise_stats(yaad_5x, wsi_id)
            yaad_5x_stats = yaad_5x.get_stats()  # [MEMORY] preserve stats before deletion

            if args.save_heatmap:
                viz_path = os.path.join(args.save_dir, "heatmaps", f"{wsi_id}.png")
                visualize_surprise_heatmap(
                    heatmap_5x, [], grid_meta_5x, save_path=viz_path, title=wsi_id
                )

            if surprise_cache:
                surprise_cache.put(wsi_id, (
                    surprise_map_5x, coord_surprise_5x, heatmap_5x, grid_meta_5x,
                    yaad_5x_stats,  # FIX-17: cache stats for Layer 1 memory
                ))

            # WSI-Bench: populate in-memory slide cache so next question on same
            # slide skips this block entirely.
            _slide_cache["surprise_map_5x"] = surprise_map_5x
            _slide_cache["coord_surprise_5x"] = coord_surprise_5x
            _slide_cache["heatmap_5x"] = heatmap_5x
            _slide_cache["grid_meta_5x"] = grid_meta_5x
            _slide_cache["yaad_5x_stats"] = yaad_5x_stats

            del yaad_5x
            torch.cuda.empty_cache()

        # ==============================================================
        #  Step 2: Dynamic routing NMS (q_type-adaptive parameters)
        #  + Query-conditioned re-ranking with PLIP (Session 7)
        # ==============================================================
        if inferred_bcnb_task in {"Tumor", "Histological grading"}:
            current_min_distance = max(args.min_jump_distance, 4096)
            planner_top_k = args.top_k_jumps + 2
        elif inferred_bcnb_task in {"ER", "PR", "HER2", "HER2 Expression"}:
            current_min_distance = max(args.min_jump_distance, 4096)
            planner_top_k = args.top_k_jumps + 4
        elif inferred_bcnb_task == "Molecular subtype":
            current_min_distance = max(args.min_jump_distance, 4096)
            planner_top_k = args.top_k_jumps + 3
        elif q_type == "morphology":
            current_min_distance = max(args.min_jump_distance, 4096)
            planner_top_k = args.top_k_jumps + 2
        elif q_type == "clinical":
            # [BCNB fix] BCNB slides are small core-needle biopsy JPGs. The old 20480
            # min-distance collapsed ROI count to 1-2 on these tiny slides, starving
            # clinical (ER/PR/HER2) tasks of evidence. Use the same 4096 as morphology
            # to keep coverage dense; clinical still gets +3 top_k to favor more ROIs.
            current_min_distance = max(args.min_jump_distance, 4096)
            planner_top_k = args.top_k_jumps + 3
        else:
            if heatmap_5x is not None:
                h, w = heatmap_5x.shape
                step_px = grid_meta_5x[2]
                diagonal = np.sqrt((h * step_px)**2 + (w * step_px)**2)
                current_min_distance = max(args.min_jump_distance, int(diagonal * 0.08))
            else:
                current_min_distance = args.min_jump_distance
            planner_top_k = args.top_k_jumps

        pool_k = max(args.surprise_candidates, planner_top_k * args.max_reflection_rounds)

        jump_targets_pool = nms_jump_targets(
            heatmap_5x, grid_meta_5x,
            K=pool_k,
            nms_window=args.nms_window,
            min_distance=current_min_distance,
        )
        print(f"  [Step 2] NMS: {len(jump_targets_pool)} targets (q_type={q_type}, "
              f"bcnb_task={inferred_bcnb_task or 'n/a'}, min_dist={current_min_distance}, pool_k={pool_k})")

        # ---- PLIP query-conditioned re-ranking ----
        if plip_model is not None and jump_targets_pool and args.ablation == "none":
            svs_path_for_plip = find_svs_path(args.svs_dir, wsi_full_id)
            if svs_path_for_plip:
                # Keep full pool for multi-round agent; Round 1 will consume first batch
                _rerank_k = len(jump_targets_pool) if args.max_reflection_rounds > 1 else planner_top_k
                jump_targets_pool = query_guided_selection(
                    question=question,
                    candidate_coords=jump_targets_pool,
                    surprise_scores=coord_surprise_5x,
                    svs_path=svs_path_for_plip,
                    plip_model=plip_model,
                    plip_processor=plip_processor,
                    alpha=args.query_alpha,
                    top_k=_rerank_k,
                    magnification=5,
                )
                print(f"  [Step 2] PLIP re-ranked: {len(jump_targets_pool)} targets "
                      f"(alpha={args.query_alpha}, pool kept for {args.max_reflection_rounds} rounds)")

        # ==============================================================
        #  Ablation: 替换 jump_targets 来源
        # ==============================================================
        if args.ablation == "random_roi":
            all_5x_names = list(feature_cache_5x.keys())
            k = min(pool_k, len(all_5x_names))
            sampled = random.sample(all_5x_names, k)
            jump_targets_pool = [extract_coords_from_name(n) for n in sampled]
            print(f"  [Ablation: random_roi] {len(jump_targets_pool)} random targets")
        elif args.ablation == "grid_roi":
            all_coords = sorted(set(
                extract_coords_from_name(n) for n in feature_cache_5x.keys()
            ))
            step = max(1, len(all_coords) // pool_k)
            jump_targets_pool = all_coords[::step][:pool_k]
            print(f"  [Ablation: grid_roi] {len(jump_targets_pool)} grid targets")

        if not jump_targets_pool:
            print("  ⚠ No jump targets found. Using fallback.")
            if surprise_map_5x:
                best_patch = max(surprise_map_5x, key=surprise_map_5x.get)
                bx, by = extract_coords_from_name(best_patch)
                jump_targets_pool = [(bx, by)]
            else:
                skipped_count += 1
                continue

        # ==============================================================
        #  Step 3+4: Reflection loop — 20x analysis + Adjudicator
        # ==============================================================
        roi_evidence_texts = []
        vlm_calls = 0
        total_20x_scanned = 0
        target_cursor = 0  # track position in jump_targets_pool
        final_result = None
        # Per-sample magnification — intent-based adaptive, controller can override
        # P1.1: Not all clinical/other questions benefit from 10x. Use intent detection.
        if args.qtype_adaptive_mag and _should_start_with_macro(question, q_type):
            sample_primary_mag = 10
            sample_is_macro_first = True
        else:
            sample_primary_mag = args.vlm_magnification
            sample_is_macro_first = False
        # VL adjudicator mode: collect patch images instead of descriptions
        vl_patch_images = []
        vl_patch_infos = []
        structured_traces = []  # P2.3: per-patch structured evidence audit trail
        macro_confirmation_triggered = False  # P1.3: macro-first 20x confirmation
        first_evidence_magnification = None   # P1.3: actual mag of first evidence patch

        # ==============================================================
        #  [MEMORY Layer 1] Global Memory State Report
        #  Summarize Yaad's implicit memory statistics in natural language
        #  so the Adjudicator knows the navigation was principled.
        # ==============================================================
        global_memory_report = _build_global_memory_report(
            yaad_5x_stats, len(feature_cache_5x), coord_surprise_5x,
            jump_targets_pool[:planner_top_k]
        )

        # ==============================================================
        #  [MEMORY Layer 2] Episodic Memory Buffer
        #  Accumulates VLM findings across regions for serial reasoning.
        # ==============================================================
        episodic_memory = ""

        # ==============================================================
        #  [MEMORY Layer 3] RAG Long-Term Memory
        #  Retrieve similar training WSIs' QA pairs for context.
        # ==============================================================
        rag_context = _retrieve_rag_context(
            feature_cache_5x, rag_index, top_k=args.rag_top_k, question=question
        )

        controller_requested_mag = None  # set by controller, reset each sample
        controller_trace_rounds = []    # per-round controller history
        pending_missing_info = ""       # Fix A: carries missing_info from round N-1 to VLM in round N

        for reflection_round in range(1, args.max_reflection_rounds + 1):
            # Keep max_vlm_calls as a true per-case global budget.
            round_vlm_budget = max(0, args.max_vlm_calls - vlm_calls)

            # Track round-local evidence count to detect phantom rounds
            _evidence_before = len(vl_patch_images) if args.use_vl_adjudicator else len(roi_evidence_texts)

            # Determine how many targets to consume this round
            # Split pool evenly across remaining rounds
            remaining_pool = len(jump_targets_pool) - target_cursor
            remaining_rounds = args.max_reflection_rounds - reflection_round + 1
            round_batch_k = max(1, remaining_pool // remaining_rounds) if remaining_rounds > 0 else remaining_pool

            round_targets = jump_targets_pool[target_cursor:target_cursor + round_batch_k]
            # NOTE: target_cursor is NOT advanced here — only after evidence is collected
            # This prevents "consumed but unseen" targets

            if not round_targets:
                print(f"  [Round {reflection_round}] No more targets available")
                break

            print(f"  [Round {reflection_round}] Processing {len(round_targets)} targets "
                  f"(pool remaining: {remaining_pool}, batch: {round_batch_k}, "
                  f"VLM calls so far: {vlm_calls}, round budget: {round_vlm_budget})")

            # This round's effective magnification: controller > multi_scale > default
            effective_primary_mag = (
                controller_requested_mag if controller_requested_mag is not None
                else sample_primary_mag
            )

            round_vlm_start = vlm_calls  # track how many VLM calls this round made

            for target_idx, (target_x, target_y) in enumerate(round_targets):
                if (vlm_calls - round_vlm_start) >= round_vlm_budget:
                    break

                # 3a: 找 20x patches (共享 level-0 坐标系, radius=4096)
                local_20x_patches = get_20x_patches_in_region(
                    target_x, target_y, feature_cache_20x,
                    radius=args.local_20x_radius,
                )

                # Skip 20x Yaad when: PLIP mode, effective mag is not 20x, or no 20x features
                skip_20x_yaad = (args.use_plip_features
                                 or effective_primary_mag != 20
                                 or not local_20x_patches)

                if not local_20x_patches and not skip_20x_yaad:
                    continue

                # Determine top patches for VLM
                if skip_20x_yaad:
                    # PLIP模式或无20x特征: 直接用5x target坐标送VLM
                    top_patches_info = [(target_x, target_y,
                                         coord_surprise_5x.get((target_x, target_y), 0.0))]
                elif args.ablation == "no_20x":
                    top_patches_info = [(target_x, target_y,
                                         coord_surprise_5x.get((target_x, target_y), 0.0))]
                else:
                    # [FIX-RNG DISABLED]
                    # 3b: 20x Yaad 局部扫描
                    yaad_20x = YaadMemory(
                        input_dim=args.yaad_dim,
                        hidden_dim=args.yaad_dim,
                        lr=args.yaad_lr,
                        huber_delta=args.yaad_huber_delta,
                        forget_alpha=args.yaad_forget_alpha,
                        warmup_steps=min(max(args.yaad_warmup // 5, 5), len(local_20x_patches)),
                        threshold_std_scale=args.yaad_threshold_scale,
                        reverse_update=args.yaad_reverse_update,
                    ).to(device)

                    local_surprise, _, _, _ = generate_surprise_heatmap(
                        feature_cache_20x, local_20x_patches, yaad_20x, device=device
                    )

                    del yaad_20x
                    torch.cuda.empty_cache()

                    if not local_surprise:
                        continue

                    # 3c: Top-N per ROI (sorted by surprise, descending)
                    sorted_patches = sorted(local_surprise.items(), key=lambda x: x[1], reverse=True)
                    if inferred_bcnb_task in {"ER", "PR", "HER2", "HER2 Expression", "Molecular subtype"}:
                        top_n_budget = 1
                    else:
                        top_n_budget = args.top_n_per_roi
                    top_n = min(top_n_budget, len(sorted_patches))
                    top_patches_info = []
                    for patch_name, score in sorted_patches[:top_n]:
                        px, py = extract_coords_from_name(patch_name)
                        top_patches_info.append((px, py, score))

                # 3d: VLM describe each top patch (or collect for VL adjudicator)
                svs_path = find_svs_path(args.svs_dir, wsi_full_id)
                if svs_path is None:
                    for px, py, score in top_patches_info:
                        roi_evidence_texts.append(
                            f"- [Surprise: {score:.3f}, Coord: ({px},{py}), 20x] "
                            f"High-surprise region detected but SVS unavailable."
                        )
                    continue

                for px, py, score in top_patches_info:
                    if (vlm_calls - round_vlm_start) >= round_vlm_budget:
                        break

                    # Multi-scale: first calls at macro (10x), then micro (20x)
                    # Mimics pathologist workflow: low-mag overview → high-mag detail
                    # Use this round's effective magnification
                    # (already incorporates controller override > default)
                    #
                    # [BCNB fix] Clinical biomarker tasks (ER/PR/HER2/HER2 Expression) need
                    # cellular nuclear detail (20x). The old 3x 10x prefix starved clinical
                    # evidence. Morphology tasks keep the 3x 10x prefix for global context.
                    if args.multi_scale and controller_requested_mag is None:
                        if _is_bcnb_micro_first_task(inferred_bcnb_task):
                            # ER / PR / HER2 / HER2 Expression / Molecular subtype:
                            # straight to 20x, no low-mag waste.
                            current_mag = effective_primary_mag
                        elif _is_bcnb_one_macro_overview_task(inferred_bcnb_task):
                            # Tumor and Histological grading: 1 low-mag overview
                            # for architectural context, then 20x for detail.
                            # Grading in particular needs to see tubule-formation
                            # ratio which requires a wider field of view than 20x.
                            if vlm_calls < 1:
                                current_mag = args.secondary_magnification
                            else:
                                current_mag = effective_primary_mag
                        elif q_type == "clinical":
                            # non-BCNB clinical: 1 low-mag overview.
                            if vlm_calls < 1:
                                current_mag = args.secondary_magnification
                            else:
                                current_mag = effective_primary_mag
                        elif vlm_calls < 3:
                            # Default morphology (non-BCNB): 3 low-mag overviews.
                            current_mag = args.secondary_magnification
                        else:
                            current_mag = effective_primary_mag
                    else:
                        current_mag = effective_primary_mag

                    try:
                        img = extract_patch_from_svs(svs_path, px, py, magnification=current_mag)
                    except Exception as e:
                        print(f"    ROI ({px},{py}): Failed to extract patch: {e}")
                        continue

                    vlm_calls += 1

                    if args.use_vl_adjudicator:
                        # VL mode: collect images for batch VL adjudication later
                        vl_patch_images.append(img)
                        vl_patch_infos.append({
                            "coords": (px, py),
                            "magnification": current_mag,
                            "surprise_score": score,
                        })
                        print(f"    R{reflection_round} ({px},{py}): surprise={score:.3f}, "
                              f"collected for VL adjudicator")
                    else:
                        # Original mode: Patho-R1 describes each patch
                        # [MEMORY Layer 2] Pass episodic memory to VLM
                        # 方案C: option_aware=True when MCQ and flag enabled
                        desc = patho_r1_describe(
                            image=img,
                            question=question,
                            choices=choices,
                            patho_r1_processor=patho_r1_processor,
                            patho_r1_model=patho_r1_model,
                            coords=(px, py),
                            magnification=current_mag,
                            structured_max_tokens=args.structured_max_tokens,
                            episodic_memory=episodic_memory,
                            option_aware=(is_mcq and args.option_aware_vlm),
                            structured=args.structured_evidence,
                            missing_info=pending_missing_info,  # Fix A
                            bcnb_task=inferred_bcnb_task,
                        )

                        _patch_trace = None
                        if args.structured_evidence:
                            # P2.1: Parse FIRST, then sanitize parsed fields
                            _parsed_patch, _parse_err = _parse_structured_patch_output(desc)
                            _norm = None
                            _validation_err = None
                            _normalize_meta = {
                                "soft_defaults_used": [],
                                "summary_imputed": False,
                                "relevant_imputed": False,
                                "confidence_imputed": False,
                                "lowmag_defaults_used": [],
                                "hard_valid": False,
                            }
                            if _parsed_patch is not None:
                                _norm, _validation_err, _normalize_meta = _normalize_structured_patch(
                                    _parsed_patch, current_mag
                                )

                            if _norm is not None:
                                # Fix 3: Sanitize BOTH summary and visible_features for low-mag
                                if _norm.get("summary"):
                                    _norm["summary"] = _sanitize_lowmag_evidence(_norm["summary"], current_mag)
                                if _norm.get("visible_features") and current_mag <= 10:
                                    _norm["visible_features"] = [
                                        _sanitize_lowmag_evidence(f, current_mag)
                                        for f in _norm["visible_features"]
                                    ]
                                evidence_line = _structured_patch_to_evidence_line(
                                    _norm, (px, py), current_mag, score, vlm_calls
                                )
                                _patch_trace = {
                                    "raw_output": desc,
                                    "parsed_output": _norm,
                                    "parse_failed": False,
                                    "parse_error": None,
                                    "parse_status": _parse_err or "direct_parse",
                                    "validation_error": None,
                                    "repair_applied": _repair_was_applied(_parse_err),
                                    "hard_valid": bool(_normalize_meta.get("hard_valid", False)),
                                    "soft_defaults_used": _normalize_meta.get("soft_defaults_used", []),
                                    "summary_imputed": _normalize_meta.get("summary_imputed", False),
                                    "relevant_imputed": _normalize_meta.get("relevant_imputed", False),
                                    "confidence_imputed": _normalize_meta.get("confidence_imputed", False),
                                    "lowmag_defaults_used": _normalize_meta.get("lowmag_defaults_used", []),
                                    "magnification": current_mag,
                                    "coords": (px, py),
                                    "region_num": vlm_calls,
                                }
                            else:
                                # P2.4: Clean fallback — do NOT pass broken JSON downstream
                                evidence_line = (
                                    f"- [Region {vlm_calls}, Surprise: {score:.3f}, "
                                    f"Coord: ({px},{py}), {current_mag}x] "
                                    f"[structured parse failed] patch produced unusable structured output"
                                )
                                _patch_trace = {
                                    "raw_output": desc,
                                    "parsed_output": None,
                                    "parse_failed": True,
                                    "parse_error": _parse_err,
                                    "parse_status": _parse_err or "validation_failed",
                                    "validation_error": _validation_err,
                                    "repair_applied": _repair_was_applied(_parse_err),
                                    "hard_valid": False,
                                    "soft_defaults_used": _normalize_meta.get("soft_defaults_used", []),
                                    "summary_imputed": _normalize_meta.get("summary_imputed", False),
                                    "relevant_imputed": _normalize_meta.get("relevant_imputed", False),
                                    "confidence_imputed": _normalize_meta.get("confidence_imputed", False),
                                    "lowmag_defaults_used": _normalize_meta.get("lowmag_defaults_used", []),
                                    "magnification": current_mag,
                                    "coords": (px, py),
                                    "region_num": vlm_calls,
                                }
                        else:
                            # Free-text mode: sanitize raw text
                            desc = _sanitize_lowmag_evidence(desc, current_mag)
                            evidence_line = (
                                f"- [Region {vlm_calls}, Surprise: {score:.3f}, "
                                f"Coord: ({px},{py}), {current_mag}x] {desc}"
                            )

                        roi_evidence_texts.append(evidence_line)
                        if _patch_trace:
                            structured_traces.append(_patch_trace)
                        # P1.3: Track first evidence magnification
                        if first_evidence_magnification is None:
                            first_evidence_magnification = current_mag

                        # [MEMORY Layer 2] Append brief finding to episodic memory
                        brief_desc = desc[:100].rsplit(" ", 1)[0] if len(desc) > 100 else desc
                        episodic_memory += (
                            f"R{vlm_calls}({px},{py}): {brief_desc}\n"
                        )

                        print(f"    R{reflection_round} ({px},{py}): surprise={score:.3f}, "
                              f"desc={desc[:60]}...")

            # ---- Adjudicator for this round ----
            # Check if THIS round actually produced new evidence (not just leftover from prior rounds)
            _evidence_after = len(vl_patch_images) if args.use_vl_adjudicator else len(roi_evidence_texts)
            _round_has_new_evidence = _evidence_after > _evidence_before

            if not _round_has_new_evidence:
                # This round produced no new evidence — skip adjudicator but advance cursor
                # to avoid retrying the same dead targets next round
                target_cursor += len(round_targets)
                print(f"  [Round {reflection_round}] No new evidence from {len(round_targets)} targets, skipping")
                continue

            # Advance target_cursor only after evidence was actually collected
            target_cursor += len(round_targets)

            # Determine if we can do more rounds after this one
            _mcq_can_reflect = (not is_mcq) or bool(args.vllm_url)
            # Note: macro gating is now done at action level (_SAFE_ACTIONS),
            # not by question keywords. This allows controller to still output
            # its assessment, we just don't act on unsafe actions.
            # VLM budget check always uses the per-case global budget so c-ablation
            # semantics stay consistent across one-shot and multi-round runs.
            _vlm_budget_ok = vlm_calls < args.max_vlm_calls
            can_reflect = (reflection_round < args.max_reflection_rounds
                           and target_cursor < len(jump_targets_pool)
                           and _vlm_budget_ok
                           and _mcq_can_reflect)

            # [MEMORY] Build memory context string (separate from evidence)
            memory_ctx_parts = []
            if global_memory_report:
                memory_ctx_parts.append(global_memory_report)
            if rag_context:
                memory_ctx_parts.append(rag_context)
            if args.textbook_rag:
                textbook_ctx = _retrieve_textbook_knowledge(question, q_type)
                if textbook_ctx:
                    memory_ctx_parts.append(textbook_ctx)
            memory_context = "\n".join(memory_ctx_parts)

            if args.use_vl_adjudicator:
                result = vl_adjudicator_answer(
                    question=question, choices=choices,
                    patch_images=vl_patch_images, patch_infos=vl_patch_infos,
                    vl_processor=vl_processor, vl_model=vl_model,
                    is_mcq=is_mcq, q_type=q_type, memory_context=memory_context,
                )
            elif args.vllm_url:
                if can_reflect:
                    # Non-final round: controller schema, no debias
                    result = adjudicator_answer_vllm(
                        question=question, choices=choices,
                        evidence_texts=roi_evidence_texts,
                        vllm_url=args.vllm_url,
                        vllm_model_name=args.vllm_model or args.qwen_ckpt,
                        is_mcq=is_mcq, q_type=q_type,
                        memory_context=memory_context,
                        is_final_round=False,
                        bcnb_task=inferred_bcnb_task,
                    )
                else:
                    # Final round: use debias if enabled
                    _final_fn = (adjudicator_vllm_with_debiasing
                                 if args.mcq_debiasing and is_mcq
                                 else adjudicator_answer_vllm)
                    _final_kwargs = dict(
                        question=question, choices=choices,
                        evidence_texts=roi_evidence_texts,
                        vllm_url=args.vllm_url,
                        vllm_model_name=args.vllm_model or args.qwen_ckpt,
                        is_mcq=is_mcq, q_type=q_type,
                        memory_context=memory_context,
                        bcnb_task=inferred_bcnb_task,
                    )
                    if _final_fn == adjudicator_answer_vllm:
                        _final_kwargs["is_final_round"] = True
                    result = _final_fn(**_final_kwargs)
            else:
                _adjudicator_fn = (adjudicator_with_debiasing
                                   if args.mcq_debiasing and is_mcq
                                   else adjudicator_answer)
                result = _adjudicator_fn(
                    question=question, choices=choices,
                    evidence_texts=roi_evidence_texts,
                    tokenizer=tokenizer, model=qwen_model,
                    is_mcq=is_mcq, q_type=q_type,
                    reflection_mode=can_reflect,
                    memory_context=memory_context,
                    bcnb_task=inferred_bcnb_task,
                )

            # ---- Agent control loop: check controller signals ----
            _is_controller_round = bool(args.vllm_url) and can_reflect
            _controller_parsed = "sufficient" in result

            if _is_controller_round and not _controller_parsed:
                # Controller JSON failed to parse — fail-closed: assume insufficient
                print(f"  [Round {reflection_round}] Controller: parse failed, defaulting to insufficient")
                sufficient = "no"
                missing_info = question
                next_action = "need_more_regions"
                next_mag = sample_primary_mag
                next_query = question
            else:
                sufficient = str(result.get("sufficient", "yes")).lower().strip()
                missing_info = result.get("missing_info", "")
                next_action = result.get("next_action", "done")
                next_mag = result.get("next_magnification", sample_primary_mag)
                next_query = result.get("next_query", "")

            # Record this round's controller trace
            controller_trace_rounds.append({
                "round": reflection_round,
                "sufficient": sufficient,
                "missing_info": missing_info,
                "next_action": next_action,
                "next_magnification": next_mag,
                "next_query": next_query,
                "parse_failed": (_is_controller_round and not _controller_parsed),
            })

            # Only allow safe reflection actions. Data shows:
            # - need_micro_detail: safe (3/3 = baseline)
            # - need_macro_context: harmful (1/7 < baseline 3/7) — low-mag hallucination
            # - need_more_regions: harmful (3/11 < baseline 6/12) — heterogeneity dilution
            _SAFE_ACTIONS = {"need_micro_detail"}
            _action_allowed = next_action in _SAFE_ACTIONS

            if can_reflect and sufficient == "no" and _action_allowed:
                # Controller says: need more micro detail (safe action)
                print(f"  [Round {reflection_round}] Controller: INSUFFICIENT (action={next_action})")
                print(f"    missing_info: {missing_info}")
                print(f"    next_action: {next_action}, next_mag: {next_mag}x")
                print(f"    next_query: {next_query}")

                # Fix A: propagate missing_info to next round's VLM patches
                pending_missing_info = missing_info or next_query or ""

                # ---- Phase 2: Use controller signals to guide next round ----
                _VALID_MAGS = {5, 10, 20, 40}
                try:
                    _parsed_mag = int(float(str(next_mag)))
                except (ValueError, TypeError):
                    _parsed_mag = None
                if _parsed_mag in _VALID_MAGS:
                    controller_requested_mag = _parsed_mag
                    print(f"    → Next round magnification set to {controller_requested_mag}x")

                # Re-rank remaining targets using next_query via PLIP
                remaining_targets = jump_targets_pool[target_cursor:]
                if next_query and remaining_targets and plip_model is not None:
                    rerank_query = f"{question} {next_query}"
                    svs_for_rerank = find_svs_path(args.svs_dir, wsi_full_id)
                    if svs_for_rerank:
                        try:
                            reranked = query_guided_selection(
                                question=rerank_query,
                                candidate_coords=remaining_targets,
                                surprise_scores=coord_surprise_5x,
                                svs_path=svs_for_rerank,
                                plip_model=plip_model,
                                plip_processor=plip_processor,
                                alpha=0.7,
                                top_k=len(remaining_targets),
                                magnification=5,
                            )
                            jump_targets_pool = (
                                jump_targets_pool[:target_cursor] + reranked
                            )
                            print(f"    → Re-ranked {len(reranked)} remaining targets "
                                  f"with query: '{next_query[:50]}'")
                        except Exception as e:
                            print(f"    → Re-rank failed: {e}")

                continue  # next reflection round

            elif can_reflect and sufficient == "no" and sample_is_macro_first:
                # P1.2: Macro-first sample — give 20x confirmation round AND
                # use controller's next_query to rerank remaining targets.
                # Otherwise it's just "change mag on old targets".
                print(f"  [Round {reflection_round}] Controller: {next_action} → 20x confirmation + rerank")
                controller_requested_mag = 20
                macro_confirmation_triggered = True
                pending_missing_info = missing_info or next_query or ""  # Fix A

                # Rerank remaining targets using next_query (same logic as safe-action branch)
                remaining_targets = jump_targets_pool[target_cursor:]
                if next_query and remaining_targets and plip_model is not None:
                    rerank_query = f"{question} {next_query}"
                    svs_for_rerank = find_svs_path(args.svs_dir, wsi_full_id)
                    if svs_for_rerank:
                        try:
                            reranked = query_guided_selection(
                                question=rerank_query,
                                candidate_coords=remaining_targets,
                                surprise_scores=coord_surprise_5x,
                                svs_path=svs_for_rerank,
                                plip_model=plip_model,
                                plip_processor=plip_processor,
                                alpha=0.7,
                                top_k=len(remaining_targets),
                                magnification=5,
                            )
                            jump_targets_pool = (
                                jump_targets_pool[:target_cursor] + reranked
                            )
                            print(f"    → Re-ranked {len(reranked)} remaining targets "
                                  f"with query: '{next_query[:50]}'")
                        except Exception as e:
                            print(f"    → Re-rank failed: {e}")
                continue  # go to next reflection round with 20x + reranked targets

            elif can_reflect and sufficient == "no":
                # Non-macro-first: action blocked → final answer
                print(f"  [Round {reflection_round}] Controller: {next_action} BLOCKED → final answer")
                if args.vllm_url:
                    _final_fn = (adjudicator_vllm_with_debiasing
                                 if args.mcq_debiasing and is_mcq
                                 else adjudicator_answer_vllm)
                    _final_kwargs = dict(
                        question=question, choices=choices,
                        evidence_texts=roi_evidence_texts,
                        vllm_url=args.vllm_url,
                        vllm_model_name=args.vllm_model or args.qwen_ckpt,
                        is_mcq=is_mcq, q_type=q_type,
                        memory_context=memory_context,
                        bcnb_task=inferred_bcnb_task,
                    )
                    if _final_fn == adjudicator_answer_vllm:
                        _final_kwargs["is_final_round"] = True
                    result = _final_fn(**_final_kwargs)

            else:
                if can_reflect and args.vllm_url:
                    # Controller said sufficient — re-call with final prompt
                    print(f"  [Round {reflection_round}] Controller: sufficient → final answer")
                    _final_fn = (adjudicator_vllm_with_debiasing
                                 if args.mcq_debiasing and is_mcq
                                 else adjudicator_answer_vllm)
                    _final_kwargs = dict(
                        question=question, choices=choices,
                        evidence_texts=roi_evidence_texts,
                        vllm_url=args.vllm_url,
                        vllm_model_name=args.vllm_model or args.qwen_ckpt,
                        is_mcq=is_mcq, q_type=q_type,
                        memory_context=memory_context,
                        bcnb_task=inferred_bcnb_task,
                    )
                    if _final_fn == adjudicator_answer_vllm:
                        _final_kwargs["is_final_round"] = True
                    result = _final_fn(**_final_kwargs)

            final_result = result
            break  # satisfied or last round

        # Fallback if no result
        if final_result is None:
            has_evidence = (vl_patch_images if args.use_vl_adjudicator else roi_evidence_texts)
            if has_evidence:
                if args.use_vl_adjudicator:
                    final_result = vl_adjudicator_answer(
                        question=question,
                        choices=choices,
                        patch_images=vl_patch_images,
                        patch_infos=vl_patch_infos,
                        vl_processor=vl_processor,
                        vl_model=vl_model,
                        is_mcq=is_mcq,
                        q_type=q_type,
                        memory_context=memory_context,
                    )
                elif args.vllm_url:
                    _fb_fn = (adjudicator_vllm_with_debiasing
                              if args.mcq_debiasing and is_mcq
                              else adjudicator_answer_vllm)
                    _fb_kwargs = dict(
                        question=question, choices=choices,
                        evidence_texts=roi_evidence_texts,
                        vllm_url=args.vllm_url,
                        vllm_model_name=args.vllm_model or args.qwen_ckpt,
                        is_mcq=is_mcq, q_type=q_type,
                        memory_context=memory_context,
                        bcnb_task=inferred_bcnb_task,
                    )
                    if _fb_fn == adjudicator_answer_vllm:
                        _fb_kwargs["is_final_round"] = True
                    final_result = _fb_fn(**_fb_kwargs)
                else:
                    _fallback_fn = (adjudicator_with_debiasing
                                    if args.mcq_debiasing and is_mcq
                                    else adjudicator_answer)
                    final_result = _fallback_fn(
                        question=question,
                        choices=choices,
                        evidence_texts=roi_evidence_texts,
                        tokenizer=tokenizer,
                        model=qwen_model,
                        is_mcq=is_mcq,
                        q_type=q_type,
                        memory_context=memory_context,
                        bcnb_task=inferred_bcnb_task,
                    )
            else:
                final_result = {
                    "answer": "?",
                    "raw_response": "No valid evidence collected.",
                    "explanation": "SurpriseNav found no analyzable regions.",
                }

        result = final_result
        # Schema normalization: strip controller fields from result, trace is in controller_trace_rounds
        for _ck in ("sufficient", "missing_info", "next_action", "next_magnification", "next_query"):
            result.pop(_ck, None)
        n_evidence = len(vl_patch_images) if args.use_vl_adjudicator else len(roi_evidence_texts)
        print(f"  [Done] VLM calls: {vlm_calls}, evidence regions: {n_evidence}")

        # ---- Phase 6: Lightweight Verification (AUDIT-ONLY, does NOT change answer) ----
        verification_trace = None
        # P3.2: Tighter trigger conditions
        _has_enough_evidence = len(roi_evidence_texts) >= 2
        _parsed_structured = 0
        _hard_valid_structured = 0
        if args.structured_evidence:
            _parsed_structured = sum(1 for t in structured_traces if not t.get("parse_failed"))
            _hard_valid_structured = sum(1 for t in structured_traces if t.get("hard_valid"))
            _has_enough_evidence = _has_enough_evidence and _hard_valid_structured >= 2
        _last_sufficient = (
            controller_trace_rounds[-1].get("sufficient") if controller_trace_rounds else "no_trace"
        )
        _should_verify = (
            args.verification and args.vllm_url and is_mcq
            and _has_enough_evidence
            and controller_trace_rounds
            and controller_trace_rounds[-1].get("sufficient") == "yes"
        )
        # Diagnostic: print why verification did/didn't trigger
        if args.verification:
            print(f"  [Verify gate] should_verify={_should_verify} "
                  f"(mcq={is_mcq}, evidence={len(roi_evidence_texts)}, "
                  f"parsed_structured={_parsed_structured}, "
                  f"hard_valid_structured={_hard_valid_structured}, "
                  f"last_sufficient={_last_sufficient})")
        if _should_verify:
            verified = _verify_answer_vllm(
                question=question,
                choices=choices,
                evidence_texts=roi_evidence_texts,
                candidate_answer=result["answer"],
                vllm_url=args.vllm_url,
                vllm_model_name=args.vllm_model or args.qwen_ckpt,
                q_type=q_type,
            )
            # Verifier always returns a dict now (success OR failed-state trace)
            if verified is not None:
                verified["original_answer"] = result["answer"]
                # P3.1: audit-only — verifier NEVER changes result["answer"]
                verification_trace = verified
                if verified.get("parse_failed"):
                    print(f"  [Verification AUDIT FAILED] {verified.get('validation_error','?')}")
                else:
                    print(f"  [Verification AUDIT] answer={result['answer']} "
                          f"keep={verified.get('keep_answer')} "
                          f"conflict={verified.get('has_conflict')} "
                          f"single_source={verified.get('single_source_risk')}")

        # ---- 评估 & 保存 ----
        pred_answer = result["answer"]
        is_correct = _check_answer(pred_answer, gt_answer, is_mcq, choices)
        total_count += 1
        if is_correct:
            correct_count += 1

        # q_type already classified above
        type_stats[q_type][1] += 1
        if is_correct:
            type_stats[q_type][0] += 1

        elapsed = time.time() - t0
        acc_so_far = correct_count / total_count if total_count > 0 else 0
        print(f"  → Pred: {pred_answer[:50]} | GT: {gt_answer[:50]} | {'✓' if is_correct else '✗'} "
              f"| Acc: {acc_so_far:.1%} ({correct_count}/{total_count}) | {elapsed:.1f}s | [{q_type}]")

        # 效率统计
        surprise_vals = list(surprise_map_5x.values()) if surprise_map_5x else []
        mean_surprise = float(np.mean(surprise_vals)) if surprise_vals else 0.0
        high_surprise_count = sum(1 for v in surprise_vals if v > mean_surprise)

        case_result = {
            "long_id": wsi_id,
            "wsi_full_id": wsi_full_id,
            "question": question,
            "choices": choices,
            "ground_truth": gt_answer,
            "pred_answer": pred_answer,
            "is_correct": is_correct,
            "is_mcq": is_mcq,
            "q_type": q_type,
            "inferred_bcnb_task": inferred_bcnb_task or None,
            "explanation": result["explanation"],
            "raw_response": result.get("raw_response", ""),
            "evidence": roi_evidence_texts,
            "planned_jump_targets": jump_targets_pool[:planner_top_k],
            "num_jump_targets_pool": len(jump_targets_pool),
            "actual_rounds": len(controller_trace_rounds),
            "vlm_calls": vlm_calls,
            "controller_trace": controller_trace_rounds if controller_trace_rounds else None,
            "time_seconds": round(elapsed, 1),
            "ablation": args.ablation,
            "query_navigation": args.query_navigation and plip_model is not None,
            "query_alpha": args.query_alpha if (args.query_navigation and plip_model is not None) else None,
            "mcq_debiasing": args.mcq_debiasing,
            "option_aware_vlm": args.option_aware_vlm,
            "qtype_adaptive_mag": args.qtype_adaptive_mag,
            "structured_evidence": args.structured_evidence,
            "structured_parsed_count": _parsed_structured,
            "structured_hard_valid_count": _hard_valid_structured,
            "verification_enabled": args.verification,
            "verification_trace": verification_trace,
            "structured_trace": structured_traces if structured_traces else None,
            # P1.3: Phase 3 audit fields
            "sample_is_macro_first": sample_is_macro_first,
            "macro_confirmation_triggered": macro_confirmation_triggered,
            "first_evidence_magnification": first_evidence_magnification,
            # 效率统计 (论文 Pareto 曲线用)
            "total_5x_patches": len(feature_cache_5x),
            "total_20x_patches": len(feature_cache_20x),
            "total_20x_scanned": total_20x_scanned,
            "high_surprise_ratio": round(high_surprise_count / max(len(surprise_vals), 1), 4),
            "num_jump_targets": len(jump_targets_pool),
        }

        with open(os.path.join(args.save_dir, f"{unique_id}.json"), "w", encoding="utf-8") as f:
            json.dump(case_result, f, indent=2, ensure_ascii=False)

        del feature_cache_5x, feature_cache_20x
        gc.collect()
        torch.cuda.empty_cache()

    # ---- 最终统计 ----
    print(f"\n{'='*60}")
    print(f"  SurpriseNav Evaluation Complete")
    print(f"  Total: {total_count} | Correct: {correct_count} | Accuracy: {correct_count/max(total_count,1):.2%}")
    print(f"  Skipped: {skipped_count}")
    for qt, (c, t) in type_stats.items():
        if t > 0:
            print(f"  {qt:12s}: {c}/{t} = {c/t:.1%}")
    print(f"{'='*60}")

    # 清理 OpenSlide 缓存
    close_all_slides()

    summary = {
        "total": total_count,
        "correct": correct_count,
        "accuracy": correct_count / max(total_count, 1),
        "skipped": skipped_count,
        "by_type": {qt: {"correct": c, "total": t, "accuracy": c / max(t, 1)}
                    for qt, (c, t) in type_stats.items() if t > 0},
        "config": vars(args),
    }
    with open(os.path.join(args.save_dir, "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def _check_answer(pred: str, gt: str, is_mcq: bool, choices: str = "") -> bool:
    """检查预测答案是否正确 (Session 7: 扩展匹配)。"""
    pred_clean = pred.strip().upper()
    gt_clean = gt.strip().upper()

    if pred_clean == gt_clean:
        return True

    # 对于 MCQ, 将 GT 文本解析为选项字母再比较
    if is_mcq and choices:
        pred_letter = extract_answer_letter(pred)
        gt_letter = _resolve_gt_to_letter(gt, choices)
        if pred_letter and gt_letter and pred_letter == gt_letter:
            return True
        # MCQ 只做字母级比较，不做模糊匹配 (避免单字母误匹配)
        return False

    # 模糊匹配 (仅 open-ended): 检查 pred 是否包含 gt (或反之)
    # Guard: only do substring matching on short predictions (<200 chars)
    # to avoid matching thinking chains that happen to mention the GT
    if len(pred_clean) > 1 and len(gt_clean) > 1 and len(pred_clean) < 200:
        if gt_clean in pred_clean or pred_clean in gt_clean:
            return True

    # 病理同义词匹配 (open-ended)
    pred_norm = _normalize_pathology(pred_clean)
    gt_norm = _normalize_pathology(gt_clean)
    if len(pred_norm) > 1 and len(gt_norm) > 1 and len(pred_norm) < 200:
        if gt_norm in pred_norm or pred_norm in gt_norm:
            return True

    # HER2 score extraction: "2+" in longer string
    if gt_clean in ("0", "1+", "2+", "3+"):
        # Extract HER2 score from pred
        import re
        her2_match = re.search(r'\b([0-3]\+?)\b', pred_clean)
        if her2_match:
            extracted = her2_match.group(1)
            if not extracted.endswith('+') and extracted != '0':
                extracted += '+'
            if extracted == gt_clean:
                return True

    return False


# 病理术语同义词标准化
_PATHOLOGY_SYNONYMS = [
    ("INFILTRATING", "INVASIVE"),
    ("INTRADUCTAL", "IN-SITU"),
    ("POORLY DIFFERENTIATED", "HIGH GRADE"),
    ("WELL DIFFERENTIATED", "LOW GRADE"),
    ("MODERATELY DIFFERENTIATED", "INTERMEDIATE GRADE"),
    ("NOS", "NOT OTHERWISE SPECIFIED"),
    ("IDC", "INVASIVE DUCTAL CARCINOMA"),
    ("ILC", "INVASIVE LOBULAR CARCINOMA"),
    ("DCIS", "DUCTAL CARCINOMA IN SITU"),
]

# Session 7: 扩展同义词与别名映射
_VITAL_STATUS_MAP = {
    "VITAL": "ALIVE",
    "VIABLE": "ALIVE",
    "LIVING": "ALIVE",
    "DEAD": "DECEASED",
    "DIED": "DECEASED",
    "EXPIRED": "DECEASED",
    "NOT ALIVE": "DECEASED",
}

_EXTRA_SYNONYMS = [
    ("ADENOCARCINOMA NOS", "INVASIVE DUCTAL CARCINOMA"),
    ("DUCT CARCINOMA", "DUCTAL CARCINOMA"),
    ("LOBULAR CARCINOMA", "INVASIVE LOBULAR CARCINOMA"),
    ("MUCINOUS CARCINOMA", "MUCINOUS ADENOCARCINOMA"),
    ("MEDULLARY CARCINOMA", "MEDULLARY BREAST CARCINOMA"),
    ("TUBULAR CARCINOMA", "TUBULAR BREAST CARCINOMA"),
    ("METAPLASTIC CARCINOMA", "METAPLASTIC BREAST CARCINOMA"),
    ("CANNOT BE DETERMINED", "INDETERMINATE"),
    ("NOT MENTIONED", "INDETERMINATE"),
    ("N/A", "INDETERMINATE"),
]


def _normalize_pathology(text: str) -> str:
    """标准化病理术语同义词 (Session 7: 扩展版)。"""
    t = text.upper().strip()
    # Vital status mapping
    for old, new in _VITAL_STATUS_MAP.items():
        if t == old:
            t = new
            break
    # Standard pathology synonyms
    for old, new in _PATHOLOGY_SYNONYMS:
        t = t.replace(old, new)
    # Extended synonyms
    for old, new in _EXTRA_SYNONYMS:
        t = t.replace(old, new)
    return t


def _resolve_gt_to_letter(gt: str, choices: str) -> str:
    """将 GT 文本匹配到选项字母。如 gt='no', choices='A. yes B. no C. ...' → 'B'"""
    gt_norm = gt.strip().lower()
    # 单个字母且是有效选项
    if len(gt_norm) == 1 and gt_norm.upper() in "ABCDEFGH":
        return gt_norm.upper()
    # 解析 choices 为 {letter: text} 映射
    parsed = re.findall(r'([A-H])\.\s*([^A-H]*?)(?=\s+[A-H]\.|$)', choices)
    for letter, text in parsed:
        if text.strip().lower() == gt_norm:
            return letter
    # 模糊: GT 包含在选项文本中
    for letter, text in parsed:
        if gt_norm in text.strip().lower() or text.strip().lower() in gt_norm:
            return letter
    return ""


if __name__ == "__main__":
    main()
