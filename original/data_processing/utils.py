"""
Data Processing Utilities
==========================
WSI-VQA 数据集的加载与处理。

数据格式 (WsiVQA_test.json):
  [
    {"Id": "TCGA-XX-0001", "Question": "...", "Choice": ["A", "B", "C", "D"], "Answer": "..."},
    {"Id": "TCGA-XX-0002", "Question": "...", "Answer": "..."},  # 无 Choice = 开放题
    ...
  ]
"""

import os
import json
import hashlib
import re
from typing import List, Dict, Optional
from PIL import Image


def load_all_vqa_pairs(
    questions_file: str,
    dataset_name: str = "wsi_vqa",
    image_dir: Optional[str] = None,
) -> List[Dict]:
    """
    加载 WSI-VQA 数据集的所有 QA 对。
    自动适配字段名差异 (大小写、不同 key 名)。
    """
    with open(questions_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    if isinstance(raw_data, list):
        items = raw_data
    elif isinstance(raw_data, dict):
        for key in ['data', 'questions', 'items', 'test', 'samples']:
            if key in raw_data:
                items = raw_data[key]
                break
        else:
            items = list(raw_data.values())[0] if raw_data else []
    else:
        items = []

    pairs = []
    for item in items:
        # 兼容多种字段名 (大小写)
        long_id = (item.get('Id') or item.get('long_id') or item.get('slide_id')
                   or item.get('wsi_id') or item.get('image_id', ''))
        question = item.get('Question') or item.get('question', '')

        # Choice 可能是 list 或 string, 也可能不存在 (开放题)
        choices_raw = item.get('Choice') or item.get('choices') or item.get('options') or item.get('choice')
        if isinstance(choices_raw, list) and len(choices_raw) > 0:
            choices = ' '.join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices_raw)])
            is_mcq = True
        elif isinstance(choices_raw, str) and choices_raw.strip():
            choices = choices_raw
            is_mcq = True
        else:
            choices = ''
            is_mcq = False

        answer = item.get('Answer') or item.get('answer') or item.get('ground_truth') or item.get('label', '')

        pairs.append({
            'long_id': str(long_id),
            'question': question,
            'choices': choices,
            'answer': str(answer),
            'is_mcq': is_mcq,
        })

    print(f"Loaded {len(pairs)} VQA pairs from {questions_file}")
    mcq_count = sum(1 for p in pairs if p['is_mcq'])
    print(f"  MCQ: {mcq_count}, Open-ended: {len(pairs) - mcq_count}")
    return pairs


def make_unique_id(long_id: str, question: str) -> str:
    """生成唯一的 case ID (用于避免重复处理)"""
    raw = f"{long_id}_{question}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def load_image(image_path: str) -> Image.Image:
    """加载图像为 PIL Image"""
    return Image.open(image_path).convert("RGB")


def get_patch_fullpath(patch_root: str, wsi_id: str, patch_name: str) -> str:
    """
    构建 patch 图像的完整路径。
    
    尝试多种目录结构:
      - {patch_root}/{wsi_id}/{patch_name}
      - {patch_root}/{wsi_id}/patches/{patch_name}
      - {patch_root}/{wsi_id}/{stem}.png  (如果 patch_name 是 .npy)
    """
    stem = os.path.splitext(patch_name)[0]
    
    candidates = [
        os.path.join(patch_root, wsi_id, patch_name),
        os.path.join(patch_root, wsi_id, f"{stem}.png"),
        os.path.join(patch_root, wsi_id, f"{stem}.jpg"),
        os.path.join(patch_root, wsi_id, "patches", f"{stem}.png"),
        os.path.join(patch_root, wsi_id, "patches", f"{stem}.jpg"),
    ]
    
    for c in candidates:
        if os.path.exists(c):
            return c
    
    # fallback: 返回最可能的路径 (即使不存在)
    return os.path.join(patch_root, wsi_id, f"{stem}.png")


def extract_answer_letter(raw_text: str, valid_choices: str = "ABCDEFGH",
                          choices_text: str = "") -> str:
    """
    分层回退答案提取：
    Layer 1: 从文本中提取最后一个完整 JSON 的 "answer" 字段
    Layer 2: 在末尾 1500 字符中找显式承诺 (final answer, answer is, therefore)
    Layer 3: 选项文本→字母映射 (如末尾出现 "70mm" → 映射为 C)
    Layer 4: 仅短文本允许宽松字母 fallback
    """
    import re
    text = raw_text.strip()

    # === Layer 1: JSON extraction (last JSON object in text) ===
    # Find all JSON-like objects and take the last one
    json_matches = list(re.finditer(r'\{[^{}]*"answer"[^{}]*\}', text))
    if json_matches:
        last_json_str = json_matches[-1].group()
        try:
            import json
            parsed = json.loads(last_json_str)
            ans = str(parsed.get("answer", "")).strip().upper()
            if len(ans) == 1 and ans in valid_choices:
                return ans
        except Exception:
            pass

    # === Layer 2: Explicit commitment in tail (last 1500 chars) ===
    tail = text[-1500:] if len(text) > 1500 else text
    commitment_patterns = [
        r'"answer"\s*:\s*"([A-H])"',                # JSON fragment
        r'[Ff]inal\s+[Aa]nswer[:\s]+([A-H])\b',     # "final answer: C"
        r'[Aa]nswer\s+is\s+(?:\w+\s+){0,3}([A-H])\b',  # "answer is [therefore] C"
        r'[Cc]orrect\s+[Aa]nswer[:\s]+(?:\w+\s+){0,2}([A-H])\b',  # "correct answer is C"
        r'[Tt]herefore[,:\s]+([A-H])\b',             # "Therefore, C"
        r'[Ss]elect(?:ed|ing)?\s+([A-H])\b',         # "select C"
        r'[Aa]nswer[:\s]+([A-H])\b',                 # "Answer: A"
        r'\*\*([A-H])\*\*',                          # **A**
    ]
    for pattern in commitment_patterns:
        matches = re.findall(pattern, tail)
        valid = [m for m in matches if m in valid_choices]
        if valid:
            return valid[-1]  # last occurrence in tail = final decision

    # === Layer 3: Choice text → letter mapping (e.g., "70mm" → C) ===
    if choices_text and len(text) > 200:
        parsed_choices = re.findall(r'([A-H])\.\s*([^A-H]*?)(?=\s+[A-H]\.|$)', choices_text)
        tail_lower = tail.lower()
        # Check which choice texts appear in the tail
        found = []
        for letter, choice_val in parsed_choices:
            if letter not in valid_choices:
                continue
            # Match the choice value (e.g., "70mm", "lobular carcinoma")
            if choice_val.strip().lower() in tail_lower:
                found.append(letter)
        if len(found) == 1:
            return found[0]  # unique match

    # === Layer 4: Short text loose fallback ===
    if len(text) < 200:
        head_match = re.match(r'^([A-H])\b', text)
        if head_match and head_match.group(1) in valid_choices:
            return head_match.group(1)
        dot_match = re.search(r'\b([A-H])\.\s', text)
        if dot_match and dot_match.group(1) in valid_choices:
            return dot_match.group(1)
        for char in text:
            if char in valid_choices:
                return char

    return "?"
