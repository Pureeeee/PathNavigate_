"""
Surprise-Guided Navigation
============================
5x 全局扫描 → 惊讶度热图 → NMS 跳跃目标提取

修复记录:
  [FIX-1] 使用 compute_and_update() 替代双次前向 (性能翻倍)
  [FIX-2] 热图构建: 更鲁棒的网格对齐, 处理非均匀间距
  [FIX-3] NMS: 增加最低惊讶度阈值过滤, 避免选到噪声
  [FIX-4] 增加 surprise_map 返回原始坐标→惊讶度的映射
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter
from data_processing.feature_utils import extract_coords_from_name


def generate_surprise_heatmap(feature_cache, patch_names, yaad_memory, device="cuda"):
    """
    用 Yaad 记忆模块扫描所有 patch, 生成惊讶度热图。
    
    Args:
        feature_cache: dict, patch_name → numpy array (D,)
        patch_names: list of patch name strings
        yaad_memory: YaadMemory instance (已 reset)
        device: "cuda" or "cpu"
    
    Returns:
        surprise_map: dict, patch_name → surprise_score
        coord_surprise_map: dict, (x,y) → surprise_score (用于 20x 映射)
        heatmap: np.ndarray, 2D 热图 (用于 NMS)
        grid_meta: tuple (x_min, y_min, step) 热图坐标系元信息
    """
    if not patch_names:
        return {}, {}, np.zeros((1, 1)), (0, 0, 1)

    # ---- 光栅扫描排序 (从上到下, 从左到右) ----
    sorted_patches = sorted(
        patch_names,
        key=lambda n: (extract_coords_from_name(n)[1], extract_coords_from_name(n)[0])
    )

    surprise_map = {}      # patch_name → score
    coord_surprise_map = {}  # (x,y) → score
    coords_data = []       # [(x, y, score), ...]

    for patch_name in sorted_patches:
        feat_np = feature_cache[patch_name]
        feat = torch.tensor(feat_np, dtype=torch.float32).to(device)

        # [FIX-7] L2 归一化: 使惊讶度反映语义方向差异而非范数差异
        feat = F.normalize(feat, p=2, dim=0)

        # [FIX-1] 单次前向: 计算惊讶度 + 更新记忆
        surprise = yaad_memory.compute_and_update(feat)

        surprise_map[patch_name] = surprise
        x, y = extract_coords_from_name(patch_name)
        coord_surprise_map[(x, y)] = surprise
        coords_data.append((x, y, surprise))

    # ---- 构建 2D 热图 (用于 NMS) ----
    heatmap, grid_meta = _build_heatmap(coords_data)

    return surprise_map, coord_surprise_map, heatmap, grid_meta


def _build_heatmap(coords_data):
    """
    [FIX-2] 更鲁棒的 2D 热图构建。
    处理非均匀间距: 自动推断网格步长。
    """
    if not coords_data:
        return np.zeros((1, 1)), (0, 0, 1)

    xs = [c[0] for c in coords_data]
    ys = [c[1] for c in coords_data]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    # 推断步长: 取所有相邻唯一 x 值的最小正差
    x_sorted = sorted(set(xs))
    if len(x_sorted) > 1:
        diffs = [x_sorted[i + 1] - x_sorted[i] for i in range(len(x_sorted) - 1)]
        step = min(d for d in diffs if d > 0)
    else:
        y_sorted = sorted(set(ys))
        if len(y_sorted) > 1:
            diffs = [y_sorted[i + 1] - y_sorted[i] for i in range(len(y_sorted) - 1)]
            step = min(d for d in diffs if d > 0)
        else:
            step = 1

    H = max(1, (y_max - y_min) // step + 1)
    W = max(1, (x_max - x_min) // step + 1)

    # 安全上限: 防止内存爆炸
    MAX_DIM = 5000
    if H > MAX_DIM or W > MAX_DIM:
        # 自适应降采样
        scale = max(H, W) / MAX_DIM
        step = int(step * scale) + 1
        H = max(1, (y_max - y_min) // step + 1)
        W = max(1, (x_max - x_min) // step + 1)

    heatmap = np.zeros((int(H), int(W)), dtype=np.float32)

    for x, y, s in coords_data:
        col = (x - x_min) // step
        row = (y - y_min) // step
        col = min(col, W - 1)
        row = min(row, H - 1)
        heatmap[int(row), int(col)] = max(heatmap[int(row), int(col)], s)

    return heatmap, (x_min, y_min, step)


def nms_jump_targets(heatmap, grid_meta, K=10, nms_window=3, min_surprise_percentile=50,
                     min_distance=0):
    """
    NMS 提取 Top-K 局部极大值作为跳跃目标。
    
    [FIX-3] 增加 min_surprise_percentile 过滤:
      只保留惊讶度 > p50 的点, 避免在全局低惊讶度时选到噪声。
    [FIX-6] 增加 min_distance 强制空间多样性:
      选中的目标之间需要至少 min_distance 像素的间距。
    
    Args:
        heatmap: 2D np.ndarray
        grid_meta: (x_min, y_min, step)
        K: 最多返回 K 个跳跃目标
        nms_window: NMS 邻域窗口大小
        min_surprise_percentile: 最低惊讶度百分位阈值
        min_distance: 跳跃目标之间的最小像素距离 (0=不限制)
    
    Returns:
        list of (orig_x, orig_y) 跳跃目标坐标 (原始坐标系)
    """
    if heatmap.max() == 0:
        return []

    # [FIX-3] 最低惊讶度阈值
    nonzero_vals = heatmap[heatmap > 0]
    if len(nonzero_vals) == 0:
        return []
    min_threshold = np.percentile(nonzero_vals, min_surprise_percentile)

    # NMS: 局部极大值检测
    local_max = maximum_filter(heatmap, size=nms_window)
    is_peak = (heatmap == local_max) & (heatmap >= min_threshold)

    peak_ys, peak_xs = np.where(is_peak)
    if len(peak_ys) == 0:
        return []

    peak_values = heatmap[peak_ys, peak_xs]

    # 按惊讶度降序排列所有候选
    sorted_indices = np.argsort(peak_values)[::-1]

    x_min, y_min, step = grid_meta
    jump_targets = []
    for idx in sorted_indices:
        if len(jump_targets) >= K:
            break
        orig_x = int(peak_xs[idx]) * step + x_min
        orig_y = int(peak_ys[idx]) * step + y_min

        # [FIX-6] 检查与已选目标的最小距离
        if min_distance > 0 and jump_targets:
            too_close = False
            for tx, ty in jump_targets:
                dist = ((orig_x - tx) ** 2 + (orig_y - ty) ** 2) ** 0.5
                if dist < min_distance:
                    too_close = True
                    break
            if too_close:
                continue

        jump_targets.append((orig_x, orig_y))

    return jump_targets
