"""
Feature & Coordinate Utilities
================================
处理 H5 特征文件加载、patch 名称 ↔ 坐标转换、跨尺度坐标映射。

数据格式说明:
  特征文件: H5 格式, 每个 WSI 一个文件
    - 'coords': shape (N, 2), level-0 像素坐标 (x, y)
    - 'features': shape (N, D), CONCH v1.5 特征 (D=768)
  
  5x 特征:  512px patch at 5x  → 覆盖 4096px at level-0, step=4096
  20x 特征: 512px patch at 20x → 覆盖 1024px at level-0, step=1024
  
  两个尺度共享 level-0 坐标系, 不需要缩放!
"""

import os
import re
import h5py
import numpy as np
from typing import List, Tuple, Dict, Optional
from PIL import Image


def find_h5_file_for_wsi(feature_dir: str, short_id: str) -> Optional[str]:
    """
    从短 TCGA ID (如 'TCGA-XX-0001') 找到对应的 H5 特征文件路径。
    H5 文件命名: TCGA-XX-0001-01Z-00-DX1.UUID.h5
    """
    if not os.path.isdir(feature_dir):
        return None
    # Release launcher safeguard for numeric BCNB identifiers. The archive's
    # prefix lookup below is retained for direct inspection and legacy runs.
    if os.environ.get("BCNB_EXACT_IDS") == "1" and short_id.isdecimal():
        exact = os.path.join(feature_dir, f"{short_id}.h5")
        return exact if os.path.isfile(exact) else None
    for fname in os.listdir(feature_dir):
        if fname.endswith('.h5') and fname.startswith(short_id):
            return os.path.join(feature_dir, fname)
    return None


def get_wsi_full_id_from_h5(feature_dir: str, short_id: str) -> Optional[str]:
    """
    从 H5 文件名提取完整 WSI ID (不含 .h5 后缀)。
    用于查找 patch 图像目录。
    """
    h5_path = find_h5_file_for_wsi(feature_dir, short_id)
    if h5_path is None:
        return None
    return os.path.splitext(os.path.basename(h5_path))[0]


def load_plip_feature_cache(feature_dir: str, wsi_id: str) -> Dict[str, np.ndarray]:
    """
    加载PLIP预提取特征 (从.npy文件目录)。
    PLIP特征格式: feature_dir/WSI_LONG_ID/x_y.npy, 每个文件shape=(512,)

    Returns:
        dict: patch_name → numpy array (512,)
        patch_name 格式: "patch_{x}_{y}"
    """
    # 找到匹配的WSI目录（短ID匹配长ID前缀）
    if not os.path.isdir(feature_dir):
        return {}

    wsi_dir = None
    for d in os.listdir(feature_dir):
        if d.startswith(wsi_id) and os.path.isdir(os.path.join(feature_dir, d)):
            wsi_dir = os.path.join(feature_dir, d)
            break

    if wsi_dir is None:
        return {}

    cache = {}
    for fname in os.listdir(wsi_dir):
        if not fname.endswith('.npy'):
            continue
        name_no_ext = fname.replace('.npy', '')
        parts = name_no_ext.split('_')
        if len(parts) >= 2:
            try:
                x, y = int(parts[0]), int(parts[1])
                feat = np.load(os.path.join(wsi_dir, fname))
                cache[f"patch_{x}_{y}"] = feat
            except (ValueError, Exception):
                continue

    return cache


def load_feature_cache(feature_dir: str, wsi_id: str) -> Dict[str, np.ndarray]:
    """
    加载一张 WSI 的所有预提取特征 (从 H5 文件)。
    
    Returns:
        dict: patch_name → numpy array (D,)
        patch_name 格式: "patch_{x}_{y}"
    """
    h5_path = find_h5_file_for_wsi(feature_dir, wsi_id)
    if h5_path is None:
        return {}

    cache = {}
    with h5py.File(h5_path, 'r') as f:
        coords = f['coords'][:]      # (N, 2)
        features = f['features'][:]  # (N, D)
        for i in range(coords.shape[0]):
            x, y = int(coords[i, 0]), int(coords[i, 1])
            name = f"patch_{x}_{y}"
            cache[name] = features[i]

    return cache


def extract_coords_from_name(patch_name: str) -> Tuple[int, int]:
    """
    从 patch 名称中提取 (x, y) 坐标。
    
    支持格式:
      - 'patch_1024_2048'     → (1024, 2048)
      - '1024_2048.jpg'       → (1024, 2048)
    """
    base = os.path.basename(patch_name).split('.')[0]

    parts = base.split('_')
    nums_from_end = []
    for p in reversed(parts):
        if p.lstrip('-').isdigit():
            nums_from_end.append(int(p))
        else:
            break
    if len(nums_from_end) >= 2:
        return nums_from_end[1], nums_from_end[0]

    numbers = re.findall(r'-?\d+', base)
    if len(numbers) >= 2:
        return int(numbers[-2]), int(numbers[-1])

    return 0, 0


def get_20x_patches_in_region(
    center_x: int,
    center_y: int,
    feature_cache_20x: Dict[str, np.ndarray],
    radius: int = 4096,
) -> List[str]:
    """
    找到 5x ROI 中心坐标对应区域内的所有 20x patch。
    
    关键: 5x 和 20x 共享 level-0 坐标系!
      - 5x step=4096, 20x step=1024
      - radius=4096 覆盖一个 5x patch 对应的完整 20x 区域
    """
    result = []
    for name in feature_cache_20x.keys():
        x, y = extract_coords_from_name(name)
        if abs(x - center_x) <= radius and abs(y - center_y) <= radius:
            result.append(name)
    return result


# =========================================================================
#  在线 patch 提取 (从 SVS 文件)
# =========================================================================

_slide_cache = {}  # svs_path → openslide.OpenSlide


def open_slide(svs_path: str):
    """打开 SVS 文件 (带缓存, 避免反复打开)。"""
    import openslide
    if svs_path not in _slide_cache:
        _slide_cache[svs_path] = openslide.OpenSlide(svs_path)
    return _slide_cache[svs_path]


def close_all_slides():
    """关闭所有缓存的 slide 对象。"""
    for slide in _slide_cache.values():
        slide.close()
    _slide_cache.clear()


def find_svs_path(svs_dir: str, wsi_full_id: str) -> Optional[str]:
    """查找 WSI 对应的 SVS 文件路径。"""
    candidate = os.path.join(svs_dir, f"{wsi_full_id}.svs")
    if os.path.exists(candidate):
        return candidate
    return None


def extract_patch_from_svs(
    svs_path: str,
    x: int,
    y: int,
    magnification: int = 20,
    patch_size: int = 512,
    native_mag: float = 40.0,
):
    """
    从 SVS 在线提取 patch 图像。

    Args:
        svs_path: SVS 文件路径
        x, y: level-0 像素坐标 (左上角)
        magnification: 目标倍率 (5x 或 20x)
        patch_size: 输出 patch 大小 (像素)
        native_mag: SVS 原始倍率 (TCGA 通常为 40x)

    Returns:
        PIL.Image.Image: RGB 图像 (patch_size × patch_size)
    """
    slide = open_slide(svs_path)

    # 计算在 level-0 需要读取的区域大小
    downsample = native_mag / magnification  # 40/20=2, 40/5=8
    read_size_level0 = int(patch_size * downsample)  # 20x→1024, 5x→4096

    # 从 level-0 读取并 resize
    region = slide.read_region((x, y), 0, (read_size_level0, read_size_level0))
    patch = region.convert('RGB').resize((patch_size, patch_size))

    return patch


def coords_to_patch_names(coords_list, all_patch_names):
    """Map (x, y) coordinates back to patch filenames."""
    coord_to_name = {}
    for name in all_patch_names:
        x, y = extract_coords_from_name(name)
        coord_to_name[(x, y)] = name
    result = []
    for x, y in coords_list:
        if (x, y) in coord_to_name:
            result.append(coord_to_name[(x, y)])
    return result
