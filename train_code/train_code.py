"""
Step1置信度过滤: 基于Step10,添加置信度过滤功能

【Step1核心新增】
1. 添加置信度过滤功能:只保留置信度>=80%的mask
2. 被置信度过滤的mask显示为褐色
3. 其他功能与Step10保持一致

处理流程:
1. 将test_big分辨率调整为10000x10000
2. 分割成1000x1000的小图,重叠50%
3. 处理每个小图:
   - 应用尺寸过滤
   - 应用NMS非极大值抑制
   - 应用暗区过滤
   - 应用边缘过滤
   - 应用置信度过滤(>=80%)
   - 保存mask到本地: {output_path}/masks/{tile_index}_masks.npy
   - 保存scores到本地: {output_path}/masks/{tile_index}_scores.npy
   - 清除内存中的image和masks
   - 强制垃圾回收
4. 合并时从本地加载mask,用完立即释放
5. 输出到results/work@目录(@为自动递增的编号)
"""

import os
# 解决 OpenMP 库冲突问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from transformers import Sam3Processor, Sam3Model
from PIL import Image
import numpy as np
import time
from pathlib import Path
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
# from scipy import ndimage  # 已替换为GPU版本
# from skimage.color import rgb2gray  # 已替换为GPU版本
from skimage.transform import resize
import matplotlib.patches as patches
from typing import List, Dict, Tuple, Optional
import gc  # 用于强制垃圾回收
import sys  # 用于stdout重定向

# ====================================================
# 🎯 顶部变量控制区 - 修改这里的参数即可控制程序行为
# ====================================================

# ===== 输入输出配置 =====
IMAGE_PATH = "/home/ubuntu/sam3_tree_cut/data/use_map/5_3.tif"          # 输入大图路径（使用绝对路径）
MODEL_PATH = "/home/ubuntu/sam3_tree_cut/sam3"  # SAM3模型路径（使用绝对路径）

# ===== Mask管理系统配置 =====
ENABLE_SAVE_BIG_MASKS = True          # 是否保存big_mask数据
LOAD_PREVIOUS_MASKS = True            # 是否加载上一次任务的mask作为先验知识
AUTO_EXCLUDE_BAD_MASKS = True         # 是否自动排除bad_mask中标记的失败mask
ENABLE_LOAD_NOTRUE_MASKS = True       # 是否加载notrue_mask作为负样本（自动从bad_mask生成）

def get_next_work_dir() -> str:
    """
    自动获取下一个可用的work目录编号
    如果results/work1存在，则返回work2，以此类推
    结果保存在项目根目录下的results/
    """
    # 获取项目根目录（脚本所在目录的父目录）
    project_root = Path(__file__).parent.parent
    base_dir = project_root / "results"
    base_dir.mkdir(parents=True, exist_ok=True)

    # 查找已存在的work目录
    work_num = 1
    while (base_dir / f"work{work_num}").exists():
        work_num += 1

    return str(base_dir / f"work{work_num}")


def init_bad_mask_json(output_path: Path) -> None:
    """
    初始化bad_mask.json文件（纯数组格式）

    如果文件不存在，创建一个空数组格式
    如果文件已存在，不做修改

    参数:
        output_path: 当前工作目录路径
    """
    bad_mask_path = output_path / "bad_mask.json"

    if not bad_mask_path.exists():
        with open(bad_mask_path, 'w', encoding='utf-8') as f:
            json.dump([], f, indent=2)  # 空数组
        print(f"✓ 已创建bad_mask.json: {bad_mask_path}")
    else:
        print(f"✓ bad_mask.json已存在: {bad_mask_path}")


def get_previous_work_dir(current_work_dir: str) -> Optional[Path]:
    """
    获取上一次任务的工作目录

    如果当前是work5，返回work4
    如果当前是work1，返回None

    参数:
        current_work_dir: 当前工作目录（如 'results/work5'）

    返回:
        previous_dir: 上一次工作目录的Path对象，如果不存在则返回None
    """
    from datetime import datetime

    # 解析当前工作编号
    current_path = Path(current_work_dir)
    work_name = current_path.name  # 'work5'

    if not work_name.startswith('work'):
        return None

    try:
        current_num = int(work_name[4:])  # 提取数字
        previous_num = current_num - 1

        if previous_num < 1:
            print(f"  没有上一次的任务（这是第一个任务）")
            return None

        previous_dir = current_path.parent / f"work{previous_num}"

        if not previous_dir.exists():
            print(f"  上一次任务目录不存在: {previous_dir}")
            return None

        return previous_dir

    except ValueError:
        print(f"  无法解析工作目录编号: {work_name}")
        return None


class Logger:
    """
    日志记录器，将print输出同时保存到文件
    """
    def __init__(self, log_dir: str):
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        self.log_file = open(log_path / "train.log", "w", encoding="utf-8")
        self.terminal = sys.stdout

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self):
        return self.terminal.isatty()

    def close(self):
        self.log_file.close()

def setup_logger(log_dir: str):
    """
    设置日志记录，将所有print输出同时保存到文件

    Args:
        log_dir: 日志文件保存目录
    """
    sys.stdout = Logger(log_dir)

OUTPUT_DIR = get_next_work_dir()     # 输出目录(自动递增)

# ===== 核心参数(使用固定值) =====
FIXED_THRESHOLD = 0.1                         # 固定的threshold值(从Step1获得)
FIXED_MASK_THRESHOLD = 0.6                    # 固定的mask_threshold值(从Step2获得)
MIN_BRIGHT_RATIO = 0.3                        # 固定的最小亮区比例值(从Step3获得)
STD_MULTIPLIER = 0.3                           # 暗区检测的标准差乘数
TEXT_PROMPT = "tree"                           # 文本提示词

# ===== 图像处理参数 =====
TARGET_SIZE = (10000, 10000)                   # 目标图像尺寸
TILE_SIZE = 1000                               # 小图尺寸 (1000x1000)
OVERLAP_RATIO = 0.5                            # 重叠比例

# ===== 处理控制参数 =====
START_TILE_INDEX = 0                           # 起始小图索引(从第几个小图开始处理,0表示从第一个开始)
MAX_TILES = None                                 # 最大处理小图数量(None=全部) - 性能测试：设置为20个tiles
WAIT_TIME_AFTER_TILE = 0                       # 每个小图处理完后等待时间(秒)
BATCH_SIZE = 1                                 # 批处理大小（同时处理的小图数量，建议4-16）
MEMORY_LIMIT_GB = 20                           # 显存使用限制（GB），超过此值触发垃圾回收

# ===== Mask大小过滤参数 =====
MIN_MASK_SIZE = 180                            # mask最小尺寸(像素,正方形),小于此值的mask会被过滤
MAX_MASK_SIZE = 450                            # mask最大尺寸(像素,正方形),大于此值的mask会被过滤
MIN_AREA_RATIO = 0.3                          # 最小填充率(mask实际像素面积/边界框面积必须>此值)
ENABLE_SIZE_FILTER = True                      # 是否启用大小过滤(True=启用, False=不启用)

# ===== Mask重叠处理参数 =====
ENABLE_NMS = True                              # 是否启用NMS非极大值抑制(去除重叠mask)
NMS_IOU_THRESHOLD = 0.2                        # IoU阈值(用于判断mask是否重叠),降低阈值可以更容易触发NMS
NMS_KEEP_SMALLER = False                       # True=保留小的(当小mask完全被大mask包含时), False=保留分数高的
CONTAINMENT_RATIO = 0.5                        # 包含判断阈值(小mask在大mask内的面积比例阈值),0.5表示50%就算包含

# ===== 暗区检测参数 =====
DARK_BOX_FILTER_SIZE = 0                       # 盒式滤波器大小

# ===== 边缘触碰过滤参数 =====
ENABLE_EDGE_FILTER = True                      # 是否启用边缘触碰过滤
EDGE_TOUCH_MARGIN = 10                          # 边缘容差(像素),mask距离边缘多少像素以内算触碰

# ===== 【Step1新增】置信度过滤参数 =====
ENABLE_CONFIDENCE_FILTER = True                # 是否启用置信度过滤
MIN_CONFIDENCE_THRESHOLD = 0.40                # 最小置信度阈值(0.80表示80%)

# ===== 可视化参数 =====
BOX_COLOR = 'lime'                             # 边界框颜色
BOX_LINEWIDTH = 2                              # 边界框线宽
TEXT_COLOR = 'white'                           # 文本颜色
TEXT_BBOX_COLOR = 'red'                        # 文本背景颜色(用于增强对比)
FONT_SIZE = 10                                 # 文本字体大小
MASK_ALPHA = 0.4                               # mask透明度(0-1)
MASK_COLOR = [1, 0, 0]                         # mask颜色(RGB)红色

# ===== 已过滤mask可视化参数 =====
FILTERED_MASK_ALPHA = 0.1                      # 已过滤mask的透明度(0-1)
# 已过滤mask的颜色(RGB格式)
FILTERED_COLOR_SIZE = [1, 1, 0]                # 尺寸过滤: 黄色
FILTERED_COLOR_NMS = [0, 1, 0]                 # NMS抑制: 绿色
FILTERED_COLOR_DARK = [0, 0, 1]                # 暗区过滤: 蓝色
FILTERED_COLOR_EDGE = [0, 0, 0]                # 边缘过滤: 白色
FILTERED_COLOR_CONFIDENCE = [0.6, 0.3, 0.1]    # 【Step1新增】置信度过滤: 褐色
# 单独控制每种已过滤mask的显示
SHOW_SIZE_FILTERED = True                      # 是否显示尺寸过滤的mask
SHOW_NMS_FILTERED = True                       # 是否显示NMS抑制的mask
SHOW_DARK_FILTERED = True                      # 是否显示暗区过滤的mask
SHOW_EDGE_FILTERED = True                      # 是否显示边缘过滤的mask
SHOW_CONFIDENCE_FILTERED = True                # 【Step1新增】是否显示置信度过滤的mask

# ===== 框尺寸显示参数 =====
SHOW_BOX_SIZE = True                           # 是否在框上显示尺寸(用于压缩对比图)
BOX_SIZE_FORMAT = 'W{w}H{h}'                  # 尺寸显示格式 (W宽H高)
BOX_SIZE_FONT_SIZE = 9                         # 尺寸文字字体大小

# ===== 概率显示参数 =====
SHOW_CONFIDENCE = True                         # 是否显示概率分数(用于压缩对比图)
CONFIDENCE_FONT_SIZE = 1                       # 概率文字字体大小(默认缩小10倍)

# ===== 大幅图独立显示参数 =====
BIG_IMAGE_SHOW_BOX_SIZE = False                # 大幅图是否显示框尺寸
BIG_IMAGE_SHOW_CONFIDENCE = True              # 大幅图是否显示概率分数
BIG_IMAGE_CONFIDENCE_FONT_SIZE = 5            # 大幅图概率文字字体大小

# ===== 合并相关参数 =====
ENABLE_MERGE = True                            # 是否启用合并功能
MERGE_STRATEGY = 'center_distance'             # 合并策略: 'center_distance' 或 'confidence_only'

# ===== 逐层合并参数 =====
USE_LAYERED_MERGE = False                      # 是否使用逐层合并(400→100→25→6→1)
                                               # True: 逐层合并,每层合并完删除该层
                                               # False: 一次性合并所有小图

# ====================================================
# 以上为顶部变量控制区,下方为程序代码
# ====================================================


def resize_image(image, target_size=(10000, 10000)):
    """
    调整图像到目标尺寸

    参数:
        image: PIL Image
        target_size: 目标尺寸 (width, height)

    返回:
        resized_image: PIL Image
    """
    print(f"调整图像尺寸: {image.size} -> {target_size}")
    return image.resize(target_size, Image.Resampling.LANCZOS)


def detect_dark_regions(image_tensor, std_multiplier=0.5, device='cuda'):
    """
    检测图像中的暗区 (GPU优化版本)

    参数:
        image_tensor: 图像tensor (H, W, 3) RGB格式 [可能在CPU或GPU上]
        std_multiplier: 标准差乘数,控制暗区检测敏感度
        device: 目标设备 ('cuda' 或 'cpu')

    返回:
        dark_mask: 暗区掩码 (H, W) 布尔tensor [在指定设备上]
    """
    # 统一转换为tensor（只转换一次）
    if isinstance(image_tensor, np.ndarray):
        image_tensor = torch.from_numpy(image_tensor).float()
    elif isinstance(image_tensor, Image.Image):
        image_tensor = torch.from_numpy(np.array(image_tensor)).float()

    # 只进行一次设备转换
    if device == 'cuda' and torch.cuda.is_available() and not image_tensor.is_cuda:
        image_tensor = image_tensor.cuda()

    # 转灰度 (使用PyTorch操作)
    if len(image_tensor.shape) == 3:
        # RGB转灰度: 0.299*R + 0.587*G + 0.114*B
        if image_tensor.shape[-1] == 3:
            img_gray = (image_tensor[..., 0] * 0.299 +
                       image_tensor[..., 1] * 0.587 +
                       image_tensor[..., 2] * 0.114)
        else:
            img_gray = image_tensor
    else:
        img_gray = image_tensor

    # 盒式滤波降噪 (使用PyTorch的avg_pool2d替代scipy的uniform_filter)
    # 需要添加batch和channel维度
    img_gray = img_gray.unsqueeze(0).unsqueeze(0).float()

    # 使用avg_pool2d进行盒式滤波
    kernel_size = DARK_BOX_FILTER_SIZE
    if kernel_size > 0:
        # 当kernel_size > 0时，应用盒式滤波
        padding = kernel_size // 2
        box = torch.nn.functional.avg_pool2d(img_gray, kernel_size=kernel_size,
                                             stride=1, padding=padding)
        box = box.squeeze(0).squeeze(0)  # 移除batch和channel维度
    else:
        # 当kernel_size = 0时，不进行滤波，直接使用原始图像
        box = img_gray.squeeze(0).squeeze(0)  # 移除batch和channel维度

    # 计算暗区阈值
    low_thresh = box.mean() - std_multiplier * box.std()

    # 检测暗区
    dark_mask = box < low_thresh

    return dark_mask.to(device)


def calculate_bright_ratio(mask, dark_mask):
    """
    计算掩码中的亮区比例 (GPU版本)

    参数:
        mask: 单个掩码 (H, W) 布尔tensor
        dark_mask: 暗区掩码 (H, W) 布尔tensor

    返回:
        bright_ratio: 亮区比例 (0-1)
    """
    # 转换为tensor如果还不是的话
    if isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)
    if isinstance(dark_mask, np.ndarray):
        dark_mask = torch.from_numpy(dark_mask)

    mask_area = mask.sum()
    if mask_area == 0:
        return torch.tensor(0.0)

    dark_area = (mask & dark_mask).sum()
    bright_ratio = (mask_area - dark_area).float() / mask_area.float()

    return bright_ratio


def filter_masks_by_size_with_info(masks, scores, min_mask_size=30, max_mask_size=50,
                                   min_area_ratio=0.2, enable_filter=True):
    """
    根据大小过滤mask,并返回过滤信息 (GPU版本)
    增加填充率检查,过滤离散mask

    参数:
        masks: mask列表 (numpy数组或torch tensor)
        scores: 对应的分数列表
        min_mask_size: 最小mask尺寸(像素,正方形)
        max_mask_size: 最大mask尺寸(像素,正方形)
        min_area_ratio: 最小填充率(mask实际像素/边界框面积)
        enable_filter: 是否启用过滤

    返回:
        filtered_masks: 过滤后的mask列表
        filtered_scores: 过滤后的分数列表
        filter_count: 被过滤掉的mask数量
        filtered_out_masks: 被过滤掉的mask列表
        filtered_out_scores: 被过滤掉的分数列表
        filter_reasons: 过滤原因列表('size')
    """
    if not enable_filter:
        return masks, scores, 0, [], [], []

    filtered_masks = []
    filtered_scores = []
    filtered_out_masks = []
    filtered_out_scores = []
    filter_reasons = []
    filter_count = 0

    for mask, score in zip(masks, scores):
        # 转换为tensor如果还不是的话
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask)

        # 计算mask的边界框尺寸
        rows = torch.any(mask, dim=1)
        cols = torch.any(mask, dim=0)

        if not rows.any() or not cols.any():
            # 空mask,过滤掉
            filter_count += 1
            continue

        rows_indices = torch.where(rows)[0]
        cols_indices = torch.where(cols)[0]

        rmin = rows_indices[0].item()
        rmax = rows_indices[-1].item()
        cmin = cols_indices[0].item()
        cmax = cols_indices[-1].item()

        width = int(cmax - cmin + 1)
        height = int(rmax - rmin + 1)

        # 检查是否超过最大尺寸(取宽高的最大值)
        max_dim = max(width, height)

        # 计算填充率(实际mask像素面积 / 边界框面积)
        mask_pixel_area = mask.sum().item()  # mask实际像素数量
        bbox_area = width * height   # 边界框面积
        area_ratio = mask_pixel_area / bbox_area if bbox_area > 0 else 0

        # 检查是否在尺寸范围内 且 填充率达标
        size_ok = (min_mask_size <= max_dim <= max_mask_size)
        density_ok = (area_ratio >= min_area_ratio)

        if size_ok and density_ok:
            filtered_masks.append(mask)
            filtered_scores.append(score)
        else:
            filter_count += 1
            filtered_out_masks.append(mask)
            filtered_out_scores.append(score)
            filter_reasons.append('size')

    return filtered_masks, filtered_scores, filter_count, filtered_out_masks, filtered_out_scores, filter_reasons


def batch_filter_masks_by_size(all_masks, all_scores, all_tile_indices,
                               min_mask_size=30, max_mask_size=50,
                               min_area_ratio=0.2, enable_filter=True):
    """
    批量版本的尺寸过滤 (GPU版本)

    参数:
        all_masks: 所有tile的mask列表，每个元素是该tile的mask列表
        all_scores: 所有tile的score列表
        all_tile_indices: 每个mask对应的tile索引
        min_mask_size: 最小mask尺寸
        max_mask_size: 最大mask尺寸
        min_area_ratio: 最小填充率
        enable_filter: 是否启用过滤

    返回:
        keep_mask_indices: 保留的mask索引列表
        filtered_mask_indices: 过滤的mask索引列表
    """
    if not enable_filter:
        return list(range(len(all_masks))), []

    keep_indices = []
    filtered_indices = []

    for idx, (mask, score) in enumerate(zip(all_masks, all_scores)):
        # 转换为tensor
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask)

        # 计算边界框
        rows = torch.any(mask, dim=1)
        cols = torch.any(mask, dim=0)

        if not rows.any() or not cols.any():
            filtered_indices.append(idx)
            continue

        rows_indices = torch.where(rows)[0]
        cols_indices = torch.where(cols)[0]

        rmin = rows_indices[0].item()
        rmax = rows_indices[-1].item()
        cmin = cols_indices[0].item()
        cmax = cols_indices[-1].item()

        width = int(cmax - cmin + 1)
        height = int(rmax - rmin + 1)
        max_dim = max(width, height)

        # 计算填充率
        mask_pixel_area = mask.sum().item()
        bbox_area = width * height
        area_ratio = mask_pixel_area / bbox_area if bbox_area > 0 else 0

        size_ok = (min_mask_size <= max_dim <= max_mask_size)
        density_ok = (area_ratio >= min_area_ratio)

        if size_ok and density_ok:
            keep_indices.append(idx)
        else:
            filtered_indices.append(idx)

    return keep_indices, filtered_indices


def calculate_iou(mask1, mask2):
    """
    计算两个mask的IoU(交并比) (GPU版本)

    参数:
        mask1, mask2: 两个mask (numpy数组或torch tensor)

    返回:
        iou: 交并比 (0-1之间)
    """
    # 转换为tensor如果还不是的话
    if isinstance(mask1, np.ndarray):
        mask1 = torch.from_numpy(mask1)
    if isinstance(mask2, np.ndarray):
        mask2 = torch.from_numpy(mask2)

    intersection = torch.logical_and(mask1, mask2).sum()
    union = torch.logical_or(mask1, mask2).sum()

    if union == 0:
        return torch.tensor(0.0)

    return intersection.float() / union.float()


def is_mask_contained(small_mask, big_mask, containment_ratio=0.9):
    """
    判断small_mask是否被big_mask完全包含 (GPU版本)

    参数:
        small_mask: 较小的mask
        big_mask: 较大的mask
        containment_ratio: 包含比例阈值(0.9表示90%的面积在big_mask内)

    返回:
        is_contained: True表示small_mask被big_mask包含
    """
    # 转换为tensor如果还不是的话
    if isinstance(small_mask, np.ndarray):
        small_mask = torch.from_numpy(small_mask)
    if isinstance(big_mask, np.ndarray):
        big_mask = torch.from_numpy(big_mask)

    # 计算small_mask的面积
    small_area = small_mask.sum()

    if small_area == 0:
        return False

    # 计算small_mask中有多少在big_mask内
    overlap = torch.logical_and(small_mask, big_mask).sum()

    # 如果overlap占small_mask面积的比例超过阈值,则认为被包含
    return (overlap.float() / small_area.float()) >= containment_ratio


def get_mask_area(mask):
    """计算mask的面积 (GPU版本)"""
    # 转换为tensor如果还不是的话
    if isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)
    return mask.sum()


def get_mask_bbox(mask):
    """
    获取mask的边界框 (GPU版本)

    参数:
        mask: mask (numpy数组或torch tensor) (H, W)

    返回:
        bbox: (ymin, xmin, ymax, xmax) 边界框坐标
    """
    # 转换为tensor如果还不是的话
    if isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)

    rows = torch.any(mask, dim=1)
    cols = torch.any(mask, dim=0)

    if not rows.any() or not cols.any():
        return None

    rows_indices = torch.where(rows)[0]
    cols_indices = torch.where(cols)[0]

    rmin, rmax = rows_indices[0].item(), rows_indices[-1].item()
    cmin, cmax = cols_indices[0].item(), cols_indices[-1].item()

    return (rmin, cmin, rmax, cmax)


def get_mask_center(mask):
    """
    获取mask的中心点坐标 (GPU版本)

    参数:
        mask: mask (numpy数组或torch tensor) (H, W)

    返回:
        center: (cy, cx) 中心点坐标
    """
    # 转换为tensor如果还不是的话
    if isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)

    rows = torch.any(mask, dim=1)
    cols = torch.any(mask, dim=0)

    if not rows.any() or not cols.any():
        return None

    rows_indices = torch.where(rows)[0]
    cols_indices = torch.where(cols)[0]

    rmin, rmax = rows_indices[0].item(), rows_indices[-1].item()
    cmin, cmax = cols_indices[0].item(), cols_indices[-1].item()

    cy = (rmin + rmax) / 2.0
    cx = (cmin + cmax) / 2.0

    return (cy, cx)


def non_maximum_suppression_with_info(masks, scores, iou_threshold=0.5, enable_nms=True, keep_smaller=True, containment_ratio=0.9):
    """
    非极大值抑制(NMS): 去除重叠的mask,并返回抑制信息

    参数:
        masks: mask数组列表
        scores: 对应的分数列表
        iou_threshold: IoU阈值,超过此值则认为是重叠
        enable_nms: 是否启用NMS
        keep_smaller: True=保留小的(当小mask被大mask包含时), False=保留分数高的
        containment_ratio: 包含判断阈值(小mask在大mask内的面积比例阈值)

    返回:
        nms_masks: NMS后的mask列表
        nms_scores: NMS后的分数列表
        suppressed_count: 被抑制的mask数量
        suppressed_masks: 被抑制的mask列表
        suppressed_scores: 被抑制的分数列表
        suppress_reasons: 抑制原因列表('nms')
    """
    if not enable_nms or len(masks) == 0:
        return masks, scores, 0, [], [], []

    keep = [True] * len(masks)
    suppressed_count = 0
    suppressed_masks = []
    suppressed_scores = []
    suppress_reasons = []

    for i in range(len(masks)):
        if not keep[i]:
            continue

        for j in range(i + 1, len(masks)):
            if not keep[j]:
                continue

            mask1 = masks[i]
            mask2 = masks[j]
            area1 = get_mask_area(mask1)
            area2 = get_mask_area(mask2)

            # 计算IoU
            iou = calculate_iou(mask1, mask2)

            if iou > iou_threshold:
                # 有重叠,判断包含关系
                if keep_smaller:
                    # 保留小的,去掉大的
                    if area1 > area2 and is_mask_contained(mask2, mask1, containment_ratio):
                        # mask1包含mask2,去掉mask1(大的)
                        keep[i] = False
                        suppressed_count += 1
                        suppressed_masks.append(mask1)
                        suppressed_scores.append(scores[i])
                        suppress_reasons.append('nms')
                        break  # mask1已被抑制,跳出内层循环
                    elif area2 > area1 and is_mask_contained(mask1, mask2, containment_ratio):
                        # mask2包含mask1,去掉mask2(大的)
                        keep[j] = False
                        suppressed_count += 1
                        suppressed_masks.append(mask2)
                        suppressed_scores.append(scores[j])
                        suppress_reasons.append('nms')
                        # 继续检查mask1与其他mask的重叠
                else:
                    # 传统NMS:保留分数高的
                    # 增强版: 如果一个mask明显被另一个包含(超过containment_ratio),则也进行抑制
                    if area1 > area2 and is_mask_contained(mask2, mask1, containment_ratio):
                        # mask1大且包含mask2,比较分数,保留分数高的
                        if scores[i] >= scores[j]:
                            keep[j] = False
                            suppressed_count += 1
                            suppressed_masks.append(mask2)
                            suppressed_scores.append(scores[j])
                            suppress_reasons.append('nms')
                        else:
                            keep[i] = False
                            suppressed_count += 1
                            suppressed_masks.append(mask1)
                            suppressed_scores.append(scores[i])
                            suppress_reasons.append('nms')
                            break
                    elif area2 > area1 and is_mask_contained(mask1, mask2, containment_ratio):
                        # mask2大且包含mask1,比较分数,保留分数高的
                        if scores[j] >= scores[i]:
                            keep[i] = False
                            suppressed_count += 1
                            suppressed_masks.append(mask1)
                            suppressed_scores.append(scores[i])
                            suppress_reasons.append('nms')
                            break
                        else:
                            keep[j] = False
                            suppressed_count += 1
                            suppressed_masks.append(mask2)
                            suppressed_scores.append(scores[j])
                            suppress_reasons.append('nms')
                    else:
                        # 没有明显包含关系,按分数高低抑制
                        if scores[i] >= scores[j]:
                            keep[j] = False
                            suppressed_count += 1
                            suppressed_masks.append(mask2)
                            suppressed_scores.append(scores[j])
                            suppress_reasons.append('nms')
                        else:
                            keep[i] = False
                            suppressed_count += 1
                            suppressed_masks.append(mask1)
                            suppressed_scores.append(scores[i])
                            suppress_reasons.append('nms')
                            break  # mask1已被抑制,跳出内层循环

    nms_masks = [masks[i] for i in range(len(masks)) if keep[i]]
    nms_scores = [scores[i] for i in range(len(masks)) if keep[i]]

    return nms_masks, nms_scores, suppressed_count, suppressed_masks, suppressed_scores, suppress_reasons


# ============================================================
# 批处理辅助函数
# ============================================================

def batch_nms_gpu(masks_list, scores_list, iou_threshold, enable_nms,
                  keep_smaller, containment_ratio, device):
    """
    GPU并行NMS：批量处理所有tile的NMS

    参数:
        masks_list: 每个tile的masks列表
        scores_list: 每个tile的scores列表
        其他参数同标准NMS

    返回:
        keep_masks_list: 每个tile保留的masks列表
        keep_scores_list: 每个tile保留的scores列表
        nms_suppressed_count: 被抑制的总数
    """
    if not enable_nms:
        return masks_list, scores_list, 0

    batch_keep_masks = []
    batch_keep_scores = []
    total_suppressed = 0

    for masks, scores in zip(masks_list, scores_list):
        if len(masks) <= 1:
            batch_keep_masks.append(masks)
            batch_keep_scores.append(scores)
            continue

        # GPU加速的IoU矩阵计算
        n = len(masks)
        keep = torch.ones(n, dtype=torch.bool, device=device)

        # 计算所有mask的面积
        areas = torch.tensor([get_mask_area(m) for m in masks],
                             dtype=torch.float32, device=device)

        # 批量计算IoU矩阵
        for i in range(n):
            if not keep[i]:
                continue

            for j in range(i + 1, n):
                if not keep[j]:
                    continue

                iou = calculate_iou(masks[i], masks[j])

                if iou > iou_threshold:
                    if keep_smaller:
                        # 保留小的
                        if areas[i] > areas[j] and is_mask_contained(masks[j], masks[i], containment_ratio):
                            keep[i] = False
                            break
                        elif areas[j] > areas[i] and is_mask_contained(masks[i], masks[j], containment_ratio):
                            keep[j] = False
                    else:
                        # 保留分数高的
                        if scores[i] >= scores[j]:
                            keep[j] = False
                        else:
                            keep[i] = False
                            break

        # 收集保留的masks
        kept_masks = [masks[i] for i in range(n) if keep[i]]
        kept_scores = [scores[i] for i in range(n) if keep[i]]
        total_suppressed += (n - len(kept_masks))

        batch_keep_masks.append(kept_masks)
        batch_keep_scores.append(kept_scores)

    return batch_keep_masks, batch_keep_scores, total_suppressed


def batch_process_tiles(all_masks_list, all_scores_list, batch_tiles_info,
                       min_mask_size, max_mask_size, min_area_ratio,
                       nms_iou_threshold, enable_nms, nms_keep_smaller, containment_ratio,
                       min_bright_ratio, min_confidence, enable_confidence_filter,
                       edge_touch_margin, enable_edge_filter,
                       device):
    """
    批量处理多个tile的masks - 真正的批处理实现

    参数:
        all_masks_list: 每个tile的masks列表
        all_scores_list: 每个tile的scores列表
        batch_tiles_info: batch中每个tile的信息
        [其他过滤参数]

    返回:
        results: 每个tile的处理结果字典列表
    """
    batch_size = len(batch_tiles_info)
    results = []

    # 展平所有masks和scores，同时记录它们属于哪个tile
    flat_masks = []
    flat_scores = []
    tile_indices = []  # 每个mask属于哪个tile
    mask_indices = []  # 每个mask在原tile中的索引

    for tile_idx, (masks, scores) in enumerate(zip(all_masks_list, all_scores_list)):
        for mask_idx, (mask, score) in enumerate(zip(masks, scores)):
            flat_masks.append(mask)
            flat_scores.append(score)
            tile_indices.append(tile_idx)
            mask_indices.append(mask_idx)

    if len(flat_masks) == 0:
        # 所有tile都没有检测到mask
        for tile_info in batch_tiles_info:
            results.append({
                'masks': [],
                'scores': [],
                'filter_counts': {
                    'size': 0,
                    'nms': 0,
                    'dark': 0,
                    'edge': 0,
                    'confidence': 0
                },
                'filtered_data': {
                    'size': {'masks': [], 'scores': [], 'reasons': []},
                    'nms': {'masks': [], 'scores': [], 'reasons': []},
                    'dark': {'masks': [], 'scores': [], 'reasons': []},
                    'edge': {'masks': [], 'scores': [], 'reasons': []},
                    'confidence': {'masks': [], 'scores': [], 'reasons': []}
                }
            })
        return results

    # 转换为GPU tensor
    flat_masks_gpu = []
    for mask in flat_masks:
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask)
        if device == 'cuda' and not mask.is_cuda:
            mask = mask.cuda()
        flat_masks_gpu.append(mask)

    # ========== 1. 批量计算暗区（每个tile一次） ==========
    dark_masks = []
    dark_pixel_ratios = []
    for tile_info in batch_tiles_info:
        tile_np = np.array(tile_info['image'])
        dark_mask = detect_dark_regions(tile_np, std_multiplier=STD_MULTIPLIER, device=device)
        dark_pixel_ratio = (dark_mask.sum().item() / dark_mask.numel()) * 100
        dark_masks.append(dark_mask)
        dark_pixel_ratios.append(dark_pixel_ratio)

    # ========== 2. 批量尺寸过滤 ==========
    size_keep = []
    for idx, (mask, score) in enumerate(zip(flat_masks_gpu, flat_scores)):
        tile_idx = tile_indices[idx]

        # 计算边界框
        rows = torch.any(mask, dim=1)
        cols = torch.any(mask, dim=0)

        if not rows.any() or not cols.any():
            size_keep.append(False)
            continue

        rows_indices = torch.where(rows)[0]
        cols_indices = torch.where(cols)[0]

        rmin = rows_indices[0].item()
        rmax = rows_indices[-1].item()
        cmin = cols_indices[0].item()
        cmax = cols_indices[-1].item()

        width = int(cmax - cmin + 1)
        height = int(rmax - rmin + 1)
        max_dim = max(width, height)

        mask_pixel_area = mask.sum().item()
        bbox_area = width * height
        area_ratio = mask_pixel_area / bbox_area if bbox_area > 0 else 0

        size_ok = (min_mask_size <= max_dim <= max_mask_size)
        density_ok = (area_ratio >= min_area_ratio)

        size_keep.append(size_ok and density_ok)

    # ========== 3. 批量NMS（GPU并行处理所有tile） ==========
    # 收集每个tile通过尺寸过滤的masks
    tile_masks_after_size = {i: [] for i in range(batch_size)}
    tile_scores_after_size = {i: [] for i in range(batch_size)}
    tile_flat_indices_after_size = {i: [] for i in range(batch_size)}

    for idx, keep in enumerate(size_keep):
        if keep:
            tile_idx = tile_indices[idx]
            tile_masks_after_size[tile_idx].append(flat_masks_gpu[idx])
            tile_scores_after_size[tile_idx].append(flat_scores[idx])
            tile_flat_indices_after_size[tile_idx].append(idx)

    # 标记通过尺寸过滤的
    nms_keep_flat = [False] * len(flat_masks)
    filtered_by_size = [False] * len(flat_masks)

    for flat_idx in tile_flat_indices_after_size.values():
        for idx in flat_idx:
            filtered_by_size[idx] = True

    # 并行执行所有tile的NMS
    for tile_idx in range(batch_size):
        masks = tile_masks_after_size[tile_idx]
        scores = tile_scores_after_size[tile_idx]
        flat_indices = tile_flat_indices_after_size[tile_idx]

        if len(masks) == 0:
            continue

        if not enable_nms or len(masks) <= 1:
            # 保留所有
            for flat_idx in flat_indices:
                nms_keep_flat[flat_idx] = True
            continue

        # GPU并行NMS
        n = len(masks)
        keep = torch.ones(n, dtype=torch.bool, device=device)

        # 批量计算面积（GPU优化）
        areas = torch.tensor([get_mask_area(m) for m in masks],
                             dtype=torch.float32, device=device)

        # GPU加速的NMS循环
        for i in range(n):
            if not keep[i]:
                continue

            for j in range(i + 1, n):
                if not keep[j]:
                    continue

                # GPU IoU计算
                iou = calculate_iou(masks[i], masks[j])

                if iou > nms_iou_threshold:
                    if nms_keep_smaller:
                        # 保留小的
                        if areas[i] > areas[j] and is_mask_contained(masks[j], masks[i], containment_ratio):
                            keep[i] = False
                            break
                        elif areas[j] > areas[i] and is_mask_contained(masks[i], masks[j], containment_ratio):
                            keep[j] = False
                    else:
                        # 保留分数高的
                        if scores[i] >= scores[j]:
                            keep[j] = False
                        else:
                            keep[i] = False
                            break

        # 标记NMS保留的
        for k in range(n):
            if keep[k]:
                nms_keep_flat[flat_indices[k]] = True

    # ========== 4. 批量暗区过滤 ==========
    dark_keep = []
    for idx, (mask, tile_idx) in enumerate(zip(flat_masks_gpu, tile_indices)):
        if not nms_keep_flat[idx]:
            dark_keep.append(False)
            continue

        dark_mask = dark_masks[tile_idx]
        bright_ratio = calculate_bright_ratio(mask, dark_mask)

        # 转换为标量比较
        if isinstance(bright_ratio, torch.Tensor):
            bright_ratio = bright_ratio.item()

        dark_keep.append(bright_ratio >= min_bright_ratio)

    # ========== 5. 批量边缘过滤 ==========
    edge_keep = []
    for idx, (mask, tile_idx) in enumerate(zip(flat_masks_gpu, tile_indices)):
        if not dark_keep[idx]:
            edge_keep.append(False)
            continue

        tile_info = batch_tiles_info[tile_idx]
        tile_np = np.array(tile_info['image'])
        height, width = tile_np.shape[:2]

        rows = torch.any(mask, dim=1)
        cols = torch.any(mask, dim=0)

        if not rows.any() or not cols.any():
            edge_keep.append(False)
            continue

        rows_indices = torch.where(rows)[0]
        cols_indices = torch.where(cols)[0]

        rmin = rows_indices[0].item()
        rmax = rows_indices[-1].item()
        cmin = cols_indices[0].item()
        cmax = cols_indices[-1].item()

        touches_edge = (rmin < edge_touch_margin or
                       rmax >= height - edge_touch_margin or
                       cmin < edge_touch_margin or
                       cmax >= width - edge_touch_margin)

        edge_keep.append(not touches_edge if enable_edge_filter else True)

    # ========== 6. 批量置信度过滤 ==========
    confidence_keep = []
    for idx, (score, tile_idx) in enumerate(zip(flat_scores, tile_indices)):
        if not edge_keep[idx]:
            confidence_keep.append(False)
            continue

        score_val = score.item() if isinstance(score, torch.Tensor) else float(score)
        confidence_keep.append(score_val >= min_confidence if enable_confidence_filter else True)

    # ========== 7. 汇总结果 ==========
    for tile_idx in range(batch_size):
        # 找出属于该tile的所有mask
        tile_final_masks = []
        tile_final_scores = []
        tile_filtered_data = {
            'size': {'masks': [], 'scores': [], 'reasons': []},
            'nms': {'masks': [], 'scores': [], 'reasons': []},
            'dark': {'masks': [], 'scores': [], 'reasons': []},
            'edge': {'masks': [], 'scores': [], 'reasons': []},
            'confidence': {'masks': [], 'scores': [], 'reasons': []}
        }

        filter_counts = {'size': 0, 'nms': 0, 'dark': 0, 'edge': 0, 'confidence': 0}

        for idx, (t_idx, mask, score) in enumerate(zip(tile_indices, flat_masks_gpu, flat_scores)):
            if t_idx != tile_idx:
                continue

            # 按过滤顺序分类
            if confidence_keep[idx]:
                # 通过所有过滤
                tile_final_masks.append(mask)
                tile_final_scores.append(score)
            else:
                # 被某个过滤掉了，找出原因
                if not edge_keep[idx]:
                    if not dark_keep[idx]:
                        if not nms_keep_flat[idx]:
                            if not filtered_by_size[idx]:
                                tile_filtered_data['size']['masks'].append(mask)
                                tile_filtered_data['size']['scores'].append(score)
                                tile_filtered_data['size']['reasons'].append('size')
                                filter_counts['size'] += 1
                            else:
                                tile_filtered_data['nms']['masks'].append(mask)
                                tile_filtered_data['nms']['scores'].append(score)
                                tile_filtered_data['nms']['reasons'].append('nms')
                                filter_counts['nms'] += 1
                        else:
                            tile_filtered_data['dark']['masks'].append(mask)
                            tile_filtered_data['dark']['scores'].append(score)
                            tile_filtered_data['dark']['reasons'].append('dark')
                            filter_counts['dark'] += 1
                    else:
                        tile_filtered_data['edge']['masks'].append(mask)
                        tile_filtered_data['edge']['scores'].append(score)
                        tile_filtered_data['edge']['reasons'].append('edge')
                        filter_counts['edge'] += 1
                else:
                    tile_filtered_data['confidence']['masks'].append(mask)
                    tile_filtered_data['confidence']['scores'].append(score)
                    tile_filtered_data['confidence']['reasons'].append('confidence')
                    filter_counts['confidence'] += 1

        results.append({
            'masks': tile_final_masks,
            'scores': tile_final_scores,
            'filter_counts': filter_counts,
            'filtered_data': tile_filtered_data,
            'dark_pixel_ratio': dark_pixel_ratios[tile_idx]
        })

    return results


def filter_masks_by_dark_region_with_info(masks, scores, dark_mask, min_bright_ratio=0.4, enable_filter=True):
    """
    根据暗区过滤mask,并返回过滤信息

    参数:
        masks: mask数组列表
        scores: 对应的分数列表
        dark_mask: 暗区掩码 (H, W) 布尔数组
        min_bright_ratio: 最小亮区比例阈值
        enable_filter: 是否启用过滤

    返回:
        filtered_masks: 过滤后的mask列表
        filtered_scores: 过滤后的分数列表
        filter_count: 被过滤掉的mask数量
        filtered_out_masks: 被过滤掉的mask列表
        filtered_out_scores: 被过滤掉的分数列表
        filter_reasons: 过滤原因列表('dark')
    """
    if not enable_filter:
        return masks, scores, 0, [], [], []

    filtered_masks = []
    filtered_scores = []
    filtered_out_masks = []
    filtered_out_scores = []
    filter_reasons = []
    filter_count = 0

    for mask, score in zip(masks, scores):
        # 计算mask的亮区比例
        bright_ratio = calculate_bright_ratio(mask, dark_mask)

        # 检查亮区比例是否满足阈值
        if bright_ratio >= min_bright_ratio:
            filtered_masks.append(mask)
            filtered_scores.append(score)
        else:
            filter_count += 1
            filtered_out_masks.append(mask)
            filtered_out_scores.append(score)
            filter_reasons.append('dark')

    return filtered_masks, filtered_scores, filter_count, filtered_out_masks, filtered_out_scores, filter_reasons


def filter_masks_by_edge_with_info(masks, scores, image_shape, edge_margin=5, enable_filter=True):
    """
    过滤掉触碰边缘的mask,并返回过滤信息 (GPU版本)

    参数:
        masks: mask列表 (numpy数组或torch tensor)
        scores: 对应的分数列表
        image_shape: 图像尺寸 (H, W)
        edge_margin: 边缘容差(像素),mask距离边缘多少像素以内算触碰
        enable_filter: 是否启用过滤

    返回:
        filtered_masks: 过滤后的mask列表
        filtered_scores: 过滤后的分数列表
        filter_count: 被过滤掉的mask数量
        filtered_out_masks: 被过滤掉的mask列表
        filtered_out_scores: 被过滤掉的分数列表
        filter_reasons: 过滤原因列表('edge')
    """
    if not enable_filter:
        return masks, scores, 0, [], [], []

    filtered_masks = []
    filtered_scores = []
    filtered_out_masks = []
    filtered_out_scores = []
    filter_reasons = []
    filter_count = 0

    height, width = image_shape[:2]

    for mask, score in zip(masks, scores):
        # 检查mask是否触碰边缘
        touches_edge = False

        # 转换为tensor如果还不是的话
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask)

        # 获取mask的边界框
        rows = torch.any(mask, dim=1)
        cols = torch.any(mask, dim=0)

        if not rows.any() or not cols.any():
            # 空mask,过滤掉
            filter_count += 1
            continue

        rows_indices = torch.where(rows)[0]
        cols_indices = torch.where(cols)[0]

        rmin = rows_indices[0].item()
        rmax = rows_indices[-1].item()
        cmin = cols_indices[0].item()
        cmax = cols_indices[-1].item()

        # 检查是否距离任何边缘在edge_margin以内
        if rmin <= edge_margin or rmax >= (height - edge_margin) or \
           cmin <= edge_margin or cmax >= (width - edge_margin):
            touches_edge = True

        # 如果不触碰边缘,则保留
        if not touches_edge:
            filtered_masks.append(mask)
            filtered_scores.append(score)
        else:
            filter_count += 1
            filtered_out_masks.append(mask)
            filtered_out_scores.append(score)
            filter_reasons.append('edge')

    return filtered_masks, filtered_scores, filter_count, filtered_out_masks, filtered_out_scores, filter_reasons


def filter_masks_by_confidence_with_info(masks, scores, min_confidence=0.80, enable_filter=True):
    """
    【Step1新增】根据置信度过滤mask,并返回过滤信息

    参数:
        masks: mask数组列表
        scores: 对应的分数列表
        min_confidence: 最小置信度阈值(0.80表示80%)
        enable_filter: 是否启用过滤

    返回:
        filtered_masks: 过滤后的mask列表
        filtered_scores: 过滤后的分数列表
        filter_count: 被过滤掉的mask数量
        filtered_out_masks: 被过滤掉的mask列表
        filtered_out_scores: 被过滤掉的分数列表
        filter_reasons: 过滤原因列表('confidence')
    """
    if not enable_filter:
        return masks, scores, 0, [], [], []

    filtered_masks = []
    filtered_scores = []
    filtered_out_masks = []
    filtered_out_scores = []
    filter_reasons = []
    filter_count = 0

    for mask, score in zip(masks, scores):
        # 检查置信度是否满足阈值
        if score >= min_confidence:
            filtered_masks.append(mask)
            filtered_scores.append(score)
        else:
            filter_count += 1
            filtered_out_masks.append(mask)
            filtered_out_scores.append(score)
            filter_reasons.append('confidence')

    return filtered_masks, filtered_scores, filter_count, filtered_out_masks, filtered_out_scores, filter_reasons


def draw_boxes_with_scores(ax, masks, scores, color='lime', linewidth=2,
                          text_color='white', font_size=10, text_bbox_color='red',
                          show_box_size=True, box_size_format='W{w}H{h}', box_size_font_size=9,
                          show_confidence=True, confidence_font_size=1):
    """
    在图像上绘制边界框和分数
    添加框尺寸显示功能
    添加置信度显示开关和大小控制

    参数:
        ax: matplotlib axes对象
        masks: mask列表
        scores: 分数列表
        color: 边界框颜色
        linewidth: 边界框线宽
        text_color: 文本颜色
        font_size: 字体大小
        text_bbox_color: 文本背景颜色
        show_box_size: 是否显示框尺寸
        box_size_format: 尺寸显示格式
        box_size_font_size: 尺寸文字字体大小
        show_confidence: 是否显示置信度概率
        confidence_font_size: 置信度文字字体大小(缩小用)
    """
    for mask, score in zip(masks, scores):
        # 获取边界框
        bbox = get_mask_bbox(mask)
        if bbox is None:
            continue

        rmin, cmin, rmax, cmax = bbox
        width = cmax - cmin
        height = rmax - rmin

        # 绘制边界框
        rect = patches.Rectangle(
            (cmin, rmin), width, height,
            linewidth=linewidth,
            edgecolor=color,
            facecolor='none'
        )
        ax.add_patch(rect)

        # 添加分数标签(百分比格式) - 可开关
        if show_confidence:
            score_percentage = score * 100
            score_text = f'{score_percentage:.1f}%'
            ax.text(
                cmin, rmin - 5,
                score_text,
                color=text_color,
                fontsize=confidence_font_size,
                bbox=dict(
                    boxstyle='round,pad=0.3',
                    facecolor=text_bbox_color,
                    edgecolor='none',
                    alpha=0.7
                )
            )

        # 添加框尺寸标签
        if show_box_size:
            size_text = box_size_format.format(w=width, h=height)
            ax.text(
                cmin + width, rmin + height,  # 框的右下角
                size_text,
                color='yellow',
                fontsize=box_size_font_size,
                bbox=dict(
                    boxstyle='round,pad=0.2',
                    facecolor='black',
                    edgecolor='none',
                    alpha=0.6
                ),
                verticalalignment='bottom',
                horizontalalignment='right'
            )


def draw_masks(ax, masks, color=[1, 0, 0], alpha=0.4):
    """
    在图像上绘制mask

    参数:
        ax: matplotlib axes对象
        masks: mask列表
        color: mask颜色(RGB)
        alpha: 透明度
    """
    for mask in masks:
        colored_mask = np.zeros((*mask.shape, 4))
        colored_mask[:, :, :3] = color
        colored_mask[:, :, 3] = mask * alpha
        ax.imshow(colored_mask)


def draw_filtered_masks(ax, filtered_masks, filtered_scores, filter_reasons):
    """
    绘制已过滤的mask,根据过滤原因使用不同颜色

    参数:
        ax: matplotlib axes对象
        filtered_masks: 已过滤的mask列表
        filtered_scores: 已过滤的分数列表
        filter_reasons: 过滤原因列表
    """
    # 颜色映射和显示控制
    filter_config = {
        'size': {
            'color': FILTERED_COLOR_SIZE,      # 黄色
            'show': SHOW_SIZE_FILTERED
        },
        'nms': {
            'color': FILTERED_COLOR_NMS,        # 绿色
            'show': SHOW_NMS_FILTERED
        },
        'dark': {
            'color': FILTERED_COLOR_DARK,      # 蓝色
            'show': SHOW_DARK_FILTERED
        },
        'edge': {
            'color': FILTERED_COLOR_EDGE,       # 白色
            'show': SHOW_EDGE_FILTERED
        },
        'confidence': {
            'color': FILTERED_COLOR_CONFIDENCE, # 【Step1新增】褐色
            'show': SHOW_CONFIDENCE_FILTERED
        }
    }

    for mask, score, reason in zip(filtered_masks, filtered_scores, filter_reasons):
        if reason not in filter_config:
            continue

        # 检查是否显示该类型的过滤mask
        if not filter_config[reason]['show']:
            continue

        color = filter_config[reason]['color']
        colored_mask = np.zeros((*mask.shape, 4))
        colored_mask[:, :, :3] = color
        colored_mask[:, :, 3] = mask * FILTERED_MASK_ALPHA
        ax.imshow(colored_mask)


def generate_tile_detection_plots_with_filtered(tile_image, kept_masks, kept_scores,
                                               filtered_data, output_path, tile_index):
    """
    为小图生成包含已过滤mask的对比检测结果图 (GPU兼容版本):
    一张图包含4个子图:
    1. 原图
    2. 原图 + 保留的mask + 已过滤的mask(彩色)
    3. 原图 + 边界框(带分数)
    4. 原图 + mask + 边界框

    参数:
        tile_image: 小图PIL Image
        kept_masks: 保留的mask列表 (可以是GPU tensor或numpy数组)
        kept_scores: 保留的分数列表 (可以是GPU tensor或numpy数组)
        filtered_data: 已过滤mask的数据字典
        output_path: 输出目录
        tile_index: 小图索引
    """
    tile_np = np.array(tile_image)

    # 转换GPU tensor为CPU numpy数组
    kept_masks_cpu = []
    for mask in kept_masks:
        if isinstance(mask, torch.Tensor):
            kept_masks_cpu.append(mask.cpu().numpy())
        else:
            kept_masks_cpu.append(mask)

    kept_scores_cpu = []
    for score in kept_scores:
        if isinstance(score, torch.Tensor):
            if score.dim() > 0:
                kept_scores_cpu.append(score.cpu().numpy())
            else:
                kept_scores_cpu.append(score.item())
        else:
            kept_scores_cpu.append(score)

    # 转换filtered_data中的masks和scores
    filtered_data_cpu = {}
    for reason, data in filtered_data.items():
        if isinstance(data, dict) and 'masks' in data:
            filtered_data_cpu[reason] = {
                'count': data['count'],
                'masks': [],
                'scores': []
            }
            for mask in data['masks']:
                if isinstance(mask, torch.Tensor):
                    filtered_data_cpu[reason]['masks'].append(mask.cpu().numpy())
                else:
                    filtered_data_cpu[reason]['masks'].append(mask)

            for score in data['scores']:
                if isinstance(score, torch.Tensor):
                    if score.dim() > 0:
                        filtered_data_cpu[reason]['scores'].append(score.cpu().numpy())
                    else:
                        filtered_data_cpu[reason]['scores'].append(score.item())
                else:
                    filtered_data_cpu[reason]['scores'].append(score)
        else:
            filtered_data_cpu[reason] = data

    num_detected = len(kept_masks_cpu)
    num_filtered = filtered_data_cpu['total_filtered']
    avg_score = np.mean(kept_scores_cpu) if kept_scores_cpu else 0

    # 创建2x2的子图布局
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    fig.suptitle(f'Step1 Detection with Confidence Filter - Tile {tile_index}',
                 fontsize=18, fontweight='bold')

    # 子图1: 原图
    axes[0, 0].imshow(tile_np)
    axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    # 子图2: 原图 + 保留的mask + 已过滤的mask(彩色)
    axes[0, 1].imshow(tile_np)

    # 先绘制已过滤的mask(彩色)
    # 合并所有已过滤的mask
    all_filtered_masks = []
    all_filtered_scores = []
    all_filtered_reasons = []

    for reason in ['size', 'nms', 'dark', 'edge', 'confidence']:  # 【Step1新增】添加confidence
        if reason in filtered_data_cpu:
            all_filtered_masks.extend(filtered_data_cpu[reason]['masks'])
            all_filtered_scores.extend(filtered_data_cpu[reason]['scores'])
            all_filtered_reasons.extend([reason] * len(filtered_data_cpu[reason]['masks']))

    draw_filtered_masks(axes[0, 1], all_filtered_masks, all_filtered_scores, all_filtered_reasons)

    # 再绘制保留的mask(红色)
    draw_masks(axes[0, 1], kept_masks_cpu, color=MASK_COLOR, alpha=MASK_ALPHA)

    # 统计信息(根据显示状态调整显示)
    visible_filters = []
    if SHOW_SIZE_FILTERED:
        visible_filters.append(f"Size: {filtered_data_cpu.get('size', {}).get('count', 0)}")
    if SHOW_NMS_FILTERED:
        visible_filters.append(f"NMS: {filtered_data_cpu.get('nms', {}).get('count', 0)}")
    if SHOW_DARK_FILTERED:
        visible_filters.append(f"Dark: {filtered_data_cpu.get('dark', {}).get('count', 0)}")
    if SHOW_EDGE_FILTERED:
        visible_filters.append(f"Edge: {filtered_data_cpu.get('edge', {}).get('count', 0)}")
    if SHOW_CONFIDENCE_FILTERED:  # 【Step1新增】
        visible_filters.append(f"Conf: {filtered_data_cpu.get('confidence', {}).get('count', 0)}")

    filter_summary = ", ".join(visible_filters) if visible_filters else "None"

    axes[0, 1].set_title(f'Masks (Kept + Filtered)\nKept: {num_detected}, Filtered: {num_filtered}\n{filter_summary}',
                         fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')

    # 子图3: 原图 + 边界框(带分数和尺寸)
    axes[1, 0].imshow(tile_np)
    draw_boxes_with_scores(
        axes[1, 0], kept_masks_cpu, kept_scores_cpu,
        color=BOX_COLOR,
        linewidth=BOX_LINEWIDTH,
        text_color=TEXT_COLOR,
        font_size=FONT_SIZE,
        text_bbox_color=TEXT_BBOX_COLOR,
        show_box_size=SHOW_BOX_SIZE,
        box_size_format=BOX_SIZE_FORMAT,
        box_size_font_size=BOX_SIZE_FONT_SIZE,
        show_confidence=SHOW_CONFIDENCE,
        confidence_font_size=FONT_SIZE-2
    )
    axes[1, 0].set_title(f'Box with Scores & Sizes\nKept: {num_detected}, Avg Score: {avg_score:.3f}',
                         fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')

    # 子图4: 原图 + mask + 边界框(带分数和尺寸)
    axes[1, 1].imshow(tile_np)
    draw_masks(axes[1, 1], kept_masks_cpu, color=MASK_COLOR, alpha=MASK_ALPHA)
    draw_boxes_with_scores(
        axes[1, 1], kept_masks_cpu, kept_scores_cpu,
        color=BOX_COLOR,
        linewidth=BOX_LINEWIDTH,
        text_color=TEXT_COLOR,
        font_size=FONT_SIZE,
        text_bbox_color=TEXT_BBOX_COLOR,
        show_box_size=SHOW_BOX_SIZE,
        box_size_format=BOX_SIZE_FORMAT,
        box_size_font_size=BOX_SIZE_FONT_SIZE,
        show_confidence=SHOW_CONFIDENCE,
        confidence_font_size=FONT_SIZE-2
    )
    axes[1, 1].set_title(f'Mask + Box with Scores\nKept: {num_detected}, Avg Score: {avg_score:.3f}',
                         fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')

    # 添加图例说明过滤颜色(根据显示状态动态生成)
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, color=MASK_COLOR + [MASK_ALPHA],
                     label=f'Kept ({num_detected})')
    ]

    if SHOW_SIZE_FILTERED:
        legend_elements.append(
            plt.Rectangle((0, 0), 1, 1, color=FILTERED_COLOR_SIZE + [FILTERED_MASK_ALPHA],
                         label=f'Size Filter ({filtered_data.get("size", {}).get("count", 0)})')
        )
    if SHOW_NMS_FILTERED:
        legend_elements.append(
            plt.Rectangle((0, 0), 1, 1, color=FILTERED_COLOR_NMS + [FILTERED_MASK_ALPHA],
                         label=f'NMS Filter ({filtered_data.get("nms", {}).get("count", 0)})')
        )
    if SHOW_DARK_FILTERED:
        legend_elements.append(
            plt.Rectangle((0, 0), 1, 1, color=FILTERED_COLOR_DARK + [FILTERED_MASK_ALPHA],
                         label=f'Dark Filter ({filtered_data.get("dark", {}).get("count", 0)})')
        )
    if SHOW_EDGE_FILTERED:
        legend_elements.append(
            plt.Rectangle((0, 0), 1, 1, color=FILTERED_COLOR_EDGE + [FILTERED_MASK_ALPHA],
                         label=f'Edge Filter ({filtered_data.get("edge", {}).get("count", 0)})')
        )
    if SHOW_CONFIDENCE_FILTERED:  # 【Step1新增】
        legend_elements.append(
            plt.Rectangle((0, 0), 1, 1, color=FILTERED_COLOR_CONFIDENCE + [FILTERED_MASK_ALPHA],
                         label=f'Conf Filter ({filtered_data.get("confidence", {}).get("count", 0)})')
        )

    # 计算图例列数
    num_legend_items = len(legend_elements)
    legend_ncols = min(num_legend_items, 5)

    fig.legend(handles=legend_elements, loc='lower center', ncol=legend_ncols,
              bbox_to_anchor=(0.5, -0.02), fontsize=10)

    plt.tight_layout()
    result_path = output_path / f"detection_{tile_index}.png"
    plt.savefig(result_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ 检测对比图已保存: {result_path}")
    plt.close()


def split_image_with_overlap(image, tile_size=1000, overlap_ratio=0.5):
    """
    将图像分割成重叠的小图

    参数:
        image: PIL Image
        tile_size: 小图尺寸
        overlap_ratio: 重叠比例 (0.5表示50%重叠)

    返回:
        tiles: 小图列表
    """
    width, height = image.size
    overlap_pixels = int(tile_size * overlap_ratio)
    step_size = tile_size - overlap_pixels

    print(f"\n图像分割参数:")
    print(f"  原图尺寸: {width}x{height}")
    print(f"  小图尺寸: {tile_size}x{tile_size}")
    print(f"  重叠像素: {overlap_pixels}")
    print(f"  步长: {step_size}")

    tiles = []

    # 计算行列数
    cols = (width - overlap_pixels) // step_size + (1 if (width - overlap_pixels) % step_size > 0 else 0)
    rows = (height - overlap_pixels) // step_size + (1 if (height - overlap_pixels) % step_size > 0 else 0)

    print(f"  分割网格: {rows}行 x {cols}列 = {rows * cols}个小图\n")

    for row in range(rows):
        for col in range(cols):
            # 计算左上角坐标
            x = col * step_size
            y = row * step_size

            # 确保不超出图像边界
            if x + tile_size > width:
                x = width - tile_size
            if y + tile_size > height:
                y = height - tile_size

            # 裁剪小图
            tile = image.crop((x, y, x + tile_size, y + tile_size))

            tiles.append({
                'image': tile,
                'x': x,
                'y': y,
                'row': row,
                'col': col,
                'index': f"{row:03d}_{col:03d}"
            })

    return tiles


# ============================================================
# Mask保存和加载函数(显存优化)
# ============================================================

def save_tile_masks_to_disk(tile_index: int, masks: List, scores: List, output_path: Path):
    """
    保存小图的mask和scores到本地NPY文件 (GPU兼容版本)

    参数:
        tile_index: 小图索引
        masks: mask列表 (可以是GPU tensor或numpy数组)
        scores: 分数列表 (可以是GPU tensor或numpy数组)
        output_path: 输出路径
    """
    # 创建masks子目录
    masks_dir = output_path / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    # 转换GPU tensor为CPU numpy数组
    masks_cpu = []
    for mask in masks:
        if isinstance(mask, torch.Tensor):
            masks_cpu.append(mask.cpu().numpy())
        else:
            masks_cpu.append(mask)

    scores_cpu = []
    for score in scores:
        if isinstance(score, torch.Tensor):
            scores_cpu.append(score.cpu().numpy() if score.dim() > 0 else score.item())
        else:
            scores_cpu.append(score)

    # 保存mask
    masks_path = masks_dir / f"{tile_index}_masks.npy"
    np.save(masks_path, masks_cpu)

    # 保存scores
    scores_path = masks_dir / f"{tile_index}_scores.npy"
    np.save(scores_path, scores_cpu)

    print(f"  ✓ Mask数据已保存: {masks_path.name}")


def load_tile_masks_from_disk(tile_index: int, output_path: Path) -> Tuple[List, List]:
    """
    从本地NPY文件加载小图的mask和scores

    参数:
        tile_index: 小图索引
        output_path: 输出路径

    返回:
        masks: mask列表 (numpy数组列表)
        scores: 分数列表
    """
    masks_dir = output_path / "masks"

    # 加载mask
    masks_path = masks_dir / f"{tile_index}_masks.npy"
    masks = np.load(masks_path, allow_pickle=True)

    # 加载scores
    scores_path = masks_dir / f"{tile_index}_scores.npy"
    scores = np.load(scores_path, allow_pickle=True).tolist()

    return masks, scores


# ============================================================
# Big Mask管理函数
# ============================================================

def save_big_masks(final_masks: List[np.ndarray],
                   final_scores: List[float],
                   output_path: Path,
                   image_size: Tuple[int, int]) -> None:
    """
    保存big_mask数据到NPZ文件

    参数:
        final_masks: 最终的mask列表（10000x10000）
        final_scores: 最终的分数列表
        output_path: 输出路径
        image_size: 图像尺寸 (width, height)
    """
    from datetime import datetime

    # 创建big_mask目录
    big_mask_dir = output_path / "big_mask"
    big_mask_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "version": "1.0",
        "total_masks": len(final_masks),
        "image_size": list(image_size),
        "created_at": datetime.now().isoformat(),
        "masks": []
    }

    print(f"  保存 {len(final_masks)} 个mask到big_mask/...")

    for idx, (mask, score) in enumerate(zip(final_masks, final_scores), start=1):
        # 计算元数据
        bbox = get_mask_bbox(mask)
        center = get_mask_center(mask) if bbox else None
        area = int(mask.sum())

        # 准备NPZ数据
        mask_data = {
            'mask': mask,
            'bbox': np.array(bbox) if bbox else np.array([0, 0, 0, 0]),
            'center': np.array(center) if center else np.array([0, 0]),
            'score': score,
            'area': area,
            'mask_id': idx
        }

        # 保存NPZ文件
        mask_filename = f"mask_{idx:04d}.npz"
        mask_path = big_mask_dir / mask_filename
        np.savez_compressed(mask_path, **mask_data)

        # 添加到manifest
        manifest["masks"].append({
            "mask_id": idx,
            "file": mask_filename,
            "bbox": list(bbox) if bbox else [0, 0, 0, 0],
            "score": float(score),
            "area": area
        })

        # 每50个打印进度
        if idx % 50 == 0:
            print(f"    已保存 {idx}/{len(final_masks)} 个mask...")

    # 保存manifest
    manifest_path = big_mask_dir / "manifest.json"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"  ✓ big_mask数据已保存: {big_mask_dir}")


def load_big_masks(work_dir: Path) -> Optional[List[Dict]]:
    """
    从指定工作目录加载big_mask数据

    参数:
        work_dir: 工作目录路径（如 results/work5）

    返回:
        mask_list: mask数据字典列表，如果出错则返回None
        [
            {
                'mask': np.array,
                'mask_id': 1,
                'bbox': [ymin, xmin, ymax, xmax],
                'score': 0.95,
                ...
            },
            ...
        ]
    """
    big_mask_dir = work_dir / "big_mask"
    manifest_path = big_mask_dir / "manifest.json"

    if not big_mask_dir.exists() or not manifest_path.exists():
        print(f"  警告: big_mask数据不存在: {big_mask_dir}")
        return None

    try:
        # 读取manifest
        with open(manifest_path, 'r', encoding='utf-8') as f:
            manifest = json.load(f)

        print(f"  加载big_mask数据: {manifest['total_masks']} 个mask")

        mask_list = []
        for mask_info in manifest['masks']:
            mask_path = big_mask_dir / mask_info['file']

            # 加载NPZ文件
            mask_data = np.load(mask_path)

            mask_dict = {
                'mask': mask_data['mask'],
                'mask_id': int(mask_data['mask_id']),
                'bbox': mask_data['bbox'].tolist(),
                'center': mask_data['center'].tolist(),
                'score': float(mask_data['score']),
                'area': int(mask_data['area'])
            }

            mask_list.append(mask_dict)

        # 按mask_id排序
        mask_list.sort(key=lambda x: x['mask_id'])

        return mask_list

    except Exception as e:
        print(f"  错误: 加载big_mask失败 - {e}")
        return None


def create_true_mask_prompts(big_masks: List[Dict],
                             bad_mask_json_path: Path,
                             output_path: Path) -> Optional[Dict]:
    """
    从big_mask创建true_mask prompt数据

    1. 读取bad_mask.json
    2. 排除bad_mask中列出的mask编号
    3. 将剩余mask的置信度设置为100%
    4. 返回prompt数据

    参数:
        big_masks: 从load_big_masks()加载的mask列表
        bad_mask_json_path: bad_mask.json文件路径
        output_path: 当前任务的输出路径（用于保存true_mask）

    返回:
        prompt_data: 包含masks、bboxes等信息的字典
    """
    from datetime import datetime

    # 读取bad_mask.json（纯数组）
    if bad_mask_json_path.exists():
        try:
            with open(bad_mask_json_path, 'r', encoding='utf-8') as f:
                bad_mask_ids = set(json.load(f))  # 直接是数组
            print(f"  排除bad_mask: {len(bad_mask_ids)} 个")
        except Exception as e:
            print(f"  警告: 读取bad_mask.json失败 - {e}，使用所有mask")
            bad_mask_ids = set()
    else:
        print(f"  bad_mask.json不存在，使用所有mask")
        bad_mask_ids = set()

    # 过滤掉bad_mask
    filtered_masks = [m for m in big_masks if m['mask_id'] not in bad_mask_ids]

    print(f"  有效mask数: {len(filtered_masks)}/{len(big_masks)}")

    if len(filtered_masks) == 0:
        print(f"  警告: 没有有效的mask可用")
        return None

    # 准备NPZ数据
    masks_list = [m['mask'] for m in filtered_masks]  # 保持为list
    bboxes_array = np.array([m['bbox'] for m in filtered_masks])
    centers_array = np.array([m['center'] for m in filtered_masks])
    scores_array = np.ones(len(filtered_masks), dtype=np.float32)  # 全部设为1.0
    mask_ids_array = np.array([m['mask_id'] for m in filtered_masks])

    prompt_data = {
        'masks': masks_list,  # 保持为列表，避免内存爆炸
        'bboxes': bboxes_array,
        'centers': centers_array,
        'scores': scores_array,
        'mask_ids': mask_ids_array,
        'total_count': len(filtered_masks),
        'created_at': datetime.now().isoformat()
    }

    # 保存到true_mask目录
    true_mask_dir = output_path / "true_mask"
    true_mask_dir.mkdir(parents=True, exist_ok=True)

    npz_path = true_mask_dir / "prompt_masks.npz"
    np.savez_compressed(npz_path, **prompt_data)

    # 保存metadata
    metadata = {
        'source_work_dir': str(bad_mask_json_path.parent),
        'total_count': len(filtered_masks),
        'excluded_count': len(bad_mask_ids),
        'excluded_ids': list(bad_mask_ids),
        'created_at': prompt_data['created_at']
    }

    metadata_path = true_mask_dir / "metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"  ✓ true_mask数据已保存: {true_mask_dir}")

    return prompt_data


def create_notrue_mask_from_bad(big_masks: List[Dict],
                                bad_mask_json_path: Path,
                                output_path: Path,
                                previous_notrue_data: Optional[Dict] = None) -> Optional[Dict]:
    """
    从 bad_mask.json 自动生成负样本数据

    功能：
    1. 读取 bad_mask.json 中的 mask ID
    2. 从 big_masks 中提取被标记的 mask（与 true_mask 相反）
    3. 将 score 设置为 0.0（负样本置信度）
    4. 合并之前的 notrue_mask（继承机制）
    5. 保存到 notrue_mask/prompt_masks.npz

    参数:
        big_masks: 从 load_big_masks() 加载的 mask 列表
        bad_mask_json_path: bad_mask.json 文件路径
        output_path: 当前任务的输出路径（用于保存 notrue_mask）
        previous_notrue_data: 从上一个任务继承的负样本数据

    返回:
        prompt_data: 包含 masks、bboxes 等信息的字典
    """
    from datetime import datetime

    # 读取 bad_mask.json（纯数组）
    if bad_mask_json_path.exists():
        try:
            with open(bad_mask_json_path, 'r', encoding='utf-8') as f:
                bad_mask_ids = set(json.load(f))  # 直接是数组
            print(f"  从 bad_mask.json 读取到 {len(bad_mask_ids)} 个负样本")
        except Exception as e:
            print(f"  警告: 读取 bad_mask.json 失败 - {e}")
            bad_mask_ids = set()
    else:
        print(f"  bad_mask.json 不存在，无法生成负样本")
        bad_mask_ids = set()

    # 提取被标记的 mask（与 true_mask 相反）
    bad_masks = [m for m in big_masks if m['mask_id'] in bad_mask_ids]

    if len(bad_masks) == 0 and not previous_notrue_data:
        print(f"  没有负样本数据可用")
        return None

    # 准备当前批次的负样本数据
    current_masks_list = []
    current_bboxes_list = []
    current_centers_list = []
    current_mask_ids_list = []

    if len(bad_masks) > 0:
        current_masks_list = [m['mask'] for m in bad_masks]
        current_bboxes_list = [m['bbox'] for m in bad_masks]
        current_centers_list = [m['center'] for m in bad_masks]
        current_mask_ids_list = [m['mask_id'] for m in bad_masks]

    # 合并之前的负样本（继承机制）
    if previous_notrue_data and len(previous_notrue_data['masks']) > 0:
        print(f"  从上一次任务继承 {len(previous_notrue_data['masks'])} 个负样本")

        # 合并数据
        all_masks = current_masks_list + list(previous_notrue_data['masks'])
        all_bboxes = np.vstack([current_bboxes_list, previous_notrue_data['bboxes']]) if current_bboxes_list else previous_notrue_data['bboxes']
        all_centers = np.vstack([current_centers_list, previous_notrue_data['centers']]) if current_centers_list else previous_notrue_data['centers']
        all_mask_ids = np.concatenate([current_mask_ids_list, previous_notrue_data['mask_ids']]) if current_mask_ids_list else previous_notrue_data['mask_ids']

        total_count = len(all_masks)
    else:
        all_masks = current_masks_list
        all_bboxes = np.array(current_bboxes_list) if current_bboxes_list else np.array([])
        all_centers = np.array(current_centers_list) if current_centers_list else np.array([])
        all_mask_ids = np.array(current_mask_ids_list) if current_mask_ids_list else np.array([])
        total_count = len(all_masks)

    # 设置 score 为 0.0（负样本置信度）
    scores_array = np.zeros(total_count, dtype=np.float32)

    prompt_data = {
        'masks': all_masks,  # 保持为列表
        'bboxes': all_bboxes,
        'centers': all_centers,
        'scores': scores_array,  # 全部设为 0.0
        'mask_ids': all_mask_ids,
        'total_count': total_count,
        'created_at': datetime.now().isoformat()
    }

    # 保存到 notrue_mask 目录
    notrue_mask_dir = output_path / "notrue_mask"
    notrue_mask_dir.mkdir(parents=True, exist_ok=True)

    npz_path = notrue_mask_dir / "prompt_masks.npz"
    np.savez_compressed(npz_path, **prompt_data)

    # 保存 metadata
    metadata = {
        'source_work_dir': str(bad_mask_json_path.parent),
        'current_count': len(bad_masks),
        'inherited_count': previous_notrue_data['total_count'] if previous_notrue_data else 0,
        'total_count': total_count,
        'created_at': prompt_data['created_at']
    }

    metadata_path = notrue_mask_dir / "metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"  ✓ notrue_mask 数据已保存: {notrue_mask_dir}")
    print(f"    总负样本数量: {total_count} 个 (新增 {len(bad_masks)} 个, 继承 {metadata['inherited_count']} 个)")

    return prompt_data


def load_notrue_mask_prompts(notrue_mask_dir: Path) -> Optional[Dict]:
    """
    加载 notrue_mask 数据

    参数:
        notrue_mask_dir: notrue_mask 目录路径

    返回:
        prompt_data: 包含 masks、bboxes 等信息的字典，如果不存在则返回 None
    """
    npz_path = notrue_mask_dir / "prompt_masks.npz"

    if not npz_path.exists():
        return None

    try:
        data = np.load(npz_path, allow_pickle=True)
        prompt_data = {
            'masks': data['masks'].tolist() if 'masks' in data else [],
            'bboxes': data['bboxes'] if 'bboxes' in data else np.array([]),
            'centers': data['centers'] if 'centers' in data else np.array([]),
            'scores': data['scores'] if 'scores' in data else np.array([]),
            'mask_ids': data['mask_ids'] if 'mask_ids' in data else np.array([]),
            'total_count': int(data['total_count']) if 'total_count' in data else 0
        }
        return prompt_data
    except Exception as e:
        print(f"  警告: 加载 notrue_mask 失败 - {e}")
        return None


# ============================================================
# 逐层合并相关函数
# ============================================================

def merge_layer_recursive(tiles_data: List[Dict], resized_image: Image.Image,
                         tile_size: int, overlap_ratio: float,
                         total_rows: int, total_cols: int,
                         output_path: Path, current_level: int = 0) -> Tuple[np.ndarray, List, List]:
    """
    递归逐层合并: 400→100→25→6→1
    每合并完一层立即释放该层所有图片的内存

    参数:
        tiles_data: 当前层小图的元数据列表
        resized_image: 原始大图
        tile_size: 小图尺寸
        overlap_ratio: 重叠比例
        total_rows: 总行数
        total_cols: 总列数
        output_path: 输出路径
        current_level: 当前层级(用于日志)

    返回:
        final_image: 最终合并的图像
        final_masks: 最终合并的mask列表
        final_scores: 最终合并的分数列表
    """
    overlap_pixels = int(tile_size * overlap_ratio)
    step_size = tile_size - overlap_pixels

    # 计算当前层的网格大小
    current_rows = int(np.ceil(total_rows / (2 ** current_level)))
    current_cols = int(np.ceil(total_cols / (2 ** current_level)))

    num_tiles = len(tiles_data)
    print(f"\n{'='*70}")
    print(f"【层级 {current_level}】合并 {num_tiles} 张图 → {max(1, num_tiles // 4)} 张")
    print(f"  网格: {current_rows}行 x {current_cols}列")
    print(f"{'='*70}")

    # 如果只剩1张或无法再合并,直接返回
    if num_tiles <= 1:
        print(f"  ✓ 合并完成,返回最终结果")
        if num_tiles == 1 and tiles_data[0] is not None:
            # 加载最后一张图的mask
            tile_index = tiles_data[0]['index']
            masks, scores = load_tile_masks_from_disk(tile_index, output_path)
            # 使用原图作为底图
            final_image = np.array(resized_image)
            return final_image, masks, scores
        return np.array(resized_image), [], []

    # 按2x2网格分组
    merged_tiles_data = []
    merge_groups = []

    for i in range(0, num_tiles, 4):
        group = tiles_data[i:i+4]
        if len(group) < 4:
            # 边界情况,不足4张的保留
            merge_groups.append((group, False))
        else:
            merge_groups.append((group, True))

    print(f"  分成 {len(merge_groups)} 组进行合并...")

    # 合并每一组
    for group_idx, (group, should_merge) in enumerate(merge_groups):
        if not should_merge:
            # 不足4张,直接保留
            merged_tiles_data.extend(group)
            continue

        # 从这4张图中加载mask
        group_masks_with_info = []
        for tile_info in group:
            if tile_info is None:
                continue

            row = tile_info['row']
            col = tile_info['col']
            tile_index = tile_info['index']

            # 从本地加载mask
            masks, scores = load_tile_masks_from_disk(tile_index, output_path)

            # 计算在大图中的绝对位置
            y_offset = row * step_size
            x_offset = col * step_size

            # 收集mask信息
            for mask, score in zip(masks, scores):
                group_masks_with_info.append({
                    'mask': mask,
                    'score': score,
                    'x_offset': x_offset,
                    'y_offset': y_offset
                })

            # 立即释放当前小图的mask
            del masks, scores
            gc.collect()

        # 合并这一组的mask,处理重叠
        if group_masks_with_info:
            merged_masks, merged_scores = resolve_overlapping_masks(
                group_masks_with_info, tile_size * 2
            )

            # 保存合并后的mask到磁盘
            merged_tile_index = f"merged_level{current_level+1}_group{group_idx}"
            save_tile_masks_to_disk(merged_tile_index, merged_masks, merged_scores, output_path)

            # 计算合并后在新网格中的位置
            base_row = group[0]['row'] if group[0] else 0
            base_col = group[0]['col'] if group[0] else 0

            # 添加到下一层的tiles_data
            merged_tiles_data.append({
                'row': base_row // 2,
                'col': base_col // 2,
                'index': merged_tile_index
            })

            # 立即释放
            del merged_masks, merged_scores, group_masks_with_info
            gc.collect()

        print(f"  组 {group_idx+1}/{len(merge_groups)}: {len(group)}张 → {len(merged_masks) if group_masks_with_info else 0}个mask")

    # 删除当前层的所有NPY文件,释放磁盘空间(可选)
    if current_level > 0:
        masks_dir = output_path / "masks"
        pattern = f"*_level{current_level}_*.npy"
        for f in masks_dir.glob(pattern):
            try:
                f.unlink()
            except:
                pass

    # 递归处理下一层
    return merge_layer_recursive(
        merged_tiles_data, resized_image, tile_size * 2,
        overlap_ratio, total_rows, total_cols,
        output_path, current_level + 1
    )


# ============================================================
# 合并相关函数
# ============================================================

def merge_all_tiles_to_final(tiles_data: List[Dict], resized_image: Image.Image,
                             tile_size: int, overlap_ratio: float,
                             total_rows: int, total_cols: int,
                             output_path: Path) -> Tuple[np.ndarray, List, List]:
    """
    将所有小图直接合并到最终的10000x10000大图
    - 从本地按需加载mask,处理完立即释放
    - 显存友好型合并

    参数:
        tiles_data: 所有小图的元数据列表(只包含row,col,index,不包含大对象)
        resized_image: 原始大图(用于填充未推理区域)
        tile_size: 小图尺寸
        overlap_ratio: 重叠比例
        total_rows: 总行数
        total_cols: 总列数
        output_path: 输出路径(用于加载mask)

    返回:
        final_image: 最终10000x10000的大图
        final_masks: 最终合并的mask列表
        final_scores: 最终合并的分数列表
    """
    overlap_pixels = int(tile_size * overlap_ratio)
    step_size = tile_size - overlap_pixels

    # 创建最终大图
    final_width, final_height = resized_image.size
    final_image = np.zeros((final_height, final_width, 3), dtype=np.uint8)

    print(f"\n开始合并到最终大图:")
    print(f"  目标尺寸: {final_width}x{final_height}")
    print(f"  网格: {total_rows}行 x {total_cols}列")

    # 收集所有mask信息
    all_masks_with_info = []

    # 首先用原始图像填充
    print(f"  使用原始图像填充底图...")
    final_image = np.array(resized_image)

    # 然后覆盖已推理的小图,从本地加载mask
    processed_count = 0
    for tile_info in tiles_data:
        if tile_info is None:
            continue

        row = tile_info['row']
        col = tile_info['col']
        tile_index = tile_info['index']

        # 从本地加载mask和scores
        masks, scores = load_tile_masks_from_disk(tile_index, output_path)

        # 计算在大图中的绝对位置
        y_offset = row * step_size
        x_offset = col * step_size

        # 收集mask信息用于最终的大图标注
        for mask, score in zip(masks, scores):
            all_masks_with_info.append({
                'mask': mask,
                'score': score,
                'x_offset': x_offset,
                'y_offset': y_offset
            })

        processed_count += 1

        # 立即释放当前小图的mask,节省显存
        del masks, scores
        gc.collect()

    print(f"  已处理小图数: {processed_count}")
    print(f"  收集到mask数: {len(all_masks_with_info)}")

    # 合并所有mask,处理重叠
    final_masks, final_scores = resolve_overlapping_masks(
        all_masks_with_info, final_height
    )

    print(f"  最终mask数: {len(final_masks)}")

    return final_image, final_masks, final_scores


def resolve_overlapping_masks(masks_with_info: List[Dict], image_size: int) -> Tuple[List, List]:
    """
    解决重叠mask的问题,根据策略选择保留哪个mask (GPU优化版本)

    参数:
        masks_with_info: 包含mask、score和位置信息的字典列表
        image_size: 图像尺寸

    返回:
        final_masks: 最终的mask列表
        final_scores: 最终的分数列表
    """
    if not masks_with_info:
        return [], []

    print(f"  resolve_overlapping_masks: 输入 {len(masks_with_info)} 个mask")

    # 检查GPU可用性
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  使用设备: {device}")

    # 第一步：收集所有mask信息，不创建大图mask以节省内存
    mask_info_list = []
    all_scores = []
    all_centers = []

    print(f"  收集mask信息...")
    for idx, info in enumerate(masks_with_info):
        mask = info['mask']
        score = info['score']
        x_offset = info['x_offset']
        y_offset = info['y_offset']

        # 计算mask在大图中的边界框
        y_end = min(y_offset + mask.shape[0], image_size)
        x_end = min(x_offset + mask.shape[1], image_size)

        # 计算mask中心（直接在原始mask上计算）
        mask_y, mask_x = torch.where(torch.from_numpy(mask))
        if len(mask_y) > 0:
            cy = mask_y.float().mean().item() + y_offset
            cx = mask_x.float().mean().item() + x_offset
            center = (cy, cx)
        else:
            center = None

        mask_info_list.append({
            'mask': mask,  # 保留原始小mask
            'score': score,
            'x_offset': x_offset,
            'y_offset': y_offset,
            'bbox': (y_offset, x_offset, y_end, x_end),
            'center': center
        })
        all_scores.append(score)
        all_centers.append(center)

    print(f"  开始处理重叠(GPU加速)...")

    # 第二步：处理重叠（优化版本 - 只处理可能重叠的mask对）
    keep = [True] * len(mask_info_list)
    processed_pairs = 0
    total_possible_pairs = len(mask_info_list) * (len(mask_info_list) - 1) // 2

    for i in range(len(mask_info_list)):
        if not keep[i]:
            continue

        bbox_i = mask_info_list[i]['bbox']

        for j in range(i + 1, len(mask_info_list)):
            if not keep[j]:
                continue

            bbox_j = mask_info_list[j]['bbox']

            # 快速检查：边界框是否相交
            y1_min, x1_min, y1_max, x1_max = bbox_i
            y2_min, x2_min, y2_max, x2_max = bbox_j

            # 如果边界框不相交，跳过（快速过滤）
            if (y1_max <= y2_min or y2_max <= y1_min or
                x1_max <= x2_min or x2_max <= x1_min):
                processed_pairs += 1
                continue

            # 有边界框重叠，计算实际mask重叠
            mask_i = mask_info_list[i]['mask']
            mask_j = mask_info_list[j]['mask']
            x_off_i = mask_info_list[i]['x_offset']
            y_off_i = mask_info_list[i]['y_offset']
            x_off_j = mask_info_list[j]['x_offset']
            y_off_j = mask_info_list[j]['y_offset']

            # 计算重叠区域
            overlap_y_min = max(y_off_i, y_off_j)
            overlap_x_min = max(x_off_i, x_off_j)
            overlap_y_max = min(y_off_i + mask_i.shape[0], y_off_j + mask_j.shape[0])
            overlap_x_max = min(x_off_i + mask_i.shape[1], x_off_j + mask_j.shape[1])

            # 提取重叠区域的mask部分
            mask_i_region = mask_i[
                overlap_y_min - y_off_i:overlap_y_max - y_off_i,
                overlap_x_min - x_off_i:overlap_x_max - x_off_i
            ]
            mask_j_region = mask_j[
                overlap_y_min - y_off_j:overlap_y_max - y_off_j,
                overlap_x_min - x_off_j:overlap_x_max - x_off_j
            ]

            # 使用GPU计算重叠
            mask_i_tensor = torch.from_numpy(mask_i_region).to(device)
            mask_j_tensor = torch.from_numpy(mask_j_region).to(device)

            overlap = torch.logical_and(mask_i_tensor, mask_j_tensor)
            overlap_count = overlap.sum().item()

            processed_pairs += 1

            # 每5000对打印一次进度
            if processed_pairs % 5000 == 0:
                progress = processed_pairs / total_possible_pairs * 100
                print(f"    进度: {processed_pairs}/{total_possible_pairs} ({progress:.1f}%)")

            if overlap_count > 0:
                # 有重叠，需要选择保留哪个
                if MERGE_STRATEGY == 'center_distance':
                    center1 = all_centers[i]
                    center2 = all_centers[j]

                    if center1 is None or center2 is None:
                        if all_scores[i] >= all_scores[j]:
                            keep[j] = False
                        else:
                            keep[i] = False
                        continue

                    # 计算到图像中心的距离
                    image_center = image_size / 2.0
                    dist1 = np.sqrt((center1[0] - image_center)**2 + (center1[1] - image_center)**2)
                    dist2 = np.sqrt((center2[0] - image_center)**2 + (center2[1] - image_center)**2)

                    if abs(dist1 - dist2) < 5:
                        if all_scores[i] >= all_scores[j]:
                            keep[j] = False
                        else:
                            keep[i] = False
                    else:
                        if dist1 < dist2:
                            keep[j] = False
                        else:
                            keep[i] = False

                elif MERGE_STRATEGY == 'confidence_only':
                    if all_scores[i] >= all_scores[j]:
                        keep[j] = False
                    else:
                        keep[i] = False

    # 第三步：创建最终的完整mask（只对保留的mask）
    print(f"  生成最终mask...")
    final_masks = []
    final_scores = []

    for i in range(len(mask_info_list)):
        if keep[i]:
            info = mask_info_list[i]
            mask = info['mask']
            x_offset = info['x_offset']
            y_offset = info['y_offset']

            # 创建完整的大图mask
            full_mask = np.zeros((image_size, image_size), dtype=bool)
            y_end = min(y_offset + mask.shape[0], image_size)
            x_end = min(x_offset + mask.shape[1], image_size)
            full_mask[y_offset:y_end, x_offset:x_end] = mask[:y_end-y_offset, :x_end-x_offset]

            final_masks.append(full_mask)
            final_scores.append(all_scores[i])

    print(f"  处理完成: {len(final_masks)}/{len(mask_info_list)} 个mask被保留")

    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_masks, final_scores


def save_separated_visualizations(final_image: np.ndarray, final_masks: List,
                                   final_scores: List, output_path: Path,
                                   resized_image: Image.Image):
    """
    分别保存纯mask图、纯框图、mask+框图(10000x10000)，
    然后压缩生成对比渲染图
    使用PIL绘制大图,避免matplotlib内存溢出

    参数:
        final_image: 最终合并的图像(10000x10000)
        final_masks: 最终合并的mask列表
        final_scores: 最终合并的分数列表
        output_path: 输出路径
        resized_image: 原始大图(用于压缩)
    """
    from PIL import ImageDraw, ImageFont

    num_detected = len(final_masks)
    avg_score = np.mean(final_scores) if final_scores else 0

    print(f"\n生成10000x10000完整可视化图(使用PIL绘制):")
    print(f"  检测到 {num_detected} 个mask")
    print(f"  平均分数: {avg_score:.3f}")

    if num_detected > 0:
        print(f"  第一个mask尺寸: {final_masks[0].shape}")
        print(f"  第一个mask中True的数量: {final_masks[0].sum()}")

    # 转换numpy数组到PIL Image
    print(f"  转换图像格式...")
    final_pil = Image.fromarray(final_image)
    del final_image
    gc.collect()

    # 1. 保存纯mask图(10000x10000)
    print(f"  [1/3] 生成纯mask图(GPU加速)...")
    print(f"      准备处理 {len(final_masks)} 个mask...")

    # 将图像转换为GPU tensor进行加速
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"      使用设备: {device}")

    # 转换图像到tensor (H, W, 3)
    image_tensor = torch.from_numpy(np.array(final_pil)).float().to(device)  # (H, W, 3)

    # 转换MASK_COLOR到tensor
    mask_color_tensor = torch.tensor(MASK_COLOR, device=device).view(1, 1, 3)  # (1, 1, 3)

    print(f"      开始GPU批处理mask叠加...")

    # 批量处理所有mask
    for idx, mask in enumerate(final_masks):
        # 获取边界框
        bbox = get_mask_bbox(mask)
        if bbox is None:
            print(f"    警告: mask {idx} 没有边界框")
            continue

        rmin, cmin, rmax, cmax = bbox
        # 确保边界在图像范围内
        rmin = max(0, rmin)
        cmin = max(0, cmin)
        rmax = min(image_tensor.shape[0], rmax)
        cmax = min(image_tensor.shape[1], cmax)

        # 将mask转换为GPU tensor
        mask_tensor = torch.from_numpy(mask[rmin:rmax, cmin:cmax]).float().to(device)  # (H, W)
        mask_tensor = mask_tensor.unsqueeze(-1)  # (H, W, 1)

        # 在GPU上创建彩色mask
        color_mask = mask_tensor * mask_color_tensor * MASK_ALPHA * 255  # (H, W, 3)

        # 叠加到图像（GPU操作）
        image_tensor[rmin:rmax, cmin:cmax] += color_mask

        # 每50个打印一次进度
        if (idx + 1) % 50 == 0:
            print(f"      已处理 {idx + 1}/{len(final_masks)} 个mask...")

    print(f"      GPU计算完成，转存到内存...")

    # 转换回numpy并裁剪
    masks_array = torch.clamp(image_tensor, 0, 255).cpu().numpy().astype(np.uint8)

    # 保存
    masks_pil = Image.fromarray(masks_array)
    masks_path = output_path / "masks_only_10000x10000.png"
    masks_pil.save(masks_path, dpi=(300, 300))
    print(f"  ✓ 纯mask图(10000x10000)已保存: {masks_path}")
    del masks_pil, masks_array, image_tensor
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()

    # 2. 保存纯框图(10000x10000)
    print(f"  [2/3] 生成纯框图...")
    boxes_pil = final_pil.copy()
    draw = ImageDraw.Draw(boxes_pil)

    # 尝试加载字体,如果失败使用默认字体
    try:
        # Linux字体路径
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", BIG_IMAGE_CONFIDENCE_FONT_SIZE * 5)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", BIG_IMAGE_CONFIDENCE_FONT_SIZE * 3)
    except:
        font = ImageFont.load_default()
        font_small = ImageFont.load_default()

    for idx, (mask, score) in enumerate(zip(final_masks, final_scores), start=1):
        bbox = get_mask_bbox(mask)
        if bbox is None:
            continue

        rmin, cmin, rmax, cmax = bbox
        width = cmax - cmin
        height = rmax - rmin

        # 转换颜色
        box_color = tuple(int(c * 255) for c in BOX_COLOR) if isinstance(BOX_COLOR, list) else BOX_COLOR

        # 绘制边界框
        draw.rectangle([cmin, rmin, cmax, rmax], outline=box_color, width=BOX_LINEWIDTH)

        # 显示置信度（带序号）
        if BIG_IMAGE_SHOW_CONFIDENCE:
            score_percentage = score * 100
            # 检测是否触碰顶部边缘，如果是则放到右上角并添加*标记
            if rmin - 50 < 0:
                # 触碰顶部，放到框的右上角垂直排列，添加*标记
                score_text = f'({idx}*){score_percentage:.1f}%'
                text_x = cmax + 10
                text_y = rmin
            else:
                # 正常位置：框的左上角上方
                score_text = f'({idx}){score_percentage:.1f}%'
                text_x = cmin
                text_y = rmin - 50
            text_bbox = draw.textbbox((text_x, text_y), score_text, font=font)
            draw.rectangle(text_bbox, fill='red')
            draw.text((text_x, text_y), score_text, fill='white', font=font)

        # 显示框尺寸
        if BIG_IMAGE_SHOW_BOX_SIZE:
            size_text = BOX_SIZE_FORMAT.format(w=width, h=height)
            draw.text((cmax + 10, rmax), size_text, fill='yellow', font=font_small)

    boxes_path = output_path / "boxes_only_10000x10000.png"
    boxes_pil.save(boxes_path, dpi=(300, 300))
    print(f"  ✓ 纯框图(10000x10000)已保存: {boxes_path}")
    del boxes_pil
    gc.collect()

    # 3. 保存mask+框图(10000x10000)
    print(f"  [3/3] 生成mask+框图...")
    # 重新加载mask图并添加框
    combined_pil = Image.open(masks_path).convert('RGB')
    draw = ImageDraw.Draw(combined_pil)

    for idx, (mask, score) in enumerate(zip(final_masks, final_scores), start=1):
        bbox = get_mask_bbox(mask)
        if bbox is None:
            continue

        rmin, cmin, rmax, cmax = bbox
        width = cmax - cmin
        height = rmax - rmin

        box_color = tuple(int(c * 255) for c in BOX_COLOR) if isinstance(BOX_COLOR, list) else BOX_COLOR
        draw.rectangle([cmin, rmin, cmax, rmax], outline=box_color, width=BOX_LINEWIDTH)

        if BIG_IMAGE_SHOW_CONFIDENCE:
            score_percentage = score * 100
            # 检测是否触碰顶部边缘，如果是则放到右上角并添加*标记
            if rmin - 50 < 0:
                # 触碰顶部，放到框的右上角垂直排列，添加*标记
                score_text = f'({idx}*){score_percentage:.1f}%'
                text_x = cmax + 10
                text_y = rmin
            else:
                # 正常位置：框的左上角上方
                score_text = f'({idx}){score_percentage:.1f}%'
                text_x = cmin
                text_y = rmin - 50
            text_bbox = draw.textbbox((text_x, text_y), score_text, font=font)
            draw.rectangle(text_bbox, fill='red')
            draw.text((text_x, text_y), score_text, fill='white', font=font)

        if BIG_IMAGE_SHOW_BOX_SIZE:
            size_text = BOX_SIZE_FORMAT.format(w=width, h=height)
            draw.text((cmax + 10, rmax), size_text, fill='yellow', font=font_small)

    combined_path = output_path / "masks_and_boxes_10000x10000.png"
    combined_pil.save(combined_path, dpi=(300, 300))
    print(f"  ✓ mask+框图(10000x10000)已保存: {combined_path}")
    del combined_pil, final_pil
    gc.collect()

    # 4. 生成压缩对比渲染图 - 从磁盘加载大图
    print(f"\n生成压缩对比渲染图:")

    # 从磁盘加载已保存的大图
    print(f"  从磁盘加载大图用于压缩...")
    masks_only_img = Image.open(masks_path)
    boxes_only_img = Image.open(boxes_path)
    combined_img = Image.open(combined_path)

    # 压缩原始图像到1000x1000
    original_compressed = resized_image.resize((1000, 1000), Image.Resampling.LANCZOS)

    # 压缩三个大图到1000x1000
    print(f"  压缩大图到1000x1000...")
    masks_only_compressed = masks_only_img.resize((1000, 1000), Image.Resampling.LANCZOS)
    boxes_only_compressed = boxes_only_img.resize((1000, 1000), Image.Resampling.LANCZOS)
    combined_compressed = combined_img.resize((1000, 1000), Image.Resampling.LANCZOS)

    # 立即释放加载的大图
    del masks_only_img, boxes_only_img, combined_img
    gc.collect()

    # 生成最终对比渲染图(2x2布局)
    print(f"  生成最终对比图(1000x1000)...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    fig.suptitle(f'Step1 Final Result with Confidence Filter - Compressed 10x\nDetected: {num_detected}, Avg Score: {avg_score:.3f}',
                 fontsize=18, fontweight='bold')

    # 子图1: 压缩原图
    axes[0, 0].imshow(original_compressed)
    axes[0, 0].set_title('Original (10x compressed)', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    # 子图2: 压缩mask图
    axes[0, 1].imshow(masks_only_compressed)
    axes[0, 1].set_title(f'Masks Only - Count: {num_detected}', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')

    # 子图3: 压缩框图
    axes[1, 0].imshow(boxes_only_compressed)
    axes[1, 0].set_title('Boxes Only', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')

    # 子图4: 压缩组合图
    axes[1, 1].imshow(combined_compressed)
    axes[1, 1].set_title('Masks + Boxes', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')

    plt.tight_layout()
    comparison_path = output_path / "final_comparison_10x.png"
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ 最终对比图(1000x1000)已保存: {comparison_path}")
    plt.close()

    # 释放压缩后的图片
    del original_compressed, masks_only_compressed, boxes_only_compressed, combined_compressed
    gc.collect()


def main():
    # 初始化日志记录器，所有print输出将同时保存到train.log文件
    setup_logger(OUTPUT_DIR)

    print("=" * 70)
    print("Step1置信度过滤: test_big图像置信度过滤处理")
    print("=" * 70)
    print(f"\n处理图像: {IMAGE_PATH}")
    print(f"固定参数: threshold={FIXED_THRESHOLD}, mask_threshold={FIXED_MASK_THRESHOLD}")
    print(f"         min_bright_ratio={MIN_BRIGHT_RATIO}, std_multiplier={STD_MULTIPLIER}")
    print(f"         text='{TEXT_PROMPT}'")
    print(f"边缘过滤: enable={ENABLE_EDGE_FILTER}, margin={EDGE_TOUCH_MARGIN}像素")
    print(f"【Step1新增】置信度过滤: enable={ENABLE_CONFIDENCE_FILTER}, threshold={MIN_CONFIDENCE_THRESHOLD*100:.0f}%")
    print(f"合并功能: enable={ENABLE_MERGE}, strategy={MERGE_STRATEGY}")

    # 显示已过滤mask的可视化配置
    print(f"已过滤mask可视化:")
    print(f"  尺寸过滤: {'显示' if SHOW_SIZE_FILTERED else '隐藏'} (黄色)")
    print(f"  NMS抑制: {'显示' if SHOW_NMS_FILTERED else '隐藏'} (绿色)")
    print(f"  暗区过滤: {'显示' if SHOW_DARK_FILTERED else '隐藏'} (蓝色)")
    print(f"  边缘过滤: {'显示' if SHOW_EDGE_FILTERED else '隐藏'} (白色)")
    print(f"  【Step1新增】置信度过滤: {'显示' if SHOW_CONFIDENCE_FILTERED else '隐藏'} (褐色)\n")

    # 设备设置 - 支持MPS(Apple Silicon)
    if torch.cuda.is_available():
        device = "cuda"
        # 启用cuDNN自动调优以提升性能
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        print("已启用 cuDNN benchmark 模式")
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"使用设备: {device}\n")

    # 配置PyTorch以减少详细输出
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning)

    # 启用TF32以获得更好的GPU性能（同时消除警告）
    torch.set_float32_matmul_precision('high')

    # 禁用torch.compile的详细输出
    os.environ['TORCH_LOGS'] = ''

    # 加载模型
    print("加载模型...")
    model = Sam3Model.from_pretrained(MODEL_PATH).to(device)
    model.eval()  # 设置为评估模式

    # 启用 torch.compile() 优化 (PyTorch 2.0+)
    # 使用 reduce-overhead 模式以获得良好的性能-编译时间平衡
    if hasattr(torch, 'compile') and device == "cuda":
        print("启用 torch.compile() 优化...")
        try:
            model = torch.compile(model, mode='reduce-overhead')
            print("✓ torch.compile() 已启用")
        except Exception as e:
            print(f"⚠ torch.compile() 启用失败: {e}")
            print("  将使用未编译模式继续")

    processor = Sam3Processor.from_pretrained(MODEL_PATH)

    # 加载并调整图像
    print(f"\n加载图像: {IMAGE_PATH}")
    original_image = Image.open(IMAGE_PATH).convert("RGB")
    print(f"原始尺寸: {original_image.size}")

    resized_image = resize_image(original_image, TARGET_SIZE)
    print(f"调整后尺寸: {resized_image.size}\n")

    # 分割图像
    all_tiles = split_image_with_overlap(resized_image, TILE_SIZE, OVERLAP_RATIO)

    # 限制处理数量
    if MAX_TILES is not None:
        print(f"处理模式: 处理 {MAX_TILES} 个小图")
        if START_TILE_INDEX > 0:
            print(f"从索引 {START_TILE_INDEX} 开始 (跳过前 {START_TILE_INDEX} 个小图)\n")
            tiles = all_tiles[START_TILE_INDEX:START_TILE_INDEX + MAX_TILES]
        else:
            print(f"\n")
            tiles = all_tiles[:MAX_TILES]
    else:
        if START_TILE_INDEX > 0:
            print(f"从索引 {START_TILE_INDEX} 开始处理所有剩余小图\n")
            tiles = all_tiles[START_TILE_INDEX:]
        else:
            tiles = all_tiles

    # 计算总行列数
    overlap_pixels = int(TILE_SIZE * OVERLAP_RATIO)
    step_size = TILE_SIZE - overlap_pixels
    width, height = resized_image.size
    total_cols = (width - overlap_pixels) // step_size + (1 if (width - overlap_pixels) % step_size > 0 else 0)
    total_rows = (height - overlap_pixels) // step_size + (1 if (height - overlap_pixels) % step_size > 0 else 0)

    # 创建输出目录
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    # 初始化bad_mask.json
    init_bad_mask_json(output_path)

    # 创建JSON文件输出目录
    json_output_path = output_path / "json"
    json_output_path.mkdir(parents=True, exist_ok=True)

    # 创建合并大图输出目录
    big_output_path = output_path / "big"
    big_output_path.mkdir(parents=True, exist_ok=True)

    # 统计信息
    total_detected = 0
    all_scores = []
    all_tile_data = []

    # 过滤统计
    total_size_filtered = 0
    total_nms_filtered = 0
    total_dark_filtered = 0
    total_edge_filtered = 0
    total_confidence_filtered = 0  # 【Step1新增】

    print(f"处理 {len(tiles)} 个小图\n")

    # 模型预热：运行一次推理以触发CUDA内核编译和内存分配
    print("预热模型...")
    if device == "cuda" or device == "mps":
        dummy_image = Image.new('RGB', (1000, 1000), color='white')
        dummy_inputs = processor(images=dummy_image, text=TEXT_PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            _ = model(**dummy_inputs)
        if device == "cuda":
            torch.cuda.synchronize()  # 等待预热完成
        print("✓ 预热完成\n")
    else:
        print("⚠ 跳过预热（CPU设备）\n")

    # ========== 加载上一次任务的mask数据 ==========
    true_mask_data = None
    notrue_mask_data = None
    previous_work_dir = None

    if LOAD_PREVIOUS_MASKS:
        previous_work_dir = get_previous_work_dir(OUTPUT_DIR)
        if previous_work_dir:
            print(f"\n加载上一次任务的mask数据: {previous_work_dir}")
            big_masks = load_big_masks(previous_work_dir)
            if big_masks:
                bad_mask_path = previous_work_dir / "bad_mask.json"
                true_mask_data = create_true_mask_prompts(big_masks, bad_mask_path, output_path)
                if true_mask_data:
                    print(f"✓ 加载了 {true_mask_data['total_count']} 个先验mask\n")

                # ========== 加载/生成 notrue_mask（负样本） ==========
                if ENABLE_LOAD_NOTRUE_MASKS:
                    # 先加载上一次任务的 notrue_mask（继承机制）
                    previous_notrue_dir = previous_work_dir / "notrue_mask"
                    previous_notrue_data = load_notrue_mask_prompts(previous_notrue_dir)

                    # 从当前 bad_mask.json 生成新的 notrue_mask，并合并之前的数据
                    notrue_mask_data = create_notrue_mask_from_bad(
                        big_masks, bad_mask_path, output_path, previous_notrue_data
                    )
                    if notrue_mask_data:
                        print(f"✓ 负样本已加载，总计 {notrue_mask_data['total_count']} 个\n")
            else:
                print(f"  跳过true_mask加载\n")
        else:
            print(f"  无上一次任务数据\n")

    # 存储所有小图处理结果,用于后续合并
    tiles_data = [None] * len(all_tiles)

    # ========== 批处理优化 ==========
    print(f"使用批处理模式，batch_size={BATCH_SIZE}")
    print(f"✓ 模型推理：批处理（{BATCH_SIZE}张图并行处理）")
    print(f"✓ 后处理过滤：批处理（尺寸、暗区、边缘、置信度过滤）")
    print(f"✓ NMS处理：GPU加速（单tile内部，并行计算IoU）")
    print(f"显存限制: {MEMORY_LIMIT_GB} GB\n")

    # 定义动态垃圾回收函数
    def should_trigger_gc(threshold_gb=MEMORY_LIMIT_GB):
        """根据显存使用情况决定是否触发GC"""
        if device == "cuda" and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9  # 转换为GB
            return allocated > threshold_gb
        return False

    # ========== 性能监控开始 ==========
    import time
    processing_start_time = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # 批处理循环
    total_batches = (len(tiles) + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_idx in range(total_batches):
        batch_start = batch_idx * BATCH_SIZE
        batch_end = min(batch_start + BATCH_SIZE, len(tiles))
        batch_tiles = tiles[batch_start:batch_end]

        print(f"\n{'='*60}")
        print(f"批处理 {batch_idx+1}/{total_batches} (小图 {batch_start+1}-{batch_end})")
        print(f"{'='*60}")

        # ========== 批量准备输入 ==========
        batch_images = [tile_info['image'] for tile_info in batch_tiles]
        batch_text_prompts = [TEXT_PROMPT] * len(batch_images)

        # 批量处理输入
        has_true_mask = true_mask_data and len(true_mask_data['masks']) > 0
        has_notrue_mask = notrue_mask_data and len(notrue_mask_data['masks']) > 0

        if has_true_mask or has_notrue_mask:
            # 将true_mask和notrue_mask的信息作为prompts传入
            # true_mask: 正样本（label=1），notrue_mask: 负样本（label=0）

            # 为每个小图准备对应的box prompts
            batch_input_boxes = []
            batch_input_boxes_labels = []

            for tile_info in batch_tiles:
                # 当前小图在大图中的位置
                tile_x = tile_info['x']
                tile_y = tile_info['y']
                tile_size = TILE_SIZE  # 1000

                # 找出与当前小图有交集的mask
                tile_boxes = []
                tile_labels = []

                # 处理正样本（true_mask）
                if has_true_mask:
                    for mask_idx, mask_bbox in enumerate(true_mask_data['bboxes']):
                        # mask_bbox格式: [ymin, xmin, ymax, xmax]
                        ymin, xmin, ymax, xmax = mask_bbox

                        # 计算mask在小图坐标系中的位置
                        rel_xmin = max(0, int(xmin - tile_x))
                        rel_ymin = max(0, int(ymin - tile_y))
                        rel_xmax = min(tile_size, int(xmax - tile_x))
                        rel_ymax = min(tile_size, int(ymax - tile_y))

                        # 检查是否有交集
                        if rel_xmax > rel_xmin and rel_ymax > rel_ymin:
                            # 使用xyxy格式：[x1, y1, x2, y2]
                            tile_boxes.append([rel_xmin, rel_ymin, rel_xmax, rel_ymax])
                            tile_labels.append(1)  # 1表示前景（正样本）

                # 处理负样本（notrue_mask）
                if has_notrue_mask:
                    for mask_idx, mask_bbox in enumerate(notrue_mask_data['bboxes']):
                        # mask_bbox格式: [ymin, xmin, ymax, xmax]
                        ymin, xmin, ymax, xmax = mask_bbox

                        # 计算mask在小图坐标系中的位置
                        rel_xmin = max(0, int(xmin - tile_x))
                        rel_ymin = max(0, int(ymin - tile_y))
                        rel_xmax = min(tile_size, int(xmax - tile_x))
                        rel_ymax = min(tile_size, int(ymax - tile_y))

                        # 检查是否有交集
                        if rel_xmax > rel_xmin and rel_ymax > rel_ymin:
                            # 使用xyxy格式：[x1, y1, x2, y2]
                            tile_boxes.append([rel_xmin, rel_ymin, rel_xmax, rel_ymax])
                            tile_labels.append(0)  # 0表示背景（负样本）

                if len(tile_boxes) > 0:
                    batch_input_boxes.append(tile_boxes)
                    batch_input_boxes_labels.append(tile_labels)
                else:
                    batch_input_boxes.append(None)
                    batch_input_boxes_labels.append(None)

            # 准备processor输入
            processor_kwargs = {
                'images': batch_images,
                'text': batch_text_prompts,
                'return_tensors': 'pt'
            }

            # 如果有任何tile有box prompts，就添加到输入中
            has_boxes = any(boxes is not None for boxes in batch_input_boxes)
            if has_boxes:
                processor_kwargs['input_boxes'] = batch_input_boxes
                processor_kwargs['input_boxes_labels'] = batch_input_boxes_labels

            batch_inputs = processor(**processor_kwargs).to(device)

            # 统计有效box数量
            total_boxes = sum(len(boxes) if boxes is not None else 0 for boxes in batch_input_boxes)
            positive_count = true_mask_data['total_count'] if has_true_mask else 0
            negative_count = notrue_mask_data['total_count'] if has_notrue_mask else 0
            print(f"  [批次 {batch_idx+1}] 使用 {positive_count} 个正样本mask，{negative_count} 个负样本mask，生成 {total_boxes} 个box prompts")
        else:
            # 原有逻辑
            batch_inputs = processor(
                images=batch_images,
                text=batch_text_prompts,
                return_tensors="pt"
            ).to(device)

        # ========== 批量推理 ==========
        with torch.no_grad():
            batch_outputs = model(**batch_inputs)

        # ========== 批量后处理前清理显存 ==========
        # 先保存需要的数据，然后删除输入数据以释放显存
        target_sizes = batch_inputs.get("original_sizes").tolist()
        del batch_inputs
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        # ========== 批量后处理 ==========
        batch_results = processor.post_process_instance_segmentation(
            batch_outputs,
            threshold=FIXED_THRESHOLD,
            mask_threshold=FIXED_MASK_THRESHOLD,
            target_sizes=target_sizes
        )

        # ========== 批量过滤处理（真正的批处理） ==========
        # 准备所有tile的masks和scores
        all_masks_list = []
        all_scores_list = []

        for results in batch_results:
            initial_masks = results['masks']  # GPU tensor
            initial_scores = results['scores']  # GPU tensor
            all_masks_list.append(initial_masks)
            all_scores_list.append(initial_scores)

        # 批量处理所有过滤操作
        batch_tile_results = batch_process_tiles(
            all_masks_list=all_masks_list,
            all_scores_list=all_scores_list,
            batch_tiles_info=batch_tiles,
            min_mask_size=MIN_MASK_SIZE,
            max_mask_size=MAX_MASK_SIZE,
            min_area_ratio=MIN_AREA_RATIO,
            nms_iou_threshold=NMS_IOU_THRESHOLD,
            enable_nms=ENABLE_NMS,
            nms_keep_smaller=NMS_KEEP_SMALLER,
            containment_ratio=CONTAINMENT_RATIO,
            min_bright_ratio=MIN_BRIGHT_RATIO,
            min_confidence=MIN_CONFIDENCE_THRESHOLD,
            enable_confidence_filter=ENABLE_CONFIDENCE_FILTER,
            edge_touch_margin=EDGE_TOUCH_MARGIN,
            enable_edge_filter=ENABLE_EDGE_FILTER,
            device=device
        )

        # ========== 保存结果 ==========
        for tile_idx, (tile_info, tile_result) in enumerate(zip(batch_tiles, batch_tile_results)):
            idx = batch_start + tile_idx
            print(f"\n  处理小图 {idx+1}/{len(tiles)}: {tile_info['index']}")

            masks = tile_result['masks']
            scores = tile_result['scores']
            filter_counts = tile_result['filter_counts']
            dark_pixel_ratio = tile_result['dark_pixel_ratio']

            size_filter_count = filter_counts['size']
            nms_count = filter_counts['nms']
            dark_filter_count = filter_counts['dark']
            edge_filter_count = filter_counts['edge']
            confidence_filter_count = filter_counts['confidence']

            # 更新统计
            total_size_filtered += size_filter_count
            total_nms_filtered += nms_count
            total_dark_filtered += dark_filter_count
            total_edge_filtered += edge_filter_count
            total_confidence_filtered += confidence_filter_count

            num_detected = len(masks)
            total_detected += num_detected

            # 将scores转换为CPU上的标量数值后再添加到all_scores
            for score in scores:
                if isinstance(score, torch.Tensor):
                    all_scores.append(score.cpu().item())
                else:
                    if hasattr(score, 'item'):
                        all_scores.append(score.item())
                    else:
                        all_scores.append(float(score))

            print(f"    检测到 {num_detected} 个对象 "
                  f"(尺寸 {size_filter_count}, NMS {nms_count}, 暗区 {dark_filter_count}, 边缘 {edge_filter_count}, 置信度 {confidence_filter_count})")
            print(f"    暗区像素占比: {dark_pixel_ratio:.2f}%")

            # 保存小图数据
            tile_data = {
                'tile_index': tile_info['index'],
                'x': tile_info['x'],
                'y': tile_info['y'],
                'row': tile_info['row'],
                'col': tile_info['col'],
                'num_detected': num_detected,
                'num_filtered': size_filter_count + nms_count + dark_filter_count + edge_filter_count + confidence_filter_count,
                'scores': [float(s) for s in scores],
                'dark_pixel_ratio': float(dark_pixel_ratio),
                'filters': {
                    'size_filtered': size_filter_count,
                    'nms_suppressed': nms_count,
                    'dark_filtered': dark_filter_count,
                    'edge_filtered': edge_filter_count,
                    'confidence_filtered': confidence_filter_count
                }
            }

            all_tile_data.append(tile_data)

            # 保存mask到本地NPY文件
            save_tile_masks_to_disk(tile_info['index'], masks, scores, output_path)

            # 只保存元数据用于合并,不保存大对象
            original_idx = tile_info['row'] * total_cols + tile_info['col']
            tiles_data[original_idx] = {
                'row': tile_info['row'],
                'col': tile_info['col'],
                'index': tile_info['index']
            }

            # 保存JSON数据到json文件夹
            tile_path = json_output_path / f"{tile_info['index']}.json"
            with open(tile_path, 'w', encoding='utf-8') as f:
                json.dump(tile_data, f, indent=2, ensure_ascii=False)

            # 清理当前tile的数据
            del masks, scores

        # ========== 批次结束后的清理 ==========
        del batch_outputs, batch_results
        del batch_images, batch_text_prompts

        # 强制清理显存（每个批次后都清理）
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        print(f"\n  ✓ 批次 {batch_idx+1}/{total_batches} 完成!")

        # 等待指定时间
        if WAIT_TIME_AFTER_TILE > 0:
            print(f"  等待 {WAIT_TIME_AFTER_TILE} 秒...\n")
            time.sleep(WAIT_TIME_AFTER_TILE)

    # ========== 性能监控结束 ==========
    processing_end_time = time.time()
    if device == "cuda":
        torch.cuda.synchronize()  # 等待所有GPU操作完成

    total_processing_time = processing_end_time - processing_start_time
    avg_tiles_per_second = len(tiles) / total_processing_time

    print("\n" + "=" * 70)
    print("性能统计")
    print("=" * 70)
    print(f"总处理时间: {total_processing_time:.2f} 秒")
    print(f"处理速度: {avg_tiles_per_second:.2f} tiles/秒")
    print(f"平均每tile: {total_processing_time / len(tiles):.3f} 秒")

    if device == "cuda":
        peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"峰值显存: {peak_memory_gb:.2f} GB")

    # 根据性能统计给出优化建议
    if avg_tiles_per_second < 1.0:
        print("\n💡 性能提示: 速度较慢，建议:")
        print("   - 检查GPU是否正常工作 (nvidia-smi)")
        print("   - 增加BATCH_SIZE参数")
    elif avg_tiles_per_second > 3.0:
        print("\n✓ 性能优秀！批处理优化效果显著！")

    print("=" * 70 + "\n")

    # ============================================================
    # 合并功能
    # ============================================================
    if ENABLE_MERGE:
        print("\n" + "=" * 70)
        print("开始合并小图")
        print("=" * 70)

        # 统计实际处理的小图数量
        processed_count = sum(1 for t in tiles_data if t is not None)
        print(f"已处理小图: {processed_count}/{len(tiles_data)}")

        if processed_count == 0:
            print("没有处理任何小图,跳过合并!")
        else:
            # 过滤掉None,只保留实际处理的小图
            filtered_tiles_data = [t for t in tiles_data if t is not None]

            print(f"准备合并 {len(filtered_tiles_data)} 个已处理的小图...")

            # 选择合并方式
            if USE_LAYERED_MERGE:
                print("\n使用逐层合并模式(400→100→25→6→1)")
                final_image, final_masks, final_scores = merge_layer_recursive(
                    filtered_tiles_data, resized_image, TILE_SIZE, OVERLAP_RATIO,
                    total_rows, total_cols, output_path
                )
            else:
                print("\n使用一次性合并模式")
                # 直接合并到最终大图,从本地加载mask
                final_image, final_masks, final_scores = merge_all_tiles_to_final(
                    filtered_tiles_data, resized_image, TILE_SIZE, OVERLAP_RATIO,
                    total_rows, total_cols, output_path
                )

            # ========== 保存big_mask数据 ==========
            if ENABLE_SAVE_BIG_MASKS:
                print("\n" + "=" * 70)
                print("保存big_mask数据...")
                print("=" * 70)
                save_big_masks(
                    final_masks,
                    final_scores,
                    output_path,
                    resized_image.size
                )

            # 生成分离的可视化图和对比渲染图
            print("\n" + "=" * 70)
            print("开始生成分离的可视化图和对比渲染图...")
            print(f"检测到 {len(final_masks)} 个mask需要渲染")
            print("=" * 70)
            save_separated_visualizations(
                final_image, final_masks, final_scores, big_output_path, resized_image
            )

        # 保存最终合并数据
        if ENABLE_MERGE and processed_count > 0:
            final_data = {
                'num_detected': len(final_masks),
                'avg_score': float(np.mean(final_scores)) if final_scores else 0,
                'max_score': float(np.max(final_scores)) if final_scores else 0,
                'min_score': float(np.min(final_scores)) if final_scores else 0,
                'scores': [float(s) for s in final_scores],
                'merge_strategy': MERGE_STRATEGY
            }

            final_json_path = json_output_path / "final_merged.json"
            with open(final_json_path, 'w', encoding='utf-8') as f:
                json.dump(final_data, f, indent=2, ensure_ascii=False)
            print(f"✓ 最终合并数据已保存: {final_json_path}")

    # 计算统计信息
    print("\n" + "=" * 70)
    print("统计信息")
    print("=" * 70)

    if all_scores:
        avg_score = np.mean(all_scores)
        max_score = np.max(all_scores)
        min_score = np.min(all_scores)
        std_score = np.std(all_scores)
    else:
        avg_score = 0
        max_score = 0
        min_score = 0
        std_score = 0

    print(f"总检测数: {total_detected}")
    print(f"平均分: {avg_score:.3f}")
    print(f"最高分: {max_score:.3f}")
    print(f"最低分: {min_score:.3f}")
    print(f"标准差: {std_score:.3f}")

    print(f"\n过滤统计:")
    print(f"  尺寸过滤: {total_size_filtered} 个 (黄色)")
    print(f"  NMS抑制: {total_nms_filtered} 个 (绿色)")
    print(f"  暗区过滤: {total_dark_filtered} 个 (蓝色)")
    print(f"  边缘过滤: {total_edge_filtered} 个 (白色)")
    print(f"  【Step1新增】置信度过滤: {total_confidence_filtered} 个 (褐色, 阈值={MIN_CONFIDENCE_THRESHOLD*100:.0f}%)")
    print(f"  总过滤数: {total_size_filtered + total_nms_filtered + total_dark_filtered + total_edge_filtered + total_confidence_filtered} 个")

    # 保存结果摘要
    print("\n" + "=" * 70)
    print("保存结果摘要")
    print("=" * 70)

    summary = {
        'image_path': IMAGE_PATH,
        'original_size': original_image.size,
        'resized_size': resized_image.size,
        'tile_size': TILE_SIZE,
        'overlap_ratio': OVERLAP_RATIO,
        'total_tiles': len(tiles),
        'threshold': FIXED_THRESHOLD,
        'mask_threshold': FIXED_MASK_THRESHOLD,
        'min_bright_ratio': MIN_BRIGHT_RATIO,
        'std_multiplier': STD_MULTIPLIER,
        'text_prompt': TEXT_PROMPT,
        'edge_filter_params': {
            'enable_edge_filter': ENABLE_EDGE_FILTER,
            'edge_touch_margin': EDGE_TOUCH_MARGIN
        },
        'step1_confidence_filter_params': {  # 【Step1新增】
            'enable_confidence_filter': ENABLE_CONFIDENCE_FILTER,
            'min_confidence_threshold': MIN_CONFIDENCE_THRESHOLD
        },
        'visual_params': {
            'show_size_filtered': SHOW_SIZE_FILTERED,
            'show_nms_filtered': SHOW_NMS_FILTERED,
            'show_dark_filtered': SHOW_DARK_FILTERED,
            'show_edge_filtered': SHOW_EDGE_FILTERED,
            'show_confidence_filtered': SHOW_CONFIDENCE_FILTERED,  # 【Step1新增】
            'filtered_mask_alpha': FILTERED_MASK_ALPHA,
            'show_box_size': SHOW_BOX_SIZE,
            'box_size_format': BOX_SIZE_FORMAT,
            'box_size_font_size': BOX_SIZE_FONT_SIZE,
            'output_format': 'comparison_2x2_grid_with_confidence_filter'
        },
        'filter_colors': {
            'size': 'yellow',
            'nms': 'green',
            'dark': 'blue',
            'edge': 'white',
            'confidence': 'brown'  # 【Step1新增】
        },
        'statistics': {
            'total_detected': total_detected,
            'avg_score': float(avg_score),
            'max_score': float(max_score),
            'min_score': float(min_score),
            'std_score': float(std_score),
            'total_filtered': {
                'size': total_size_filtered,
                'nms': total_nms_filtered,
                'dark': total_dark_filtered,
                'edge': total_edge_filtered,
                'confidence': total_confidence_filtered,  # 【Step1新增】
                'total': total_size_filtered + total_nms_filtered + total_dark_filtered + total_edge_filtered + total_confidence_filtered
            }
        },
        'merge_params': {
            'enable_merge': ENABLE_MERGE,
            'merge_strategy': MERGE_STRATEGY
        },
        'tiles': all_tile_data
    }

    # 添加合并后的统计
    if ENABLE_MERGE:
        summary['merged_result'] = {
            'num_detected': len(final_masks),
            'avg_score': float(np.mean(final_scores)) if final_scores else 0,
            'max_score': float(np.max(final_scores)) if final_scores else 0,
            'min_score': float(np.min(final_scores)) if final_scores else 0
        }

    summary_path = json_output_path / "processing_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"✓ 摘要已保存: {summary_path}")

    print()
    print("=" * 70)
    print(f"处理完成! 结果已保存到: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
