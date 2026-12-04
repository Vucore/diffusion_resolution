"""
experiment_spec.py
------------------
Single source of truth for:
1. All 9 restoration tasks and SVD operator builders (paper + group extensions).
2. Exact paper quantitative reference tables (Tables 1, 2, 4, 5, 6, 7, 8) and qualitative figures.
3. Provenance labeling engine ("Paper · Bảng …", "Paper · Hình …", "(*) Mở rộng của nhóm")
   keyed strictly by (task, operator config, method, method config).
4. Automatic method compatibility & checkpoint status matrix ("Chạy được", "Thiếu checkpoint",
   "Chưa tích hợp cho toán tử này").
5. Shared single-measurement generator ensuring every method receives the exact same tensor y_0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from datasets import data_transform, inverse_data_transform
from functions.svd_replacement import (
    Colorization,
    Deblurring,
    Deblurring2D,
    Denoising,
    H_functions,
    Inpainting,
    SRConv,
    SuperResolution,
    WalshHadamardCS,
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────────────────────────────────────
# 1. PROVENANCE & STATUS CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

LABEL_EXT = "(*) Mở rộng của nhóm"
STATUS_RUNNABLE = "Chạy được"
STATUS_MISSING_CKPT = "Thiếu checkpoint"
STATUS_UNSUPPORTED_OP = "Chưa tích hợp cho toán tử này"

PROVENANCE_LEGEND = [
    {
        "kind": "paper_table",
        "badge": "Paper · Bảng …",
        "color": "#1D4ED8",
        "bg": "#EFF6FF",
        "border": "#BFDBFE",
        "desc": "Có mốc PSNR/SSIM gốc (chỉ hiện khi khớp đúng bảng, toán tử, mức nhiễu & phương pháp).",
    },
    {
        "kind": "paper_figure",
        "badge": "Paper · Hình …",
        "color": "#047857",
        "bg": "#ECFDF5",
        "border": "#A7F3D0",
        "desc": "Chỉ có hình minh họa định tính trong paper; PSNR/SSIM do nhóm tự đo.",
    },
    {
        "kind": "group_extension",
        "badge": "(*) Mở rộng của nhóm",
        "color": "#B45309",
        "bg": "#FFFBEB",
        "border": "#FDE68A",
        "desc": "Tác vụ, siêu tham số hoặc tổ hợp do nhóm tự mở rộng thêm.",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# 2. EXACT PAPER REFERENCE NUMBERS (from paper/ddrm.pdf, Kawar et al. NeurIPS 2022)
# ─────────────────────────────────────────────────────────────────────────────

# Keys: (table_id, task_id, method_id) -> dict(psnr, ssim, kid, fid, nfes, dataset_note)
PAPER_TABLE_METRICS: Dict[Tuple[str, str, str], Dict[str, Any]] = {
    # ── Table 1: Noiseless (sigma_y = 0) ImageNet 1K (256x256) ──
    ("Bảng 1", "sr_block", "baseline"): {"psnr": 25.65, "ssim": 0.71, "kid": 44.90, "nfes": 0},
    ("Bảng 1", "sr_block", "dgp"): {"psnr": 23.06, "ssim": 0.56, "kid": 21.22, "nfes": 1500},
    ("Bảng 1", "sr_block", "red_sd"): {"psnr": 26.08, "ssim": 0.73, "kid": 53.55, "nfes": 100},
    ("Bảng 1", "sr_block", "snips"): {"psnr": 17.58, "ssim": 0.22, "kid": 35.17, "nfes": 1000},
    ("Bảng 1", "sr_block", "ddrm"): {"psnr": 26.55, "ssim": 0.72, "kid": 7.22, "nfes": 20},
    ("Bảng 1", "sr_block", "ddrm_cc"): {"psnr": 26.55, "ssim": 0.74, "kid": 6.56, "nfes": 20},
    ("Bảng 1", "deblur_uni", "baseline"): {"psnr": 19.26, "ssim": 0.48, "kid": 38.00, "nfes": 0},
    ("Bảng 1", "deblur_uni", "dgp"): {"psnr": 22.70, "ssim": 0.52, "kid": 27.60, "nfes": 1500},
    ("Bảng 1", "deblur_uni", "red_sd"): {"psnr": 26.16, "ssim": 0.76, "kid": 21.21, "nfes": 500},
    ("Bảng 1", "deblur_uni", "snips"): {"psnr": 34.32, "ssim": 0.87, "kid": 0.49, "nfes": 1000},
    ("Bảng 1", "deblur_uni", "ddrm"): {"psnr": 35.64, "ssim": 0.95, "kid": 0.71, "nfes": 20},
    ("Bảng 1", "deblur_uni", "ddrm_cc"): {"psnr": 35.65, "ssim": 0.96, "kid": 0.70, "nfes": 20},
    # ── Table 2: Noisy (sigma_y = 0.05) ImageNet 1K (256x256) ──
    ("Bảng 2", "sr_block", "baseline"): {"psnr": 22.55, "ssim": 0.46, "kid": 67.86, "nfes": 0},
    ("Bảng 2", "sr_block", "dgp"): {"psnr": 20.69, "ssim": 0.43, "kid": 42.17, "nfes": 1500},
    ("Bảng 2", "sr_block", "red_sd"): {"psnr": 22.90, "ssim": 0.49, "kid": 43.45, "nfes": 100},
    ("Bảng 2", "sr_block", "snips"): {"psnr": 16.30, "ssim": 0.14, "kid": 67.77, "nfes": 1000},
    ("Bảng 2", "sr_block", "ddrm"): {"psnr": 25.21, "ssim": 0.66, "kid": 12.43, "nfes": 20},
    ("Bảng 2", "sr_block", "ddrm_cc"): {"psnr": 25.22, "ssim": 0.67, "kid": 10.82, "nfes": 20},
    ("Bảng 2", "deblur_uni", "baseline"): {"psnr": 18.35, "ssim": 0.20, "kid": 75.50, "nfes": 0},
    ("Bảng 2", "deblur_uni", "dgp"): {"psnr": 21.20, "ssim": 0.45, "kid": 34.02, "nfes": 1500},
    ("Bảng 2", "deblur_uni", "red_sd"): {"psnr": 14.69, "ssim": 0.08, "kid": 121.82, "nfes": 500},
    ("Bảng 2", "deblur_uni", "snips"): {"psnr": 16.37, "ssim": 0.14, "kid": 77.96, "nfes": 1000},
    ("Bảng 2", "deblur_uni", "ddrm"): {"psnr": 25.45, "ssim": 0.66, "kid": 15.24, "nfes": 20},
    ("Bảng 2", "deblur_uni", "ddrm_cc"): {"psnr": 25.46, "ssim": 0.67, "kid": 13.49, "nfes": 20},
    # ── Table 4: RED step ablation on ImageNet 1K (256x256), noiseless ──
    ("Bảng 4 (20 bước)", "sr_block", "red_sd"): {"psnr": 26.05, "ssim": None, "kid": 52.51, "nfes": 20},
    ("Bảng 4 (500 bước)", "sr_block", "red_sd"): {"psnr": 26.00, "ssim": None, "kid": 54.19, "nfes": 500},
    ("Bảng 4 (20 bước)", "deblur_uni", "red_sd"): {"psnr": 23.49, "ssim": None, "kid": 21.99, "nfes": 20},
    ("Bảng 4 (100 bước)", "deblur_uni", "red_sd"): {"psnr": 25.00, "ssim": None, "kid": 26.09, "nfes": 100},
    # ── Table 5: ImageNet 50K (256x256), 4x SR block, sigma_y=0.05 (20 vs 100 steps) ──
    ("Bảng 5", "sr_block", "ddrm_100"): {"psnr": 24.70, "ssim": None, "kid": 15.25, "fid": 20.16, "nfes": 100},
    ("Bảng 5", "sr_block", "ddrm_cc_100"): {"psnr": 24.71, "ssim": None, "kid": 13.57, "fid": 18.22, "nfes": 100},
    ("Bảng 5", "sr_block", "ddrm_20"): {"psnr": 24.29, "ssim": None, "kid": 13.18, "fid": 17.88, "nfes": 20},
    ("Bảng 5", "sr_block", "ddrm_cc_20"): {"psnr": 24.30, "ssim": None, "kid": 11.47, "fid": 15.92, "nfes": 20},
    # ── Table 6: ImageNet 50K (256x256), Uniform deblur, sigma_y=0.05 (20 vs 100 steps) ──
    ("Bảng 6", "deblur_uni", "ddrm_100"): {"psnr": 24.23, "ssim": None, "kid": 16.23, "fid": 22.30, "nfes": 100},
    ("Bảng 6", "deblur_uni", "ddrm_cc_100"): {"psnr": 24.21, "ssim": None, "kid": 14.20, "fid": 20.06, "nfes": 100},
    ("Bảng 6", "deblur_uni", "ddrm_20"): {"psnr": 24.60, "ssim": None, "kid": 15.65, "fid": 21.60, "nfes": 20},
    ("Bảng 6", "deblur_uni", "ddrm_cc_20"): {"psnr": 24.61, "ssim": None, "kid": 13.94, "fid": 19.66, "nfes": 20},
    # ── Table 7: Noiseless (sigma_y = 0) ImageNet 1K (256x256), Bicubic SR & Aniso Deblur ──
    ("Bảng 7", "sr_bicubic", "baseline"): {"psnr": 26.06, "ssim": 0.73, "kid": 72.41, "nfes": 0},
    ("Bảng 7", "sr_bicubic", "dgp"): {"psnr": 20.82, "ssim": 0.50, "kid": 29.62, "nfes": 1500},
    ("Bảng 7", "sr_bicubic", "red_sd"): {"psnr": 26.14, "ssim": 0.73, "kid": 47.61, "nfes": 100},
    ("Bảng 7", "sr_bicubic", "snips"): {"psnr": 17.65, "ssim": 0.23, "kid": 30.30, "nfes": 1000},
    ("Bảng 7", "sr_bicubic", "ddrm"): {"psnr": 27.09, "ssim": 0.76, "kid": 12.78, "nfes": 20},
    ("Bảng 7", "deblur_aniso", "baseline"): {"psnr": 19.96, "ssim": 0.58, "kid": 25.23, "nfes": 0},
    ("Bảng 7", "deblur_aniso", "dgp"): {"psnr": 23.35, "ssim": 0.59, "kid": 20.10, "nfes": 1500},
    ("Bảng 7", "deblur_aniso", "red_sd"): {"psnr": 29.39, "ssim": 0.86, "kid": 10.49, "nfes": 500},
    ("Bảng 7", "deblur_aniso", "snips"): {"psnr": 33.34, "ssim": 0.86, "kid": 0.58, "nfes": 1000},
    ("Bảng 7", "deblur_aniso", "ddrm"): {"psnr": 36.02, "ssim": 0.93, "kid": 0.41, "nfes": 20},
    # ── Table 8: Noisy (sigma_y = 0.05) ImageNet 1K (256x256), Bicubic SR & Aniso Deblur ──
    ("Bảng 8", "sr_bicubic", "baseline"): {"psnr": 21.68, "ssim": 0.40, "kid": 73.87, "nfes": 0},
    ("Bảng 8", "sr_bicubic", "dgp"): {"psnr": 19.68, "ssim": 0.40, "kid": 44.07, "nfes": 1500},
    ("Bảng 8", "sr_bicubic", "red_sd"): {"psnr": 22.65, "ssim": 0.46, "kid": 54.90, "nfes": 100},
    ("Bảng 8", "sr_bicubic", "snips"): {"psnr": 16.16, "ssim": 0.14, "kid": 69.69, "nfes": 1000},
    ("Bảng 8", "sr_bicubic", "ddrm"): {"psnr": 25.53, "ssim": 0.68, "kid": 14.57, "nfes": 20},
    ("Bảng 8", "deblur_aniso", "baseline"): {"psnr": 19.96, "ssim": 0.27, "kid": 55.00, "nfes": 0},
    ("Bảng 8", "deblur_aniso", "dgp"): {"psnr": 22.64, "ssim": 0.53, "kid": 25.38, "nfes": 1500},
    ("Bảng 8", "deblur_aniso", "red_sd"): {"psnr": 11.97, "ssim": 0.10, "kid": 130.30, "nfes": 500},
    ("Bảng 8", "deblur_aniso", "snips"): {"psnr": 17.49, "ssim": 0.20, "kid": 48.37, "nfes": 1000},
    ("Bảng 8", "deblur_aniso", "ddrm"): {"psnr": 26.95, "ssim": 0.73, "kid": 10.34, "nfes": 20},
    # ── Appendix D.5: Direct pseudo-inverse H†y on noiseless uniform 9x9 deblurring (ImageNet 1K) ──
    ("Phụ lục D.5", "deblur_uni", "h_pinv"): {"psnr": 32.41, "ssim": None, "kid": None, "nfes": 0},
}

TABLE_BENCHMARK_CONDITIONS: Dict[str, str] = {
    "Bảng 1": "ImageNet 1K (256×256), σ_y = 0 (không nhiễu)",
    "Bảng 2": "ImageNet 1K (256×256), σ_y = 0.05",
    "Bảng 4 (20 bước)": "ImageNet 1K (256×256), σ_y = 0 (RED 20 bước)",
    "Bảng 4 (100 bước)": "ImageNet 1K (256×256), σ_y = 0 (RED 100 bước)",
    "Bảng 4 (500 bước)": "ImageNet 1K (256×256), σ_y = 0 (RED 500 bước)",
    "Bảng 5": "ImageNet 50K (256×256), σ_y = 0.05 (so 20 vs 100 bước)",
    "Bảng 6": "ImageNet 50K (256×256), σ_y = 0.05 (so 20 vs 100 bước)",
    "Bảng 7": "ImageNet 1K (256×256), σ_y = 0 (không nhiễu)",
    "Bảng 8": "ImageNet 1K (256×256), σ_y = 0.05",
    "Phụ lục D.5": "ImageNet 1K (256×256), σ_y = 0 (nghịch đảo giả H†y, tr. 18)",
}

# Exact Appendix E Table 3 reference grids (Uniform 9x9 deblurring, sigma_y=0.05, ImageNet 1K 256x256, 20 steps)
PAPER_TABLE3_ABLATION: Dict[str, Any] = {
    "etas": [0.7, 0.8, 0.9, 1.0],
    "etaBs": [0.7, 0.8, 0.9, 1.0],
    "condition": "ImageNet 1K (256×256), Khử mờ đều 9×9, σ_y = 0.05, DDRM 20 bước (Bảng 3, tr. 19)",
    "psnr": {
        0.7: {0.7: 25.16, 0.8: 25.19, 0.9: 25.20, 1.0: 25.20},
        0.8: {0.7: 25.17, 0.8: 25.23, 0.9: 25.27, 1.0: 25.29},
        0.9: {0.7: 25.07, 0.8: 25.18, 0.9: 25.26, 1.0: 25.32},
        1.0: {0.7: 24.54, 0.8: 25.75, 0.9: 24.91, 1.0: 25.04},
    },
    "kid": {
        0.7: {0.7: 16.27, 0.8: 14.30, 0.9: 12.76, 1.0: 11.65},
        0.8: {0.7: 21.07, 0.8: 19.07, 0.9: 17.37, 1.0: 15.98},
        0.9: {0.7: 27.85, 0.8: 25.64, 0.9: 23.81, 1.0: 22.40},
        1.0: {0.7: 45.10, 0.8: 42.50, 0.9: 40.10, 1.0: 37.84},
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# 3. TASK CATALOG (ALL 9 REQUIRED TASKS)
# ─────────────────────────────────────────────────────────────────────────────

TASK_CATALOG: Dict[str, Dict[str, Any]] = {
    "sr_block": {
        "name": "Siêu phân giải bằng trung bình khối",
        "short": "SR trung bình khối",
        "icon": "🔍",
        "operator_name": "SuperResolution (block average)",
        "desc": "Thu nhỏ ảnh bằng trung bình khối $r \\times r$ rồi khôi phục lại độ phân giải gốc.",
        "default_params": {"factor": 4, "sigma_y": 0.05},
        "paper_summary": "Paper · Bảng 1–2 (×4); Hình 1, 7, 9 (×4/×8/×16)",
    },
    "sr_bicubic": {
        "name": "Siêu phân giải bằng kernel bicubic",
        "short": "SR kernel bicubic",
        "icon": "🔎",
        "operator_name": "SRConv (bicubic downsampling)",
        "desc": "Giảm mẫu bằng kernel bicubic $H_{\\text{bicubic}}$ ($a=-0.5$), tách riêng với bicubic phóng ảnh đối chứng.",
        "default_params": {"factor": 4, "sigma_y": 0.0, "zero_threshold": 0.03},
        "paper_summary": "Paper · Bảng 7–8 (×4)",
    },
    "deblur_uni": {
        "name": "Khử mờ đều",
        "short": "Khử mờ đều 9×9",
        "icon": "📷",
        "operator_name": "Deblurring (uniform 9×9)",
        "desc": "Làm mờ đều $9 \\times 9$ tách biến (biên `zero`, cắt giá trị kỳ dị $< 0.03$).",
        "default_params": {"kernel_size": 9, "boundary": "zero", "zero_threshold": 0.03, "sigma_y": 0.0},
        "paper_summary": "Paper · Bảng 1–2 (9×9); Bảng 6 (20/100 bước)",
    },
    "deblur_aniso": {
        "name": "Khử mờ Gaussian bất đẳng hướng",
        "short": "Khử mờ bất đẳng hướng",
        "icon": "🌊",
        "operator_name": "Deblurring2D (anisotropic Gaussian)",
        "desc": "Làm mờ lệch hướng như rung máy (chuẩn paper: $\\sigma_x = 20$ ngang, $\\sigma_y = 1$ dọc).",
        "default_params": {
            "kernel_size": 9,
            "sigma_horiz": 20.0,
            "sigma_vert": 1.0,
            "boundary": "zero",
            "zero_threshold": 0.03,
            "sigma_y": 0.0,
        },
        "paper_summary": "Paper · Bảng 7–8",
    },
    "deblur_gauss": {
        "name": "Khử mờ Gaussian đẳng hướng (*)",
        "short": "Khử mờ Gaussian (*)",
        "icon": "🌫️",
        "operator_name": "Deblurring (isotropic Gaussian)",
        "desc": "Làm mờ Gaussian tròn đều (`deblur_gauss` của repo), tách riêng khỏi Bảng 7–8.",
        "default_params": {
            "kernel_size": 5,
            "sigma_kernel": 10.0,
            "boundary": "zero",
            "zero_threshold": 0.03,
            "sigma_y": 0.0,
        },
        "paper_summary": LABEL_EXT,
    },
    "inpainting": {
        "name": "Vá ảnh (Inpainting)",
        "short": "Vá ảnh",
        "icon": "🩹",
        "operator_name": "Inpainting (pixel mask)",
        "desc": "Tái tạo vùng pixel bị che mất (preset 50% / chữ của paper, hoặc tự vẽ / tùy chỉnh `(*)`).",
        "default_params": {
            "mask_mode": "random_50",
            "missing_ratio": 0.5,
            "mask_seed": 1234,
            "rect_x": 16,
            "rect_y": 16,
            "rect_w": 32,
            "rect_h": 32,
            "sigma_y": 0.0,
        },
        "paper_summary": "Paper · Hình 1, 3, 8, 9 (tùy chỉnh ghi (*))",
    },
    "color": {
        "name": "Tô màu ảnh xám (Colorization)",
        "short": "Tô màu ảnh xám",
        "icon": "🎨",
        "operator_name": "Colorization (RGB average)",
        "desc": "Chuyển ảnh xám bằng trung bình 3 kênh RGB và sinh nhiều phương án màu khác nhau theo seed.",
        "default_params": {"sigma_y": 0.0, "num_seeds": 4},
        "paper_summary": "Paper · Hình 1, 5, 10, 11 (định tính)",
    },
    "deno": {
        "name": "Khử nhiễu Gaussian (Denoising)",
        "short": "Khử nhiễu Gaussian",
        "icon": "🧹",
        "operator_name": "Denoising (H = I)",
        "desc": "Khử nhiễu cộng ($H = I$), so sánh Ảnh nhiễu – MMSE 1 bước – DDRM-20 (Hình 15: $\\sigma_y = 0.75$).",
        "default_params": {"sigma_y": 0.75},
        "paper_summary": "Paper · Hình 15 (định tính)",
    },
    "cs": {
        "name": "Khôi phục từ phép đo nén (*)",
        "short": "Phép đo nén CS (*)",
        "icon": "📡",
        "operator_name": "WalshHadamardCS (FWHT)",
        "desc": "Chỉ giữ một phần hệ số Walsh-Hadamard rồi phục hồi lại toàn bộ ảnh.",
        "default_params": {"keep_ratio": 0.50, "perm_seed": 1234, "sigma_y": 0.0},
        "paper_summary": LABEL_EXT,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# 4. ONE-CLICK EXPERIMENT PRESETS
# ─────────────────────────────────────────────────────────────────────────────

EXPERIMENT_PRESETS: Dict[str, Dict[str, Any]] = {
    "demo_default": {
        "label": "Mặc định · SR ×4 khối (σ=0.05 · Bảng 2)",
        "task_id": "sr_block",
        "task_params": {"factor": 4, "sigma_y": 0.05},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "red_sd", "ddrm"],
        "source_hint": "Paper · Bảng 2",
    },
    "table1_sr4": {
        "label": "Bảng 1 · SR ×4 khối (sạch)",
        "task_id": "sr_block",
        "task_params": {"factor": 4, "sigma_y": 0.0},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "red_sd", "ddrm"],
        "source_hint": "Paper · Bảng 1",
    },
    "table1_deblur_uni": {
        "label": "Bảng 1 · Khử mờ đều 9×9 (sạch)",
        "task_id": "deblur_uni",
        "task_params": {"kernel_size": 9, "boundary": "zero", "zero_threshold": 0.03, "sigma_y": 0.0},
        "ddrm_steps": 20,
        "red_steps": 500,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "red_sd", "ddrm"],
        "source_hint": "Paper · Bảng 1",
    },
    "table2_deblur_uni": {
        "label": "Bảng 2 · Khử mờ đều 9×9 (σ=0.05)",
        "task_id": "deblur_uni",
        "task_params": {"kernel_size": 9, "boundary": "zero", "zero_threshold": 0.03, "sigma_y": 0.05},
        "ddrm_steps": 20,
        "red_steps": 500,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "h_pinv", "red_sd", "ddrm"],
        "source_hint": "Paper · Bảng 2",
    },
    "table3_eta_ablation": {
        "label": "Bảng 3 · Khử mờ 9×9 (σ=0.05 · Ablation η × η_b)",
        "task_id": "deblur_uni",
        "task_params": {"kernel_size": 9, "boundary": "zero", "zero_threshold": 0.03, "sigma_y": 0.05},
        "ddrm_steps": 20,
        "red_steps": 500,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "ddrm"],
        "source_hint": "Paper · Bảng 3",
    },
    "table4_red_ablation": {
        "label": "Bảng 4 · Khử mờ 9×9 (sạch · Quét bước RED-SD)",
        "task_id": "deblur_uni",
        "task_params": {"kernel_size": 9, "boundary": "zero", "zero_threshold": 0.03, "sigma_y": 0.0},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "h_pinv", "red_sd", "ddrm"],
        "source_hint": "Paper · Bảng 4",
    },
    "table5_sr4_steps": {
        "label": "Bảng 5 · SR ×4 khối (σ=0.05 · DDRM 20 vs 100 bước)",
        "task_id": "sr_block",
        "task_params": {"factor": 4, "sigma_y": 0.05},
        "ddrm_steps": 20,
        "compare_ddrm_alt": "Thêm DDRM-100 (Bảng 5–6)",
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "ddrm"],
        "source_hint": "Paper · Bảng 5",
    },
    "table6_deblur_steps": {
        "label": "Bảng 6 · Khử mờ 9×9 (σ=0.05 · DDRM 20 vs 100 bước)",
        "task_id": "deblur_uni",
        "task_params": {"kernel_size": 9, "boundary": "zero", "zero_threshold": 0.03, "sigma_y": 0.05},
        "ddrm_steps": 20,
        "compare_ddrm_alt": "Thêm DDRM-100 (Bảng 5–6)",
        "red_steps": 500,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "ddrm"],
        "source_hint": "Paper · Bảng 6",
    },
    "table7_sr4_bicubic": {
        "label": "Bảng 7 · SR ×4 bicubic (sạch)",
        "task_id": "sr_bicubic",
        "task_params": {"factor": 4, "sigma_y": 0.0, "zero_threshold": 0.03},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "red_sd", "ddrm"],
        "source_hint": "Paper · Bảng 7",
    },
    "table8_sr4_bicubic": {
        "label": "Bảng 8 · SR ×4 bicubic (σ=0.05)",
        "task_id": "sr_bicubic",
        "task_params": {"factor": 4, "sigma_y": 0.05, "zero_threshold": 0.03},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "red_sd", "ddrm"],
        "source_hint": "Paper · Bảng 8",
    },
    "table7_deblur_aniso": {
        "label": "Bảng 7 · Mờ bất đẳng hướng (sạch)",
        "task_id": "deblur_aniso",
        "task_params": {
            "kernel_size": 9,
            "sigma_horiz": 20.0,
            "sigma_vert": 1.0,
            "boundary": "zero",
            "zero_threshold": 0.03,
            "sigma_y": 0.0,
        },
        "ddrm_steps": 20,
        "red_steps": 500,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "red_sd", "ddrm"],
        "source_hint": "Paper · Bảng 7",
    },
    "table8_deblur_aniso": {
        "label": "Bảng 8 · Mờ bất đẳng hướng (σ=0.05)",
        "task_id": "deblur_aniso",
        "task_params": {
            "kernel_size": 9,
            "sigma_horiz": 20.0,
            "sigma_vert": 1.0,
            "boundary": "zero",
            "zero_threshold": 0.03,
            "sigma_y": 0.05,
        },
        "ddrm_steps": 20,
        "red_steps": 500,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "red_sd", "ddrm"],
        "source_hint": "Paper · Bảng 8",
    },
    "fig15_deno": {
        "label": "Hình 15 · Khử nhiễu (σ=0.75)",
        "task_id": "deno",
        "task_params": {"sigma_y": 0.75},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "mmse_1step", "ddrm"],
        "source_hint": "Paper · Hình 15",
    },
    "fig5_color": {
        "label": "Hình 5 · Tô màu ảnh xám (4 seed)",
        "task_id": "color",
        "task_params": {"sigma_y": 0.0, "num_seeds": 4},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "ddrm"],
        "source_hint": "Paper · Hình 5",
    },
    "fig1_3_inp_random": {
        "label": "Hình 3/8 · Vá ảnh mất 50%",
        "task_id": "inpainting",
        "task_params": {"mask_mode": "random_50", "missing_ratio": 0.5, "mask_seed": 1234, "sigma_y": 0.0},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "ddrm"],
        "source_hint": "Paper · Hình 3, 8",
    },
    "fig1_inp_text": {
        "label": "Hình 1/3 · Vá ảnh mặt nạ chữ",
        "task_id": "inpainting",
        "task_params": {"mask_mode": "lorem", "missing_ratio": 0.5, "mask_seed": 1234, "sigma_y": 0.0},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "ddrm"],
        "source_hint": "Paper · Hình 1, 3",
    },
    "fig7_9_sr8": {
        "label": "Hình 7/9 · SR ×8 khối (σ=0.1 · khuôn mặt)",
        "task_id": "sr_block",
        "task_params": {"factor": 8, "sigma_y": 0.1},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "ddrm"],
        "source_hint": "Paper · Hình 7, 9",
    },
    "fig7_9_sr16": {
        "label": "Hình 7/9 · SR ×16 khối (σ=0.1 · khuôn mặt)",
        "task_id": "sr_block",
        "task_params": {"factor": 16, "sigma_y": 0.1},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "ddrm"],
        "source_hint": "Paper · Hình 7, 9",
    },
    "fig6_8_9_deblur01": {
        "label": "Hình 6/8/9 · Khử mờ đều 9×9 (σ=0.1 · khuôn mặt)",
        "task_id": "deblur_uni",
        "task_params": {"kernel_size": 9, "boundary": "zero", "zero_threshold": 0.03, "sigma_y": 0.1},
        "ddrm_steps": 20,
        "red_steps": 500,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "h_pinv", "ddrm"],
        "source_hint": "Paper · Hình 6, 8, 9",
    },
    "ext_deblur_gauss": {
        "label": "(*) Khử mờ Gaussian đẳng hướng",
        "task_id": "deblur_gauss",
        "task_params": {"kernel_size": 5, "sigma_kernel": 10.0, "boundary": "zero", "zero_threshold": 0.03, "sigma_y": 0.0},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "red_sd", "ddrm"],
        "source_hint": LABEL_EXT,
    },
    "ext_cs_wh": {
        "label": "(*) Phép đo nén CS (giữ 50%)",
        "task_id": "cs",
        "task_params": {"keep_ratio": 0.50, "perm_seed": 1234, "sigma_y": 0.0},
        "ddrm_steps": 20,
        "red_steps": 100,
        "snips_steps": 1000,
        "recommended_methods": ["baseline", "ddrm"],
        "source_hint": LABEL_EXT,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# 5. METHOD CATALOG & RUNTIME CONTEXT
# ─────────────────────────────────────────────────────────────────────────────

METHOD_CATALOG: Dict[str, Dict[str, Any]] = {
    "baseline": {
        "name": "Đối chứng đơn giản",
        "short": "Baseline",
        "needs_diffusion": False,
        "needs_cc": False,
        "needs_gan": False,
        "supported_tasks": {
            "sr_block",
            "sr_bicubic",
            "deblur_uni",
            "deblur_aniso",
            "deblur_gauss",
            "inpainting",
            "color",
            "deno",
            "cs",
        },
        "desc": "Bicubic phóng ảnh (SR), chính ảnh mờ (khử mờ), chính ảnh nhiễu (khử nhiễu), nội suy vùng mất (* vá ảnh), ảnh xám (* tô màu), H†y (* CS).",
    },
    "h_pinv": {
        "name": "Nghịch đảo giả H†y (Phụ lục D.5)",
        "short": "H†y (0 NFE)",
        "needs_diffusion": False,
        "needs_cc": False,
        "needs_gan": False,
        "supported_tasks": {"deblur_uni", "deblur_aniso", "deblur_gauss"},
        "desc": "Phép nghịch đảo giả trực tiếp H†y (0 NFEs, Phụ lục D.5 tr. 18): đạt 32.41 dB trên mờ sạch nhưng khuếch đại nhiễu mạnh và sụp đổ khi có nhiễu đo.",
    },
    "mmse_1step": {
        "name": "MMSE 1 bước (Hình 15)",
        "short": "MMSE 1-step",
        "needs_diffusion": True,
        "needs_cc": False,
        "needs_gan": False,
        "supported_tasks": {"deno"},
        "desc": "Chọn mốc t* gần σ_y nhất theo Phụ lục B (t* = argmin |σ_t − σ_0|) và gọi mạng diffusion đúng 1 lần (1 NFE) để ước lượng ảnh sạch.",
    },
    "dgp": {
        "name": "DGP – Deep Generative Prior",
        "short": "DGP",
        "needs_diffusion": False,
        "needs_cc": False,
        "needs_gan": True,
        "supported_tasks": {"sr_block", "sr_bicubic", "deblur_uni", "deblur_aniso", "deblur_gauss", "inpainting", "color"},
        "desc": "Tối ưu hóa vector ẩn z và trọng số generator GAN theo từng giai đoạn (Pan et al., ECCV 2020; preset bảng gốc 1.500 NFEs).",
    },
    "red_sd": {
        "name": "RED-SD (Steepest Descent · Phụ lục F)",
        "short": "RED-SD",
        "needs_diffusion": True,
        "needs_cc": False,
        "needs_gan": False,
        "supported_tasks": {"sr_block", "sr_bicubic", "deblur_uni", "deblur_aniso", "deblur_gauss"},
        "desc": "Vòng lặp hạ dốc đứng trên kênh độ sáng Y (YCbCr, giữ cố định Cb/Cr), dùng bước cuối t=0 của mạng diffusion (σ=0.005), λ=500, 100 bước SR / 500 bước khử mờ.",
    },
    "snips": {
        "name": "SNIPS (Spectral Langevin · Phụ lục F)",
        "short": "SNIPS",
        "needs_diffusion": True,
        "needs_cc": False,
        "needs_gan": False,
        "supported_tasks": {
            "sr_block",
            "sr_bicubic",
            "deblur_uni",
            "deblur_aniso",
            "deblur_gauss",
            "inpainting",
            "color",
            "deno",
            "cs",
        },
        "desc": "Sampler Langevin trong miền phổ SVD của H dùng chung mạng diffusion với DDRM. Preset so sánh gốc: 1.000 mốc, τ = 1, c = 0.67.",
    },
    "ddrm": {
        "name": "DDRM (vô điều kiện)",
        "short": "DDRM",
        "needs_diffusion": True,
        "needs_cc": False,
        "needs_gan": False,
        "supported_tasks": {
            "sr_block",
            "sr_bicubic",
            "deblur_uni",
            "deblur_aniso",
            "deblur_gauss",
            "inpainting",
            "color",
            "deno",
            "cs",
        },
        "desc": "Denoising Diffusion Restoration Models trong miền phổ SVD (Kawar et al., NeurIPS 2022). Preset chính: 20 bước, η = 0.85, η_b = 1.0.",
    },
    "ddrm_cc": {
        "name": "DDRM-CC (có điều kiện lớp)",
        "short": "DDRM-CC",
        "needs_diffusion": False,
        "needs_cc": True,
        "needs_gan": False,
        "supported_tasks": {
            "sr_block",
            "sr_bicubic",
            "deblur_uni",
            "deblur_aniso",
            "deblur_gauss",
            "inpainting",
            "color",
            "deno",
            "cs",
        },
        "desc": "Biến thể DDRM dùng mạng diffusion có điều kiện lớp (ImageNet guided-diffusion) + classifier guidance theo nhãn lớp hợp lệ (0–999).",
    },
    "ilvr": {
        "name": "ILVR (Phụ lục H)",
        "short": "ILVR",
        "needs_diffusion": True,
        "needs_cc": False,
        "needs_gan": False,
        "supported_tasks": {
            "sr_block",
            "sr_bicubic",
            "deblur_uni",
            "deblur_aniso",
            "deblur_gauss",
            "inpainting",
            "color",
            "cs",
        },
        "desc": "Iterative Latent Variable Refinement (Choi et al., 2021; 250 bước gốc hoặc 20 bước theo Phụ lục H). Tương đương DDRM khi η = η_b = 1, σ_y = 0 (không xử lý nhiễu đo).",
    },
}


@dataclass
class RuntimeContext:
    """Actual runtime execution environment shown separately from paper references."""

    dataset_label: str = "Khuôn mặt 64 × 64 (CelebA-HQ · Test/)"
    image_size: int = 64
    device: str = "cpu"
    diffusion_ckpt_path: str = ""
    diffusion_ckpt_label: str = "checkpoint của nhóm (ckpt_708000.pth)"
    diffusion_arch: str = "simple"  # "simple" | "openai_uncond" | "openai_cc"
    diffusion_ready: bool = False
    diffusion_reason: str = ""
    cc_ckpt_path: str = ""
    cc_classifier_path: str = ""
    cc_class_label: Optional[int] = None
    cc_image_size: int = 256
    cc_ready: bool = False
    cc_reason: str = "Cần checkpoint diffusion có điều kiện lớp (ImageNet guided-diffusion) và nhãn lớp hợp lệ."
    gan_ckpt_path: str = ""
    gan_arch: str = "biggan256"
    gan_image_size: int = 256
    gan_class_label: Optional[int] = None
    gan_ready: bool = False
    gan_reason: str = "Cần checkpoint GAN tương thích"

    def summary_badge(self) -> str:
        return f"{self.dataset_label} · {self.diffusion_ckpt_label} · {self.device.upper()}"


@dataclass
class CombinationSpec:
    task_id: str
    method_id: str
    display_name: str
    source_label: str
    source_kind: str  # "paper_table" | "paper_figure" | "group_extension"
    status: str  # STATUS_RUNNABLE | STATUS_MISSING_CKPT | STATUS_UNSUPPORTED_OP
    status_reason: str
    checkpoint_req: str
    paper_ref: Optional[Dict[str, Any]] = None
    paper_ref_table: Optional[str] = None
    paper_ref_condition: Optional[str] = None
    qualitative_only_note: Optional[str] = None
    default_checked: bool = False


def _is_close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol


def get_task_provenance(task_id: str, task_params: Dict[str, Any]) -> Tuple[str, str, str]:
    """
    Returns (source_label, source_kind, detail_note) for the task + operator config itself.
    """
    sigma_y = float(task_params.get("sigma_y", 0.0))

    if task_id == "sr_block":
        factor = int(task_params.get("factor", 4))
        if factor == 4 and _is_close(sigma_y, 0.0):
            return ("Paper · Bảng 1", "paper_table", r"ImageNet 256×256 · $\sigma_y = 0$")
        if factor == 4 and _is_close(sigma_y, 0.05):
            return ("Paper · Bảng 2", "paper_table", r"ImageNet 256×256 · $\sigma_y = 0.05$")
        if factor in (4, 8, 16) and (_is_close(sigma_y, 0.0) or _is_close(sigma_y, 0.1)):
            return ("Paper · Hình 1, 7, 9", "paper_figure", "Chỉ đối chiếu định tính (nhóm tự đo)")
        if factor == 2 and _is_close(sigma_y, 0.0):
            return ("Paper · Hình 1", "paper_figure", "Chỉ đối chiếu định tính (nhóm tự đo)")
        return (LABEL_EXT, "group_extension", rf"SR khối $\times {factor}$, $\sigma_y = {sigma_y:.3f}$")

    if task_id == "sr_bicubic":
        factor = int(task_params.get("factor", 4))
        zero_thr = float(task_params.get("zero_threshold", 0.03))
        if factor == 4 and _is_close(zero_thr, 0.03):
            if _is_close(sigma_y, 0.0):
                return ("Paper · Bảng 7", "paper_table", r"ImageNet 256×256 · $\sigma_y = 0$")
            if _is_close(sigma_y, 0.05):
                return ("Paper · Bảng 8", "paper_table", r"ImageNet 256×256 · $\sigma_y = 0.05$")
        return (LABEL_EXT, "group_extension", rf"SR bicubic $\times {factor}$, $\sigma_y = {sigma_y:.3f}$")

    if task_id == "deblur_uni":
        k = int(task_params.get("kernel_size", 9))
        boundary = str(task_params.get("boundary", "zero"))
        zero_thr = float(task_params.get("zero_threshold", 0.03))
        if k == 9 and boundary == "zero" and _is_close(zero_thr, 0.03):
            if _is_close(sigma_y, 0.0):
                return ("Paper · Bảng 1", "paper_table", r"ImageNet 256×256 · $\sigma_y = 0$")
            if _is_close(sigma_y, 0.05):
                return ("Paper · Bảng 2", "paper_table", r"ImageNet 256×256 · $\sigma_y = 0.05$")
            if _is_close(sigma_y, 0.1) or _is_close(sigma_y, 0.01):
                return ("Paper · Hình 1, 6, 8", "paper_figure", "Chỉ đối chiếu định tính (nhóm tự đo)")
        return (LABEL_EXT, "group_extension", rf"Mờ đều ${k}\times {k}$, biên `{boundary}`")

    if task_id == "deblur_aniso":
        k = int(task_params.get("kernel_size", 9))
        sh = float(task_params.get("sigma_horiz", 20.0))
        sv = float(task_params.get("sigma_vert", 1.0))
        boundary = str(task_params.get("boundary", "zero"))
        zero_thr = float(task_params.get("zero_threshold", 0.03))
        if k == 9 and _is_close(sh, 20.0) and _is_close(sv, 1.0) and boundary == "zero" and _is_close(zero_thr, 0.03):
            if _is_close(sigma_y, 0.0):
                return ("Paper · Bảng 7", "paper_table", r"$\sigma_x = 20,\ \sigma_y = 1$ · sạch")
            if _is_close(sigma_y, 0.05):
                return ("Paper · Bảng 8", "paper_table", r"$\sigma_x = 20,\ \sigma_y = 1$ · nhiễu $0.05$")
        return (LABEL_EXT, "group_extension", rf"$\sigma_x = {sh},\ \sigma_y = {sv}$")

    if task_id == "deblur_gauss":
        return (LABEL_EXT, "group_extension", "Tách riêng khỏi Bảng 7–8")

    if task_id == "inpainting":
        mode = str(task_params.get("mask_mode", "random_50"))
        if mode == "random_50":
            return ("Paper · Hình 3, 8, 9", "paper_figure", "Chỉ minh họa định tính · mất 50%")
        if mode in ("lorem", "lolcat"):
            return ("Paper · Hình 1, 3", "paper_figure", "Chỉ minh họa định tính · mặt nạ chữ")
        return (LABEL_EXT, "group_extension", "Mặt nạ tùy chỉnh của nhóm")

    if task_id == "color":
        return ("Paper · Hình 1, 5, 10", "paper_figure", "Chỉ minh họa định tính · đa seed")

    if task_id == "deno":
        if _is_close(sigma_y, 0.75):
            return ("Paper · Hình 15", "paper_figure", r"Chỉ minh họa định tính · $\sigma_y = 0.75$")
        return (LABEL_EXT, "group_extension", rf"$\sigma_y = {sigma_y:.3f}$ (Hình 15 dùng $0.75$)")

    # cs
    return (LABEL_EXT, "group_extension", "Mở rộng dùng WalshHadamardCS")


def get_ordered_methods_for_task(task_id: str, include_extensions: bool = True) -> List[str]:
    """
    Section 4: Determine the ordered candidate methods presented when user selects a task.
    """
    if task_id == "sr_block":
        methods = ["baseline", "red_sd", "snips", "ddrm", "dgp", "ddrm_cc"]
        if include_extensions:
            methods.insert(4, "ilvr")
        return methods
    if task_id == "deblur_uni":
        methods = ["baseline", "h_pinv", "red_sd", "snips", "ddrm", "dgp", "ddrm_cc"]
        if include_extensions:
            methods.insert(5, "ilvr")
        return methods
    if task_id == "sr_bicubic":
        methods = ["baseline", "red_sd", "snips", "ddrm", "dgp"]
        if include_extensions:
            methods.insert(4, "ilvr")
            methods.append("ddrm_cc")
        return methods
    if task_id == "deblur_aniso":
        methods = ["baseline", "h_pinv", "red_sd", "snips", "ddrm", "dgp"]
        if include_extensions:
            methods.insert(5, "ilvr")
            methods.append("ddrm_cc")
        return methods
    if task_id == "deno":
        methods = ["baseline", "mmse_1step", "ddrm"]
        if include_extensions:
            methods.extend(["snips", "ddrm_cc", "red_sd", "dgp"])
        return methods
    if task_id == "deblur_gauss":
        methods = ["baseline", "h_pinv", "red_sd", "snips", "ddrm"]
        if include_extensions:
            methods.extend(["ilvr", "ddrm_cc", "dgp"])
        return methods
    if task_id == "inpainting":
        methods = ["baseline", "ddrm", "snips"]
        if include_extensions:
            methods.extend(["ilvr", "ddrm_cc", "dgp", "red_sd", "mmse_1step"])
        return methods
    if task_id == "color":
        methods = ["baseline", "ddrm", "snips"]
        if include_extensions:
            methods.extend(["ilvr", "ddrm_cc", "dgp", "red_sd", "mmse_1step"])
        return methods
    # cs
    methods = ["baseline", "ddrm", "snips"]
    if include_extensions:
        methods.extend(["ilvr", "ddrm_cc", "red_sd", "dgp", "mmse_1step"])
    return methods


def _baseline_display_name(task_id: str, task_params: Dict[str, Any]) -> str:
    if task_id in ("sr_block", "sr_bicubic"):
        return "Bicubic phóng ảnh (Đối chứng)"
    if task_id in ("deblur_uni", "deblur_aniso", "deblur_gauss"):
        return "Ảnh mờ đầu vào (Đối chứng)"
    if task_id == "deno":
        return "Ảnh nhiễu (Đối chứng)"
    if task_id == "inpainting":
        if task_params.get("baseline_inpaint_interp", True):
            return "Vá nội suy (*) (Đối chứng)"
        return "Ảnh che gốc (*) (Đối chứng)"
    if task_id == "color":
        return "Ảnh xám gốc (*) (Đối chứng)"
    if task_id == "cs":
        return "Nghịch đảo giả H†y (*) (Đối chứng)"
    return "Đối chứng đơn giản"


def evaluate_combination(
    task_id: str,
    task_params: Dict[str, Any],
    method_id: str,
    method_params: Dict[str, Any],
    ctx: RuntimeContext,
) -> CombinationSpec:
    """
    Evaluates exact provenance, paper reference numbers (only when exact match!),
    and live runnable/checkpoint/operator compatibility status for (task, method).
    """
    m_meta = METHOD_CATALOG[method_id]
    sigma_y = float(task_params.get("sigma_y", 0.0))

    # 1. Determine display name
    display_name = m_meta["name"]
    use_th32 = bool(method_params.get("ddrm_theorem32", False))
    if method_id == "baseline":
        display_name = _baseline_display_name(task_id, task_params)
    elif method_id == "h_pinv":
        display_name = "Nghịch đảo giả H†y (0 NFEs)"
    elif method_id == "ddrm":
        steps = int(method_params.get("ddrm_steps", 20))
        display_name = f"DDRM ({steps} bước · ĐL 3.2)" if use_th32 else f"DDRM ({steps} bước)"
    elif method_id == "ddrm_cc":
        steps = int(method_params.get("ddrm_steps", 20))
        display_name = f"DDRM-CC ({steps} bước)"
    elif method_id == "red_sd":
        r_steps = int(method_params.get("red_steps", 100 if task_id.startswith("sr") else 500))
        display_name = f"RED-SD ({r_steps} vòng)"
    elif method_id == "snips":
        s_steps = int(method_params.get("snips_steps", 1000))
        display_name = f"SNIPS ({s_steps} mốc)"
    elif method_id == "dgp":
        d_steps = int(method_params.get("dgp_steps", 1500))
        display_name = f"DGP ({d_steps} NFEs)"
    elif method_id == "ilvr":
        i_steps = int(method_params.get("ilvr_steps", 20))
        suffix = "gốc" if i_steps == 250 else "Phụ lục H"
        display_name = f"ILVR ({i_steps} bước · {suffix})"

    # 2. Determine operator compatibility & checkpoint status
    if task_id not in m_meta["supported_tasks"]:
        status = STATUS_UNSUPPORTED_OP
        if method_id == "mmse_1step":
            status_reason = "Chỉ dùng cho Khử nhiễu (H = I)"
        elif method_id == "red_sd":
            status_reason = "Chỉ hỗ trợ SR & Khử mờ"
        elif method_id == "h_pinv":
            status_reason = "Chỉ áp dụng cho Khử mờ (Phụ lục D.5)"
        elif method_id == "ilvr":
            status_reason = "Không áp dụng cho Khử nhiễu thuần (H = I)"
        elif method_id == "dgp":
            if task_id == "deno":
                status_reason = "Không áp dụng cho Khử nhiễu"
            elif task_id == "cs":
                status_reason = "Không áp dụng cho Phép đo nén"
            else:
                status_reason = "Chưa tích hợp cho toán tử này"
        else:
            status_reason = "Chưa tích hợp cho toán tử này"
        ckpt_req = "Không áp dụng"
    elif m_meta["needs_gan"]:
        # Strict fidelity guardrail: faithful DGP requires BOTH Generator G + Discriminator D feature loss
        # and progressive layer-wise unfreezing. Do not run MSE-only approximation as Table 1/2/7/8 DGP.
        ckpt_req = f"Cần checkpoint GAN {ctx.image_size}×{ctx.image_size} gồm đủ (G + D) & Discriminator loss"
        status = STATUS_MISSING_CKPT
        status_reason = (
            f"Tạm khóa để tránh sai lệch: cần checkpoint GAN {ctx.image_size}×{ctx.image_size} "
            "đủ (G + D) + Discriminator feature loss (không dùng bản MSE-only)"
        )
    elif m_meta["needs_cc"]:
        ckpt_req = "Cần checkpoint có điều kiện lớp + nhãn (ImageNet)"
        if ctx.cc_ready:
            if ctx.cc_class_label is None or not (0 <= int(ctx.cc_class_label) <= 999):
                status = STATUS_MISSING_CKPT
                status_reason = "Thiếu nhãn lớp (0–999)"
            elif ctx.cc_image_size != ctx.image_size:
                status = STATUS_MISSING_CKPT
                status_reason = f"Cần ckpt CC {ctx.image_size}×{ctx.image_size}"
            else:
                status = STATUS_RUNNABLE
                status_reason = f"Lớp #{ctx.cc_class_label}"
        else:
            status = STATUS_MISSING_CKPT
            if ctx.image_size == 64:
                status_reason = "Không áp dụng cho khuôn mặt vô điều kiện 64×64 (paper chỉ dùng trên ImageNet có nhãn lớp)"
            else:
                status_reason = "Cần ckpt có điều kiện lớp + nhãn (cài ở Sidebar)"
    elif m_meta["needs_diffusion"]:
        ckpt_req = f"Checkpoint diffusion {ctx.image_size}×{ctx.image_size}"
        if ctx.diffusion_ready:
            if method_id == "ilvr" and sigma_y > 0:
                status = STATUS_RUNNABLE
                status_reason = "Giả định σ_y = 0 (không khử nhiễu đo)"
            else:
                status = STATUS_RUNNABLE
                status_reason = "Sẵn sàng"
        else:
            status = STATUS_MISSING_CKPT
            status_reason = ctx.diffusion_reason or "Chưa nạp checkpoint diffusion"
    else:
        ckpt_req = "Không cần checkpoint"
        status = STATUS_RUNNABLE
        status_reason = "0 NFEs"

    # 3. Determine exact provenance label & paper reference metrics
    source_label = LABEL_EXT
    source_kind = "group_extension"
    paper_ref = None
    paper_ref_table = None
    paper_ref_condition = None
    qualitative_only_note = None

    task_source_label, task_source_kind, _ = get_task_provenance(task_id, task_params)

    ddrm_steps = int(method_params.get("ddrm_steps", 20))
    ddrm_eta = float(method_params.get("ddrm_eta", 0.85))
    ddrm_etaB = float(method_params.get("ddrm_etaB", 1.0))
    is_ddrm_paper_eta = (not use_th32) and _is_close(ddrm_eta, 0.85, 1e-3) and _is_close(ddrm_etaB, 1.0, 1e-3)

    red_steps = int(method_params.get("red_steps", 100 if task_id.startswith("sr") else 500))
    red_lam = float(method_params.get("red_lambda", 500.0))
    snips_steps = int(method_params.get("snips_steps", 1000))
    snips_tau = int(method_params.get("snips_tau", 1))
    snips_c = float(method_params.get("snips_c", 0.67))
    dgp_steps = int(method_params.get("dgp_steps", 1500))

    # Special paper references independent of table grids
    if method_id == "h_pinv" and task_id == "deblur_uni" and task_source_label == "Paper · Bảng 1":
        source_label = "Paper · Phụ lục D.5"
        source_kind = "paper_table"
        paper_ref = PAPER_TABLE_METRICS[("Phụ lục D.5", "deblur_uni", "h_pinv")]
        paper_ref_table = "Phụ lục D.5"
    elif method_id == "h_pinv" and task_id == "deblur_uni" and sigma_y > 0:
        source_label = "Paper · Phụ lục D.5"
        source_kind = "paper_figure"
        qualitative_only_note = "Phụ lục D.5 (tr. 18): khi có nhiễu đo, H†y khuếch đại nhiễu mạnh và không cho đầu ra hợp lệ."
    elif method_id == "ddrm" and use_th32:
        source_label = "Paper · Định lý 3.2"
        source_kind = "paper_figure"
        qualitative_only_note = "Lịch lý thuyết Định lý 3.2 (η=1, η_b(t, s_i) = 2σ_t²/(σ_t² + σ_y²/s_i²)) giúp ELBO DDRM tương đương DDPM/DDIM."
    elif method_id == "ilvr":
        i_steps = int(method_params.get("ilvr_steps", 20))
        if _is_close(sigma_y, 0.0) and i_steps in (20, 250):
            source_label = "Paper · Phụ lục H"
            source_kind = "paper_figure"
            qualitative_only_note = "Phụ lục H (tr. 21–22): trên bài toán không nhiễu, ILVR tương đương DDRM với η=η_b=1, σ_y=0."

    # Case A: Tables 1 & 2 (SR x4 block-average OR Uniform 9x9 zero-padded ZERO=0.03)
    if source_label == LABEL_EXT and task_id in ("sr_block", "deblur_uni") and task_source_label in ("Paper · Bảng 1", "Paper · Bảng 2"):
        tbl = "Bảng 1" if task_source_label == "Paper · Bảng 1" else "Bảng 2"
        if method_id == "baseline":
            source_label = f"Paper · {tbl}"
            source_kind = "paper_table"
            paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, "baseline")]
            paper_ref_table = tbl
        elif method_id == "dgp":
            if dgp_steps == 1500:
                source_label = f"Paper · {tbl}"
                source_kind = "paper_table"
                paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, "dgp")]
                paper_ref_table = tbl
        elif method_id == "red_sd":
            expected_red = 100 if task_id == "sr_block" else 500
            if _is_close(red_lam, 500.0, 1e-3) and red_steps == expected_red:
                source_label = f"Paper · {tbl}"
                source_kind = "paper_table"
                paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, "red_sd")]
                paper_ref_table = tbl
            elif tbl == "Bảng 1" and _is_close(red_lam, 500.0, 1e-3) and (f"Bảng 4 ({red_steps} bước)", task_id, "red_sd") in PAPER_TABLE_METRICS:
                t4_key = f"Bảng 4 ({red_steps} bước)"
                source_label = "Paper · Bảng 4"
                source_kind = "paper_table"
                paper_ref = PAPER_TABLE_METRICS[(t4_key, task_id, "red_sd")]
                paper_ref_table = t4_key
        elif method_id == "snips":
            if snips_steps == 1000 and snips_tau == 1 and _is_close(snips_c, 0.67, 1e-3):
                source_label = f"Paper · {tbl}"
                source_kind = "paper_table"
                paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, "snips")]
                paper_ref_table = tbl
        elif method_id in ("ddrm", "ddrm_cc"):
            if is_ddrm_paper_eta and ddrm_steps == 20:
                source_label = f"Paper · {tbl}"
                source_kind = "paper_table"
                paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, method_id)]
                paper_ref_table = tbl
            elif is_ddrm_paper_eta and ddrm_steps == 100 and tbl == "Bảng 2":
                t56 = "Bảng 5" if task_id == "sr_block" else "Bảng 6"
                source_label = f"Paper · {t56}"
                source_kind = "paper_table"
                paper_ref = PAPER_TABLE_METRICS[(t56, task_id, f"{method_id}_100")]
                paper_ref_table = t56
            # Note: 10 steps on demo or custom eta -> remains (*) Mở rộng của nhóm!

    # Case B: Tables 7 & 8 (SR x4 bicubic OR Anisotropic Gaussian sigma_h=20, sigma_v=1)
    elif task_id in ("sr_bicubic", "deblur_aniso") and task_source_label in ("Paper · Bảng 7", "Paper · Bảng 8"):
        tbl = "Bảng 7" if task_source_label == "Paper · Bảng 7" else "Bảng 8"
        if method_id == "baseline":
            source_label = f"Paper · {tbl}"
            source_kind = "paper_table"
            paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, "baseline")]
            paper_ref_table = tbl
        elif method_id == "dgp" and dgp_steps == 1500:
            source_label = f"Paper · {tbl}"
            source_kind = "paper_table"
            paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, "dgp")]
            paper_ref_table = tbl
        elif method_id == "red_sd":
            expected_red = 100 if task_id == "sr_bicubic" else 500
            if _is_close(red_lam, 500.0, 1e-3) and red_steps == expected_red:
                source_label = f"Paper · {tbl}"
                source_kind = "paper_table"
                paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, "red_sd")]
                paper_ref_table = tbl
        elif method_id == "snips" and snips_steps == 1000 and snips_tau == 1 and _is_close(snips_c, 0.67, 1e-3):
            source_label = f"Paper · {tbl}"
            source_kind = "paper_table"
            paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, "snips")]
            paper_ref_table = tbl
        elif method_id == "ddrm" and is_ddrm_paper_eta and ddrm_steps == 20:
            source_label = f"Paper · {tbl}"
            source_kind = "paper_table"
            paper_ref = PAPER_TABLE_METRICS[(tbl, task_id, "ddrm")]
            paper_ref_table = tbl
        # Notice: ddrm_cc is NOT in Tables 7–8 -> stays (*) Mở rộng của nhóm!

    # Case C: Denoising Figure 15 (sigma_y = 0.75 on [0, 1])
    elif task_id == "deno" and task_source_label == "Paper · Hình 15":
        if method_id == "baseline":
            source_label = "Paper · Hình 15"
            source_kind = "paper_figure"
            qualitative_only_note = "Paper chỉ cung cấp đối chiếu định tính (cột Noisy, Hình 15); PSNR/SSIM do nhóm tự đo."
        elif method_id == "mmse_1step":
            source_label = "Paper · Hình 15"
            source_kind = "paper_figure"
            qualitative_only_note = "Paper chỉ cung cấp đối chiếu định tính (cột Denoised MMSE 1 bước, Hình 15); PSNR/SSIM do nhóm tự đo."
        elif method_id == "ddrm" and is_ddrm_paper_eta and ddrm_steps == 20:
            source_label = "Paper · Hình 15"
            source_kind = "paper_figure"
            qualitative_only_note = "Paper chỉ cung cấp đối chiếu định tính (cột DDRM-20, Hình 15); PSNR/SSIM do nhóm tự đo."

    # Case D: Qualitative Paper Figure tasks (SR x8/x16/x2, Inpainting 50%/text, Colorization, noisy deblur Fig 6/8)
    elif task_source_kind == "paper_figure":
        if method_id == "ddrm" and is_ddrm_paper_eta and ddrm_steps in (20, 100):
            if task_id == "color" and ddrm_steps == 20:
                source_label = "Paper · Hình 1, Hình 10, Hình 11"
            elif task_id == "color" and ddrm_steps == 100:
                source_label = "Paper · Hình 5"
            else:
                source_label = task_source_label
            source_kind = "paper_figure"
            qualitative_only_note = "Paper chỉ cung cấp đối chiếu định tính (hình minh họa); PSNR/SSIM do nhóm tự đo trên dữ liệu thực tế."
        elif method_id == "ddrm_cc" and task_id == "color" and is_ddrm_paper_eta and ddrm_steps == 100:
            source_label = "Paper · Hình 5"
            source_kind = "paper_figure"
            qualitative_only_note = "Hình 5 dùng DDRM-CC (100 bước) trên ImageNet 512×512 (đối chiếu định tính); PSNR/SSIM do nhóm tự đo."
        elif method_id == "baseline" and task_id == "sr_block":
            source_label = task_source_label
            source_kind = "paper_figure"
            qualitative_only_note = "Đối chiếu trực quan ảnh suy giảm / bicubic; paper không có bảng PSNR/SSIM cho cấu hình này."

    if paper_ref_table is not None:
        paper_ref_condition = TABLE_BENCHMARK_CONDITIONS.get(paper_ref_table)

    # 4. Default selection heuristic per task (fast, clean, runnable defaults)
    default_checked = False
    if status == STATUS_RUNNABLE:
        if task_id == "deno":
            default_checked = method_id in ("baseline", "mmse_1step", "ddrm")
        elif task_id in ("deblur_uni", "deblur_aniso", "deblur_gauss"):
            default_checked = method_id in ("baseline", "h_pinv", "red_sd", "ddrm")
        elif task_id in ("sr_block", "sr_bicubic"):
            default_checked = method_id in ("baseline", "red_sd", "ddrm")
        else:
            default_checked = method_id in ("baseline", "ddrm")

    return CombinationSpec(
        task_id=task_id,
        method_id=method_id,
        display_name=display_name,
        source_label=source_label,
        source_kind=source_kind,
        status=status,
        status_reason=status_reason,
        checkpoint_req=ckpt_req,
        paper_ref=paper_ref,
        paper_ref_table=paper_ref_table,
        paper_ref_condition=paper_ref_condition,
        qualitative_only_note=qualitative_only_note,
        default_checked=default_checked,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. KERNEL & MASK BUILDERS + OPERATOR FACTORY
# ─────────────────────────────────────────────────────────────────────────────

def build_bicubic_1d_kernel(factor: int) -> np.ndarray:
    """Exact Keys cubic kernel (a = -0.5) used by DDRM SRConv (runners/diffusion.py)."""
    def _cubic(x: float, a: float = -0.5) -> float:
        ax = abs(x)
        if ax <= 1.0:
            return (a + 2.0) * ax**3 - (a + 3.0) * ax**2 + 1.0
        if ax < 2.0:
            return a * ax**3 - 5.0 * a * ax**2 + 8.0 * a * ax - 4.0 * a
        return 0.0

    k = np.zeros((factor * 4,), dtype=np.float64)
    for i in range(factor * 4):
        x = (1.0 / factor) * (i - np.floor(factor * 4 / 2.0) + 0.5)
        k[i] = _cubic(x)
    k = k / np.sum(k)
    return k.astype(np.float32)


def build_gaussian_1d_kernel(kernel_size: int, sigma: float) -> np.ndarray:
    k = int(kernel_size)
    if k % 2 == 0:
        k += 1
    half = k // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    sigma_safe = max(float(sigma), 1e-4)
    weights = np.exp(-0.5 * (coords / sigma_safe) ** 2)
    weights = weights / np.sum(weights)
    return weights.astype(np.float32)


def load_preset_mask_array(mask_path: str, image_size: int) -> np.ndarray:
    """Loads binary mask (H, W) uint8 with 1 = kept pixel, 0 = missing pixel."""
    loaded = np.load(mask_path)
    if loaded.ndim == 3:
        if loaded.shape[0] in (1, 3) and loaded.shape[0] != loaded.shape[1]:
            loaded = loaded.transpose(1, 2, 0)
        loaded = loaded[:, :, 0]
    if loaded.max() <= 1:
        loaded = (loaded * 255).astype(np.uint8)
    else:
        loaded = loaded.astype(np.uint8)
    mask_img = Image.fromarray(loaded)
    if mask_img.size != (image_size, image_size):
        mask_img = mask_img.resize((image_size, image_size), resample=Image.NEAREST)
    return (np.array(mask_img) > 0).astype(np.uint8)


def build_inpainting_mask(
    image_size: int,
    task_params: Dict[str, Any],
    custom_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Builds a (H, W) uint8 binary mask: 1 = kept, 0 = missing.
    Also returns metadata (mode, missing_ratio_actual, seed, description).
    """
    mode = str(task_params.get("mask_mode", "random_50"))
    seed = int(task_params.get("mask_seed", 1234))

    if mode == "lorem":
        path = os.path.join(CURRENT_DIR, "inp_masks", "lorem3.npy")
        mask = load_preset_mask_array(path, image_size)
        desc = "Mặt nạ chữ gốc paper (lorem3.npy)"
    elif mode == "lolcat":
        path = os.path.join(CURRENT_DIR, "inp_masks", "lolcat_extra.npy")
        mask = load_preset_mask_array(path, image_size)
        desc = "Mặt nạ chữ gốc paper (lolcat_extra.npy)"
    elif mode == "rect":
        mask = np.ones((image_size, image_size), dtype=np.uint8)
        rx = max(0, min(image_size - 1, int(task_params.get("rect_x", image_size // 4))))
        ry = max(0, min(image_size - 1, int(task_params.get("rect_y", image_size // 4))))
        rw = max(1, min(image_size - rx, int(task_params.get("rect_w", image_size // 2))))
        rh = max(1, min(image_size - ry, int(task_params.get("rect_h", image_size // 2))))
        mask[ry : ry + rh, rx : rx + rw] = 0
        desc = f"Hộp chữ nhật (*) x={rx}, y={ry}, w={rw}, h={rh}"
    elif mode == "custom_draw" and custom_mask is not None:
        arr = np.asarray(custom_mask)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.shape != (image_size, image_size):
            arr = np.array(
                Image.fromarray((arr > 0).astype(np.uint8) * 255).resize((image_size, image_size), Image.NEAREST)
            )
        mask = (arr > 0).astype(np.uint8)
        # Safety: avoid 100% missing or 0% missing
        if mask.sum() == 0:
            mask[0, 0] = 1
        desc = "Mặt nạ tự vẽ / tùy chỉnh (*)"
    else:
        ratio = 0.5 if mode == "random_50" else float(task_params.get("missing_ratio", 0.5))
        ratio = max(0.01, min(0.95, ratio))
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        n_pix = image_size * image_size
        n_miss = max(1, min(n_pix - 1, int(round(n_pix * ratio))))
        perm = torch.randperm(n_pix, generator=g, device="cpu").numpy()
        mask = np.ones((n_pix,), dtype=np.uint8)
        mask[perm[:n_miss]] = 0
        mask = mask.reshape(image_size, image_size)
        desc = f"Mất ngẫu nhiên {ratio * 100:.1f}% pixel (seed={seed})"

    actual_missing_ratio = float(1.0 - mask.mean())
    return mask, {
        "mask_mode": mode,
        "missing_ratio_actual": actual_missing_ratio,
        "missing_pixels": int((mask == 0).sum()),
        "total_pixels": int(mask.size),
        "mask_seed": seed,
        "mask_desc": desc,
    }


def build_task_operator(
    task_id: str,
    task_params: Dict[str, Any],
    channels: int,
    image_size: int,
    device: torch.device,
    custom_mask: Optional[np.ndarray] = None,
) -> Tuple[H_functions, Dict[str, Any]]:
    """
    Constructs the exact H_functions SVD operator and rich metadata for any of the 9 tasks.
    Never forms a dense n x n matrix!
    """
    meta: Dict[str, Any] = {
        "task_id": task_id,
        "image_size": image_size,
        "channels": channels,
    }

    if task_id == "sr_block":
        factor = int(task_params.get("factor", 4))
        if image_size % factor != 0:
            raise ValueError(f"Kích thước ảnh {image_size} không chia hết cho tỷ lệ ×{factor}.")
        H_funcs = SuperResolution(channels, image_size, factor, device)
        meta.update({
            "operator": "SuperResolution",
            "factor": factor,
            "y_dim": image_size // factor,
            "summary": f"SR trung bình khối ×{factor} ({image_size}→{image_size // factor})",
        })
        return H_funcs, meta

    if task_id == "sr_bicubic":
        factor = int(task_params.get("factor", 4))
        if image_size % factor != 0:
            raise ValueError(f"Kích thước ảnh {image_size} không chia hết cho tỷ lệ ×{factor}.")
        zero_thr = float(task_params.get("zero_threshold", 0.03))
        k_np = build_bicubic_1d_kernel(factor)
        kernel = torch.from_numpy(k_np).float().to(device)
        H_funcs = SRConv(kernel / kernel.sum(), channels, image_size, device, stride=factor, ZERO=zero_thr)
        meta.update({
            "operator": "SRConv (bicubic)",
            "factor": factor,
            "y_dim": image_size // factor,
            "kernel_1d": k_np,
            "zero_threshold": zero_thr,
            "num_zeroed_2d": H_funcs.num_zeroed_2d,
            "boundary": "reflect",
            "summary": f"SR kernel bicubic ×{factor} (a=-0.5, ZERO={zero_thr})",
        })
        return H_funcs, meta

    if task_id == "deblur_uni":
        k_size = int(task_params.get("kernel_size", 9))
        if k_size % 2 == 0:
            k_size += 1
        boundary = str(task_params.get("boundary", "zero"))
        zero_thr = float(task_params.get("zero_threshold", 0.03))
        kernel = torch.full((k_size,), 1.0 / k_size, dtype=torch.float32, device=device)
        H_funcs = Deblurring(kernel, channels, image_size, device, ZERO=zero_thr, boundary=boundary)
        meta.update({
            "operator": "Deblurring (uniform)",
            "kernel_size": k_size,
            "kernel_1d": kernel.detach().cpu().numpy(),
            "kernel_2d": np.outer(kernel.detach().cpu().numpy(), kernel.detach().cpu().numpy()),
            "boundary": boundary,
            "zero_threshold": zero_thr,
            "num_zeroed_1d": H_funcs.num_zeroed_1d,
            "num_zeroed_2d": H_funcs.num_zeroed_2d,
            "summary": f"Khử mờ đều {k_size}×{k_size} (biên={boundary}, ZERO={zero_thr}, cắt {H_funcs.num_zeroed_2d}/{image_size**2} SV)",
        })
        return H_funcs, meta

    if task_id == "deblur_aniso":
        k_size = int(task_params.get("kernel_size", 9))
        if k_size % 2 == 0:
            k_size += 1
        sigma_h = float(task_params.get("sigma_horiz", 20.0))
        sigma_v = float(task_params.get("sigma_vert", 1.0))
        boundary = str(task_params.get("boundary", "zero"))
        zero_thr = float(task_params.get("zero_threshold", 0.03))
        kv_np = build_gaussian_1d_kernel(k_size, sigma_v)  # vertical (rows -> kernel1)
        kh_np = build_gaussian_1d_kernel(k_size, sigma_h)  # horizontal (cols -> kernel2)
        k1 = torch.from_numpy(kv_np).float().to(device)
        k2 = torch.from_numpy(kh_np).float().to(device)
        H_funcs = Deblurring2D(k1, k2, channels, image_size, device, ZERO=zero_thr, boundary=boundary)
        meta.update({
            "operator": "Deblurring2D (anisotropic Gaussian)",
            "kernel_size": k_size,
            "sigma_horiz": sigma_h,
            "sigma_vert": sigma_v,
            "kernel_vert": kv_np,
            "kernel_horiz": kh_np,
            "kernel_2d": np.outer(kv_np, kh_np),
            "boundary": boundary,
            "zero_threshold": zero_thr,
            "num_zeroed_1d_v": H_funcs.num_zeroed_1d_v,
            "num_zeroed_1d_h": H_funcs.num_zeroed_1d_h,
            "num_zeroed_2d": H_funcs.num_zeroed_2d,
            "summary": f"Khử mờ bất đẳng hướng {k_size}×{k_size} (σ_ngang={sigma_h}, σ_dọc={sigma_v}, biên={boundary}, ZERO={zero_thr})",
        })
        return H_funcs, meta

    if task_id == "deblur_gauss":
        k_size = int(task_params.get("kernel_size", 5))
        if k_size % 2 == 0:
            k_size += 1
        sigma_k = float(task_params.get("sigma_kernel", 10.0))
        boundary = str(task_params.get("boundary", "zero"))
        zero_thr = float(task_params.get("zero_threshold", 0.03))
        k_np = build_gaussian_1d_kernel(k_size, sigma_k)
        kernel = torch.from_numpy(k_np).float().to(device)
        H_funcs = Deblurring(kernel, channels, image_size, device, ZERO=zero_thr, boundary=boundary)
        meta.update({
            "operator": "Deblurring (isotropic Gaussian)",
            "kernel_size": k_size,
            "sigma_kernel": sigma_k,
            "kernel_1d": k_np,
            "kernel_2d": np.outer(k_np, k_np),
            "boundary": boundary,
            "zero_threshold": zero_thr,
            "num_zeroed_1d": H_funcs.num_zeroed_1d,
            "num_zeroed_2d": H_funcs.num_zeroed_2d,
            "summary": f"Khử mờ Gaussian đẳng hướng {k_size}×{k_size} (σ={sigma_k}, biên={boundary}, ZERO={zero_thr})",
        })
        return H_funcs, meta

    if task_id == "inpainting":
        mask_np, mask_meta = build_inpainting_mask(image_size, task_params, custom_mask=custom_mask)
        mask_t = torch.from_numpy(mask_np).to(device)
        missing_r = torch.nonzero(mask_t.reshape(-1) == 0, as_tuple=False).long().reshape(-1) * channels
        missing = torch.cat([missing_r + ch for ch in range(channels)], dim=0)
        H_funcs = Inpainting(channels, image_size, missing, device)
        meta.update({
            "operator": "Inpainting",
            "mask_np": mask_np,
            **mask_meta,
            "summary": f"Vá ảnh ({mask_meta['mask_desc']}, mất {mask_meta['missing_ratio_actual'] * 100:.1f}%)",
        })
        return H_funcs, meta

    if task_id == "color":
        H_funcs = Colorization(image_size, device)
        meta.update({
            "operator": "Colorization",
            "weights": H_funcs.weights.detach().cpu().numpy(),
            "summary": "Tô màu ảnh xám (trung bình RGB: 0.3333, 0.3334, 0.3333)",
        })
        return H_funcs, meta

    if task_id == "deno":
        H_funcs = Denoising(channels, image_size, device)
        meta.update({
            "operator": "Denoising (H = I)",
            "summary": "Khử nhiễu Gaussian (H = I)",
        })
        return H_funcs, meta

    if task_id == "cs":
        keep_ratio = float(task_params.get("keep_ratio", 0.25))
        keep_ratio = max(0.02, min(0.95, keep_ratio))
        perm_seed = int(task_params.get("perm_seed", 1234))
        n_pix = image_size * image_size
        keep_count = max(1, min(n_pix, int(round(n_pix * keep_ratio))))
        g = torch.Generator(device="cpu")
        g.manual_seed(perm_seed)
        perm = torch.randperm(n_pix, generator=g, device="cpu").to(device)
        approx_ratio = max(1, int(round(1.0 / keep_ratio)))
        H_funcs = WalshHadamardCS(channels, image_size, approx_ratio, perm, device, keep_count=keep_count)
        meta.update({
            "operator": "WalshHadamardCS",
            "keep_count_per_ch": keep_count,
            "total_per_ch": n_pix,
            "keep_count_total": keep_count * channels,
            "total_dim": n_pix * channels,
            "keep_ratio_actual": float(keep_count) / float(n_pix),
            "compression_factor": float(n_pix) / float(keep_count),
            "perm_seed": perm_seed,
            "perm_cpu": perm.detach().cpu().numpy(),
            "summary": f"Phép đo nén Walsh-Hadamard (giữ {keep_count}/{n_pix} hệ số/kênh = {100.0 * keep_count / n_pix:.1f}%, seed={perm_seed})",
        })
        return H_funcs, meta

    raise ValueError(f"Tác vụ không hợp lệ: {task_id}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. SHARED SINGLE-MEASUREMENT GENERATOR (FAIR EVALUATION)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SharedMeasurement:
    """Single measurement y_0 generated once and shared identically across all methods."""

    task_id: str
    image_name: str
    clean_01: torch.Tensor        # (1, 3, H, W) in [0, 1]
    clean_m11: torch.Tensor       # (1, 3, H, W) in [-1, 1]
    y_0: torch.Tensor             # (1, m) in model domain [-1, 1] (measurement vector)
    y_clean: torch.Tensor         # (1, m) noiseless H(x) in [-1, 1]
    noise_vec_m11: torch.Tensor   # (1, m) actual noise added in [-1, 1]
    display_degraded_01: torch.Tensor  # (1, 3, H, W) in [0, 1] for visual display
    sigma_y_01: float             # nominal noise std in [0, 1]
    sigma_0_m11: float            # nominal noise std in [-1, 1] (= 2 * sigma_y_01)
    empirical_noise_std_01: float
    empirical_noise_std_m11: float
    measurement_seed: int
    H_funcs: H_functions
    op_meta: Dict[str, Any]
    simulate: bool = True


def create_shared_measurement(
    clean_01: torch.Tensor,
    image_name: str,
    task_id: str,
    task_params: Dict[str, Any],
    config: Any,
    device: torch.device,
    measurement_seed: int = 1234,
    custom_mask: Optional[np.ndarray] = None,
    simulate: bool = True,
    precomputed_operator: Optional[Tuple[H_functions, Dict[str, Any]]] = None,
) -> SharedMeasurement:
    """
    Creates EXACTLY ONE measurement y_0 for an image & degradation condition.
    All evaluated methods must consume this same SharedMeasurement.y_0 tensor.
    Pass `precomputed_operator=(H_funcs, op_meta)` to reuse SVD across large datasets.
    """
    channels = config.data.channels
    image_size = config.data.image_size
    clean_01 = clean_01.to(device).float()
    if clean_01.ndim == 3:
        clean_01 = clean_01.unsqueeze(0)
    clean_m11 = data_transform(config, clean_01)

    if precomputed_operator is not None:
        H_funcs, op_meta = precomputed_operator
    else:
        H_funcs, op_meta = build_task_operator(
            task_id=task_id,
            task_params=task_params,
            channels=channels,
            image_size=image_size,
            device=device,
            custom_mask=custom_mask,
        )

    sigma_y_01 = float(task_params.get("sigma_y", 0.0))
    sigma_0_m11 = 2.0 * sigma_y_01

    if simulate:
        y_clean = H_funcs.H(clean_m11)
        g = torch.Generator(device="cpu")
        g.manual_seed(int(measurement_seed))
        raw_randn = torch.randn(y_clean.shape, generator=g, device="cpu", dtype=y_clean.dtype).to(device)
        if sigma_0_m11 > 0:
            noise_vec = sigma_0_m11 * raw_randn
            y_0 = y_clean + noise_vec
        else:
            noise_vec = torch.zeros_like(y_clean)
            y_0 = y_clean.clone()
    else:
        # Direct mode for pre-degraded external image (Test_Degraded or uploaded degraded image)
        if task_id in ("sr_block", "sr_bicubic", "inpainting"):
            y_0 = H_funcs.H(clean_m11)
        elif task_id == "color":
            gray = clean_m11.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1)
            y_0 = H_funcs.H(gray)
        elif task_id == "cs":
            y_0 = H_funcs.H(clean_m11)
        else:
            # deno, deblur_uni, deblur_aniso, deblur_gauss
            y_0 = clean_m11.reshape(1, -1)
        y_clean = y_0.clone()
        noise_vec = torch.zeros_like(y_0)
        if task_id.startswith("deblur") and sigma_0_m11 == 0.0:
            # Mild noise floor for real/quantized PNG deblurring inputs
            sigma_0_m11 = 0.02
            sigma_y_01 = 0.01

    emp_std_m11 = float(noise_vec.std().item()) if noise_vec.numel() > 1 else 0.0
    emp_std_01 = emp_std_m11 / 2.0

    # Build human-viewable degraded image tensor in [0, 1]
    if task_id in ("deblur_uni", "deblur_aniso", "deblur_gauss", "deno"):
        vis_m11 = y_0.view(1, channels, image_size, image_size)
    elif task_id == "color":
        vis_m11 = y_0.view(1, 1, image_size, image_size).repeat(1, 3, 1, 1)
    elif task_id == "inpainting":
        pinv = H_funcs.H_pinv(y_0).view(1, channels, image_size, image_size)
        # Put missing pixels at -1.0 (black in [0, 1]) instead of 0.0 (mid-gray)
        mask_t = torch.from_numpy(op_meta["mask_np"]).to(device).float().view(1, 1, image_size, image_size)
        vis_m11 = pinv * mask_t + (-1.0) * (1.0 - mask_t)
    elif task_id in ("sr_block", "sr_bicubic"):
        y_dim = op_meta["y_dim"]
        lr_m11 = y_0.view(1, channels, y_dim, y_dim)
        # Nearest-neighbor upsample of actual measurement y_0 for crisp measurement preview
        vis_m11 = torch.nn.functional.interpolate(lr_m11, size=(image_size, image_size), mode="nearest")
    else:
        # cs: show pseudo-inverse H^dagger y
        vis_m11 = H_funcs.H_pinv(y_0).view(1, channels, image_size, image_size)

    display_degraded_01 = inverse_data_transform(config, vis_m11).clamp(0.0, 1.0)

    return SharedMeasurement(
        task_id=task_id,
        image_name=image_name,
        clean_01=clean_01,
        clean_m11=clean_m11,
        y_0=y_0,
        y_clean=y_clean,
        noise_vec_m11=noise_vec,
        display_degraded_01=display_degraded_01,
        sigma_y_01=sigma_y_01,
        sigma_0_m11=sigma_0_m11,
        empirical_noise_std_01=emp_std_01,
        empirical_noise_std_m11=emp_std_m11,
        measurement_seed=int(measurement_seed),
        H_funcs=H_funcs,
        op_meta=op_meta,
        simulate=simulate,
    )
