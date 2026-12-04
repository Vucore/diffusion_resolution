"""
h_visualizer.py
---------------
Task-specific visualizations of the linear degradation operator H (using ONLY
existing operator multiplications / small 1D separable matrices — NEVER forming
a dense n x n matrix in memory) AND publication-ready report exporters
(Per-image CSV, Task Summary CSV, Config JSON, Comparison Figure PNG, ZIP bundle).
"""

from __future__ import annotations

import io
import json
import math
import os
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from datasets import inverse_data_transform
from experiment_spec import SharedMeasurement


_FONT_CACHE: Dict[int, Any] = {}


def _get_unicode_font(size: int = 12):
    """Loads a Unicode TrueType font (supporting Vietnamese, ×, σ, →, ↓) with safe fallback."""
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                f = ImageFont.truetype(path, size=size)
                _FONT_CACHE[size] = f
                return f
            except Exception:
                continue
    f = ImageFont.load_default()
    _FONT_CACHE[size] = f
    return f


# ─────────────────────────────────────────────────────────────────────────────
# 1. PURE NUMPY/PIL COLORMAP & DRAWING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def tensor01_to_pil(t_01: torch.Tensor) -> Image.Image:
    """Converts (1, 3, H, W) or (3, H, W) tensor in [0, 1] to RGB PIL Image."""
    x = t_01.detach().cpu().float().clamp(0.0, 1.0)
    if x.ndim == 4:
        x = x.squeeze(0)
    arr = (x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _viridis_like_lut(vals_01: np.ndarray) -> np.ndarray:
    """Maps normalized [0, 1] 2D array to crisp perceptually-ordered RGB uint8 (H, W, 3)."""
    v = np.clip(vals_01.astype(np.float32), 0.0, 1.0)
    # 5-stop Viridis-inspired palette: deep purple -> indigo -> teal -> emerald -> bright yellow
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [30, 27, 75],     # 0.00 deep indigo
            [49, 104, 142],   # 0.25 slate blue
            [33, 145, 140],   # 0.50 teal
            [94, 201, 98],    # 0.75 emerald
            [253, 231, 37],   # 1.00 yellow
        ],
        dtype=np.float32,
    )
    out = np.zeros((*v.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(v, stops, colors[:, c])
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _diverging_lut(vals_m11: np.ndarray) -> np.ndarray:
    """Maps [-1, 1] 2D array to blue (neg) -> white (0) -> red (pos) RGB uint8."""
    v = np.clip(vals_m11.astype(np.float32), -1.0, 1.0)
    stops = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [37, 99, 235],    # negative: blue
            [248, 250, 252],  # zero: near-white
            [220, 38, 38],    # positive: red
        ],
        dtype=np.float32,
    )
    out = np.zeros((*v.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(v, stops, colors[:, c])
    return np.clip(out, 0, 255).round().astype(np.uint8)


def render_heatmap_pil(
    matrix_2d: np.ndarray,
    out_size: int = 240,
    diverging: bool = False,
    annotate: bool = False,
    title_top: Optional[str] = None,
    title_left: Optional[str] = None,
) -> Image.Image:
    """Renders a 2D numpy array as a clean heatmap PIL image with optional cell values."""
    arr = np.asarray(matrix_2d, dtype=np.float32)
    if diverging:
        max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 1.0
        max_abs = max(max_abs, 1e-8)
        rgb = _diverging_lut(arr / max_abs)
    else:
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if hi - lo < 1e-9:
            norm = np.full_like(arr, 0.5)
        else:
            norm = (arr - lo) / (hi - lo)
        rgb = _viridis_like_lut(norm)

    base = Image.fromarray(rgb, mode="RGB").resize((out_size, out_size), Image.NEAREST)
    pad_top = 28 if title_top else 6
    pad_left = 56 if title_left else 6
    canvas = Image.new("RGB", (out_size + pad_left + 10, out_size + pad_top + 10), (255, 255, 255))
    canvas.paste(base, (pad_left, pad_top))
    draw = ImageDraw.Draw(canvas)
    font_hdr = _get_unicode_font(12)
    font_cell = _get_unicode_font(10)

    # Draw subtle gridlines for small matrices
    rows, cols = arr.shape
    if rows <= 16 and cols <= 16:
        cell_h = out_size / rows
        cell_w = out_size / cols
        for r in range(rows + 1):
            y = int(round(pad_top + r * cell_h))
            draw.line([(pad_left, y), (pad_left + out_size, y)], fill=(255, 255, 255), width=1)
        for c in range(cols + 1):
            x = int(round(pad_left + c * cell_w))
            draw.line([(x, pad_top), (x, pad_top + out_size)], fill=(255, 255, 255), width=1)

        if annotate and rows <= 9 and cols <= 9:
            for r in range(rows):
                for c in range(cols):
                    val = float(arr[r, c])
                    txt = f"{val:.2f}" if abs(val) >= 0.005 else "0"
                    tx = int(pad_left + c * cell_w + 2)
                    ty = int(pad_top + r * cell_h + cell_h * 0.28)
                    # Contrast text color
                    pix_lum = 0.299 * rgb[r, c, 0] + 0.587 * rgb[r, c, 1] + 0.114 * rgb[r, c, 2]
                    tcol = (15, 23, 42) if pix_lum > 140 else (255, 255, 255)
                    draw.text((tx, ty), txt, fill=tcol, font=font_cell)

    if title_top:
        draw.text((pad_left, 6), title_top, fill=(30, 41, 59), font=font_hdr)
    if title_left:
        draw.text((4, pad_top + out_size // 2 - 8), title_left, fill=(30, 41, 59), font=font_hdr)

    return canvas


def highlight_box_on_pil(
    pil_img: Image.Image,
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    zoom: int = 4,
    box_color: Tuple[int, int, int] = (239, 68, 68),
    center_rc: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    """Zooms a PIL image with NEAREST and draws a crisp bounding box around rows [r0, r1], cols [c0, c1]."""
    w, h = pil_img.size
    zoomed = pil_img.resize((w * zoom, h * zoom), Image.NEAREST).convert("RGB")
    draw = ImageDraw.Draw(zoomed)
    x0 = max(0, c0 * zoom)
    y0 = max(0, r0 * zoom)
    x1 = min(w * zoom - 1, (c1 + 1) * zoom - 1)
    y1 = min(h * zoom - 1, (r1 + 1) * zoom - 1)
    for k in range(2):
        draw.rectangle([x0 - k, y0 - k, x1 + k, y1 + k], outline=box_color)
    if center_rc is not None:
        cr, cc = center_rc
        cx = int((cc + 0.5) * zoom)
        cy = int((cr + 0.5) * zoom)
        draw.line([(cx - 5, cy), (cx + 5, cy)], fill=(250, 204, 21), width=2)
        draw.line([(cx, cy - 5), (cx, cy + 5)], fill=(250, 204, 21), width=2)
    return zoomed


# ─────────────────────────────────────────────────────────────────────────────
# 2. TASK-SPECIFIC H INSPECTORS (SECTION 5)
# ─────────────────────────────────────────────────────────────────────────────

def inspect_sr_pixel(
    meas: SharedMeasurement,
    config: Any,
    ry: int,
    cy: int,
    display_size: int = 256,
) -> Dict[str, Any]:
    """
    Section 5 (Super-Resolution):
    Given a measured low-res pixel (ry, cy), computes its exact contributing region in x,
    exact 2D kernel weights (uniform 1/r^2 for block-avg, actual SRConv reflective kernel
    weights from H_small for bicubic), and step-by-step arithmetic per RGB channel.
    """
    sz = config.data.image_size
    c = config.data.channels
    y_dim = meas.op_meta["y_dim"]
    factor = meas.op_meta["factor"]
    ry = max(0, min(y_dim - 1, int(ry)))
    cy = max(0, min(y_dim - 1, int(cy)))

    clean_01_np = meas.clean_01.detach().cpu().squeeze(0).numpy()  # (3, H, W)
    # Exact [0, 1] linear measurements (H(1) = 1 for SR)
    y_clean_01 = ((meas.y_clean.detach().cpu().view(c, y_dim, y_dim) + 1.0) / 2.0).numpy()
    y_noisy_01 = ((meas.y_0.detach().cpu().view(c, y_dim, y_dim) + 1.0) / 2.0).numpy()
    noise_01 = (meas.noise_vec_m11.detach().cpu().view(c, y_dim, y_dim) / 2.0).numpy()

    if meas.task_id == "sr_block":
        rows = np.arange(ry * factor, (ry + 1) * factor)
        cols = np.arange(cy * factor, (cy + 1) * factor)
        w_2d = np.full((factor, factor), 1.0 / (factor ** 2), dtype=np.float32)
        diverging = False
        weight_note = f"Trọng số đều 1/{factor}² = {1.0 / (factor ** 2):.5f} trên khối {factor}×{factor}."
    else:
        # sr_bicubic: exact 1D separable weights from SRConv.H_small (includes reflective boundary folding!)
        H_small = meas.H_funcs.H_small.detach().cpu().numpy()  # (y_dim, img_dim)
        w_row = H_small[ry, :]
        w_col = H_small[cy, :]
        rows = np.where(np.abs(w_row) > 1e-7)[0]
        cols = np.where(np.abs(w_col) > 1e-7)[0]
        w_2d = np.outer(w_row[rows], w_col[cols]).astype(np.float32)
        diverging = True
        weight_note = (
            f"Trọng số thực tế của kernel bicubic SRConv (a=-0.5, biên phản chiếu) "
            f"tại tọa độ đo ({ry}, {cy}): vùng đóng góp {len(rows)}×{len(cols)} điểm ảnh gốc, "
            f"tổng trọng số = {float(w_2d.sum()):.6f} (có trọng số âm do thùy phụ bicubic)."
        )

    patch_rgb = clean_01_np[:, rows[:, None], cols[None, :]]  # (3, nr, nc)
    calc_per_ch = []
    ch_names = ["R", "G", "B"]
    for ch_idx in range(3):
        dot_val = float(np.sum(w_2d * patch_rgb[ch_idx]))
        y_c_val = float(y_clean_01[ch_idx, ry, cy])
        z_val = float(noise_01[ch_idx, ry, cy])
        y_n_val = float(y_noisy_01[ch_idx, ry, cy])
        calc_per_ch.append({
            "Kênh": ch_names[ch_idx],
            "Σ w·x (tính trực tiếp)": round(dot_val, 5),
            "Hx (từ toán tử SVD)": round(y_c_val, 5),
            "Nhiễu z (miền [0,1])": round(z_val, 5),
            "Phép đo y = Hx + z": round(y_n_val, 5),
            "Giá trị 8-bit [0..255]": int(round(np.clip(y_n_val, 0.0, 1.0) * 255)),
        })

    # Visual highlights
    zoom_orig = max(1, display_size // sz)
    orig_pil = tensor01_to_pil(meas.clean_01)
    orig_marked = highlight_box_on_pil(
        orig_pil, int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max()), zoom=zoom_orig
    )

    lr_pil = tensor01_to_pil(torch.from_numpy(np.clip(y_noisy_01, 0.0, 1.0)).unsqueeze(0))
    zoom_lr = max(1, display_size // y_dim)
    lr_marked = highlight_box_on_pil(lr_pil, ry, cy, ry, cy, zoom=zoom_lr, box_color=(16, 185, 129))

    patch_pil = Image.fromarray(
        (np.clip(patch_rgb.transpose(1, 2, 0), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    ).resize((200, 200), Image.NEAREST)

    kernel_pil = render_heatmap_pil(
        w_2d,
        out_size=200,
        diverging=diverging,
        annotate=(w_2d.shape[0] <= 8 and w_2d.shape[1] <= 8),
        title_top=f"Trọng số H ({w_2d.shape[0]}×{w_2d.shape[1]})",
    )

    return {
        "ry": ry,
        "cy": cy,
        "rows": rows,
        "cols": cols,
        "weights_2d": w_2d,
        "weight_note": weight_note,
        "calc_table": calc_per_ch,
        "orig_marked_pil": orig_marked,
        "lr_marked_pil": lr_marked,
        "patch_pil": patch_pil,
        "kernel_pil": kernel_pil,
    }


def inspect_deblur_operator(
    meas: SharedMeasurement,
    config: Any,
    r: int,
    c_pos: int,
    display_size: int = 256,
) -> Dict[str, Any]:
    """
    Section 5 (Deblurring):
    Displays actual 2D blur kernel heatmap + axis orientation, singular value spectrum &
    zeroed singular value count, and selected pixel neighborhood convolution breakdown.
    """
    sz = config.data.image_size
    r = max(0, min(sz - 1, int(r)))
    c_pos = max(0, min(sz - 1, int(c_pos)))
    kernel_2d = meas.op_meta["kernel_2d"]
    k_size = int(meas.op_meta["kernel_size"])
    half = k_size // 2

    if meas.task_id == "deblur_aniso":
        sh = meas.op_meta["sigma_horiz"]
        sv = meas.op_meta["sigma_vert"]
        title_top = f"Trục ngang → (σ_x={sh})"
        title_left = f"↓σ_y={sv}"
        H1 = meas.H_funcs.H_small1.detach().cpu().numpy()
        H2 = meas.H_funcs.H_small2.detach().cpu().numpy()
        sv_1d_df = pd.DataFrame({
            "Chỉ số": np.arange(sz),
            "SV gốc (dọc)": meas.H_funcs.raw_singulars_small1.detach().cpu().numpy(),
            "SV gốc (ngang)": meas.H_funcs.raw_singulars_small2.detach().cpu().numpy(),
            "Ngưỡng ZERO": np.full(sz, meas.op_meta["zero_threshold"]),
        })
    else:
        title_top = f"Kernel {k_size}×{k_size} (Ngang →)"
        title_left = "Dọc↓"
        H1 = meas.H_funcs.H_small.detach().cpu().numpy()
        H2 = H1
        sv_1d_df = pd.DataFrame({
            "Chỉ số": np.arange(sz),
            "SV gốc (1D)": meas.H_funcs.raw_singulars_small.detach().cpu().numpy(),
            "SV sau ngưỡng (1D)": meas.H_funcs.singulars_small.detach().cpu().numpy(),
            "Ngưỡng ZERO": np.full(sz, meas.op_meta["zero_threshold"]),
        })

    kernel_pil = render_heatmap_pil(
        kernel_2d,
        out_size=220,
        diverging=False,
        annotate=(k_size <= 9),
        title_top=title_top,
        title_left=title_left,
    )

    # Local neighborhood around (r, c_pos) in original image (with boundary pad indicator)
    clean_01_np = meas.clean_01.detach().cpu().squeeze(0).numpy()  # (3, H, W)
    # Exact [0, 1] linear blur using H_small1 @ X @ H_small2^T (exact pre-threshold) AND SVD H
    ones_m = torch.ones_like(meas.clean_01)
    y_clean_01 = (0.5 * (meas.y_clean + meas.H_funcs.H(ones_m))).detach().cpu().view(3, sz, sz).numpy()
    y_noisy_01 = (0.5 * (meas.y_0 + meas.H_funcs.H(ones_m))).detach().cpu().view(3, sz, sz).numpy()

    w_row = H1[r, :]
    w_col = H2[c_pos, :]
    rows_nz = np.where(np.abs(w_row) > 1e-7)[0]
    cols_nz = np.where(np.abs(w_col) > 1e-7)[0]
    eff_w = np.outer(w_row[rows_nz], w_col[cols_nz])

    calc_rows = []
    for ch_idx, ch_name in enumerate(["R", "G", "B"]):
        direct_val = float(np.sum(eff_w * clean_01_np[ch_idx][rows_nz[:, None], cols_nz[None, :]]))
        svd_val = float(y_clean_01[ch_idx, r, c_pos])
        meas_val = float(y_noisy_01[ch_idx, r, c_pos])
        calc_rows.append({
            "Kênh": ch_name,
            "Tích chập chính xác Hx": round(direct_val, 5),
            "Hx sau cắt ngưỡng SV": round(svd_val, 5),
            "Phép đo y = Hx + z": round(meas_val, 5),
        })

    # Visual patch of original neighborhood (k_size x k_size), showing zero-padded border in dark blue
    patch_vis = np.zeros((k_size, k_size, 3), dtype=np.uint8)
    oob_count = 0
    for dr in range(-half, half + 1):
        for dc in range(-half, half + 1):
            rr, cc = r + dr, c_pos + dc
            if 0 <= rr < sz and 0 <= cc < sz:
                patch_vis[dr + half, dc + half] = (clean_01_np[:, rr, cc] * 255.0).round().astype(np.uint8)
            else:
                oob_count += 1
                patch_vis[dr + half, dc + half] = np.array([30, 58, 138], dtype=np.uint8)  # dark blue = padded border

    zoom_orig = max(1, display_size // sz)
    orig_marked = highlight_box_on_pil(
        tensor01_to_pil(meas.clean_01),
        max(0, r - half),
        max(0, c_pos - half),
        min(sz - 1, r + half),
        min(sz - 1, c_pos + half),
        zoom=zoom_orig,
        center_rc=(r, c_pos),
    )
    blur_marked = highlight_box_on_pil(
        tensor01_to_pil(meas.display_degraded_01),
        r,
        c_pos,
        r,
        c_pos,
        zoom=zoom_orig,
        box_color=(16, 185, 129),
    )
    patch_pil = Image.fromarray(patch_vis, mode="RGB").resize((200, 200), Image.NEAREST)

    return {
        "kernel_pil": kernel_pil,
        "orig_marked_pil": orig_marked,
        "blur_marked_pil": blur_marked,
        "patch_pil": patch_pil,
        "sv_1d_df": sv_1d_df,
        "calc_table": calc_rows,
        "effective_weight_sum": float(eff_w.sum()),
        "oob_cells": oob_count,
        "boundary": meas.op_meta["boundary"],
        "zero_threshold": meas.op_meta["zero_threshold"],
        "num_zeroed_2d": meas.op_meta["num_zeroed_2d"],
        "total_2d": sz * sz,
    }


def inspect_inpainting_operator(
    meas: SharedMeasurement,
    show_overlay: bool = True,
    display_size: int = 256,
) -> Dict[str, Any]:
    """
    Section 5 (Inpainting):
    Binary mask visualization + toggleable missing-region overlay on the image.
    """
    mask_np = meas.op_meta["mask_np"]  # (H, W) 1=kept, 0=missing
    sz = mask_np.shape[0]
    orig_np = (meas.clean_01.detach().cpu().squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    deg_np = (meas.display_degraded_01.detach().cpu().squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)

    # Binary mask preview: white = kept, crimson = missing
    mask_rgb = np.zeros((sz, sz, 3), dtype=np.uint8)
    mask_rgb[mask_np == 1] = np.array([248, 250, 252], dtype=np.uint8)
    mask_rgb[mask_np == 0] = np.array([220, 38, 38], dtype=np.uint8)
    mask_pil = Image.fromarray(mask_rgb, mode="RGB").resize((display_size, display_size), Image.NEAREST)

    if show_overlay:
        overlay_np = orig_np.astype(np.float32).copy()
        tint = np.array([239.0, 68.0, 68.0], dtype=np.float32)
        miss = mask_np == 0
        overlay_np[miss] = 0.42 * overlay_np[miss] + 0.58 * tint
        view_pil = Image.fromarray(np.clip(overlay_np, 0, 255).round().astype(np.uint8)).resize(
            (display_size, display_size), Image.NEAREST
        )
    else:
        view_pil = Image.fromarray(deg_np, mode="RGB").resize((display_size, display_size), Image.NEAREST)

    return {
        "mask_pil": mask_pil,
        "view_pil": view_pil,
        "missing_ratio": meas.op_meta["missing_ratio_actual"],
        "missing_pixels": meas.op_meta["missing_pixels"],
        "total_pixels": meas.op_meta["total_pixels"],
        "mask_seed": meas.op_meta["mask_seed"],
        "mask_desc": meas.op_meta["mask_desc"],
    }


def inspect_colorization_pixel(
    meas: SharedMeasurement,
    config: Any,
    r: int,
    c_pos: int,
    display_size: int = 256,
) -> Dict[str, Any]:
    """
    Section 5 (Colorization):
    Shows how the 3 RGB values at pixel (r, c) combine via (0.3333, 0.3334, 0.3333)
    into a single grayscale measurement y, plus null-space color ambiguity examples.
    """
    sz = config.data.image_size
    r = max(0, min(sz - 1, int(r)))
    c_pos = max(0, min(sz - 1, int(c_pos)))
    w = meas.op_meta["weights"]  # [0.3333, 0.3334, 0.3333]

    orig_01 = meas.clean_01.detach().cpu().squeeze(0).numpy()  # (3, H, W)
    rgb = orig_01[:, r, c_pos]
    y_clean_01 = float((meas.y_clean.detach().cpu().view(sz, sz)[r, c_pos].item() + 1.0) / 2.0)
    y_noisy_01 = float((meas.y_0.detach().cpu().view(sz, sz)[r, c_pos].item() + 1.0) / 2.0)
    gray_calc = float(w[0] * rgb[0] + w[1] * rgb[1] + w[2] * rgb[2])

    zoom = max(1, display_size // sz)
    orig_marked = highlight_box_on_pil(tensor01_to_pil(meas.clean_01), r, c_pos, r, c_pos, zoom=zoom, center_rc=(r, c_pos))
    gray_marked = highlight_box_on_pil(
        tensor01_to_pil(meas.display_degraded_01), r, c_pos, r, c_pos, zoom=zoom, box_color=(16, 185, 129), center_rc=(r, c_pos)
    )

    # Construct 2 alternative RGB triplets with the exact same grayscale average (illustrating null-space!)
    alt1 = np.clip(np.array([gray_calc + 0.18, gray_calc - 0.09, gray_calc - 0.09]), 0.0, 1.0)
    alt2 = np.clip(np.array([gray_calc - 0.12, gray_calc + 0.04, gray_calc + 0.08]), 0.0, 1.0)

    return {
        "r": r,
        "c": c_pos,
        "rgb_01": rgb.tolist(),
        "rgb_255": [int(round(v * 255)) for v in rgb],
        "weights": [float(v) for v in w],
        "gray_calc_01": gray_calc,
        "gray_svd_01": y_clean_01,
        "gray_meas_01": y_noisy_01,
        "gray_255": int(round(np.clip(y_noisy_01, 0.0, 1.0) * 255)),
        "orig_marked_pil": orig_marked,
        "gray_marked_pil": gray_marked,
        "alt_colors_255": [[int(round(v * 255)) for v in alt1], [int(round(v * 255)) for v in alt2]],
    }


def inspect_denoising_operator(
    meas: SharedMeasurement,
    config: Any,
    display_size: int = 256,
) -> Dict[str, Any]:
    """
    Section 5 (Denoising):
    Side-by-side Hx = x, noise z (centered visualization + stats), and measurement y = x + z.
    """
    c = config.data.channels
    sz = config.data.image_size
    hx_pil = tensor01_to_pil(meas.clean_01).resize((display_size, display_size), Image.NEAREST)
    y_pil = tensor01_to_pil(meas.display_degraded_01).resize((display_size, display_size), Image.NEAREST)

    z_01 = (meas.noise_vec_m11.detach().cpu().view(c, sz, sz) / 2.0).numpy()
    scale = max(meas.sigma_y_01 * 2.5, 0.15)
    z_vis = np.clip(0.5 + z_01 / (2.0 * scale), 0.0, 1.0)
    z_pil = Image.fromarray((z_vis.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)).resize(
        (display_size, display_size), Image.NEAREST
    )

    sig_power = float(meas.clean_01.detach().cpu().pow(2).mean().item())
    noise_power = float(np.mean(z_01 ** 2))
    snr_db = 100.0 if noise_power <= 1e-12 else 10.0 * math.log10(sig_power / noise_power)

    return {
        "hx_pil": hx_pil,
        "z_pil": z_pil,
        "y_pil": y_pil,
        "z_mean_01": float(np.mean(z_01)),
        "z_std_01": float(np.std(z_01)),
        "z_std_m11": meas.empirical_noise_std_m11,
        "sigma_y_01": meas.sigma_y_01,
        "sigma_0_m11": meas.sigma_0_m11,
        "snr_db": snr_db,
    }


def inspect_cs_operator(
    meas: SharedMeasurement,
    config: Any,
    display_size: int = 256,
) -> Dict[str, Any]:
    """
    Section 5 (Compressive Sensing — WalshHadamardCS):
    Displays kept coefficient count, compression ratio, 2D coefficient selection diagram,
    and FWHT magnitude spectrum using ONLY existing FWHT/H_pinv multiplications (no dense matrix!).
    """
    sz = config.data.image_size
    keep_k = int(meas.op_meta["keep_count_per_ch"])
    perm = meas.op_meta["perm_cpu"]  # (H*W,)

    # 2D coefficient selection diagram (1 = kept, 0 = dropped)
    sel_flat = np.zeros(sz * sz, dtype=np.float32)
    sel_flat[perm[:keep_k]] = 1.0
    sel_2d = sel_flat.reshape(sz, sz)
    sel_rgb = np.zeros((sz, sz, 3), dtype=np.uint8)
    sel_rgb[sel_2d > 0.5] = np.array([79, 70, 229], dtype=np.uint8)   # Indigo = kept
    sel_rgb[sel_2d <= 0.5] = np.array([226, 232, 240], dtype=np.uint8)  # Light slate = dropped
    sel_pil = Image.fromarray(sel_rgb, mode="RGB").resize((display_size, display_size), Image.NEAREST)

    # Full FWHT spectrum (via H_funcs.fwht — O(n log n), zero dense matrix)
    with torch.no_grad():
        fwht_full = meas.H_funcs.fwht(meas.clean_m11).detach().cpu().squeeze(0).numpy()  # (3, H*W)
    mag_full = np.log1p(np.abs(fwht_full).mean(axis=0)).reshape(sz, sz)
    mag_kept = mag_full * sel_2d
    spec_full_pil = render_heatmap_pil(mag_full, out_size=display_size, title_top="Phổ FWHT đầy đủ log(1+|c|)")
    spec_kept_pil = render_heatmap_pil(mag_kept, out_size=display_size, title_top=f"Hệ số được giữ ({keep_k}/{sz*sz})")
    pinv_pil = tensor01_to_pil(meas.display_degraded_01).resize((display_size, display_size), Image.NEAREST)

    return {
        "sel_pil": sel_pil,
        "spec_full_pil": spec_full_pil,
        "spec_kept_pil": spec_kept_pil,
        "pinv_pil": pinv_pil,
        "keep_count_per_ch": keep_k,
        "total_per_ch": sz * sz,
        "keep_count_total": meas.op_meta["keep_count_total"],
        "total_dim": meas.op_meta["total_dim"],
        "keep_ratio_actual": meas.op_meta["keep_ratio_actual"],
        "compression_factor": meas.op_meta["compression_factor"],
        "perm_seed": meas.op_meta["perm_seed"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. REPORT DATAFRAMES, COMPARISON FIGURE PNG, CSV / JSON / ZIP EXPORTERS
# ─────────────────────────────────────────────────────────────────────────────

def build_per_image_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Preserves provenance labels (Paper · Bảng / Paper · Hình / (*)) and full run metadata."""
    cols = [
        "image_name",
        "task_id",
        "task_name",
        "H_config",
        "method_id",
        "method_display",
        "source_label",
        "actual_condition",
        "sigma_y_01",
        "sigma_0_m11",
        "empirical_noise_std_01",
        "measurement_seed",
        "sampler_seed",
        "checkpoint",
        "device",
        "nfes",
        "runtime_sec",
        "sec_per_nfe",
        "psnr",
        "ssim",
        "missing_psnr_ext",
        "missing_mse_ext",
        "missing_mae_ext",
        "paper_ref_table",
        "paper_ref_psnr",
        "paper_ref_ssim",
        "paper_ref_kid",
        "paper_ref_fid",
        "paper_ref_nfes",
        "paper_ref_note",
    ]
    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(records)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    return df[cols]


def build_task_summary_dataframe(
    records: List[Dict[str, Any]],
    dist_metrics_by_display: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """
    Aggregates metrics per method (preserving source_label, exact paper ref columns,
    s/it from Appendix G, and optional torch-fidelity KID x 10^3 / FID).
    """
    if not records:
        return pd.DataFrame()
    df = build_per_image_dataframe(records)
    dist_map = dist_metrics_by_display or {}
    has_dist_kid = any(v.get("kid_x1e3") is not None for v in dist_map.values())
    has_dist_fid = any(v.get("fid") is not None for v in dist_map.values())
    rows = []
    # Preserve insertion order of methods
    seen_order = list(dict.fromkeys(df["method_display"].tolist()))
    for m_disp in seen_order:
        sub = df[df["method_display"] == m_disp]
        first = sub.iloc[0]
        n = len(sub)
        psnr_vals = sub["psnr"].dropna().astype(float)
        ssim_vals = sub["ssim"].dropna().astype(float)
        nfes_mean = float(sub["nfes"].mean())
        rt_mean = float(sub["runtime_sec"].mean())
        s_per_it = round(rt_mean / nfes_mean, 4) if nfes_mean > 0 else None
        dm = dist_map.get(m_disp, {})
        row: Dict[str, Any] = {
            "Phương pháp": m_disp,
            "Nguồn thí nghiệm": first["source_label"],
            "Điều kiện chạy thực tế": first["actual_condition"],
            "Số ảnh": n,
            "PSNR TB (dB)": round(float(psnr_vals.mean()), 2) if len(psnr_vals) else None,
            "PSNR ±": round(float(psnr_vals.std(ddof=0)), 2) if len(psnr_vals) > 1 else 0.0,
            "SSIM TB": round(float(ssim_vals.mean()), 4) if len(ssim_vals) else None,
            "SSIM ±": round(float(ssim_vals.std(ddof=0)), 4) if len(ssim_vals) > 1 else 0.0,
        }
        if has_dist_kid or dm:
            row["KID (×10³)"] = dm.get("kid_x1e3")
            if dm.get("kid_std_x1e3") is not None:
                row["KID ±"] = dm.get("kid_std_x1e3")
        if has_dist_fid:
            row["FID"] = dm.get("fid")
        row["NFEs TB"] = int(round(nfes_mean))
        row["Thời gian TB (s)"] = round(rt_mean, 3)
        row["Tốc độ (s/it)"] = s_per_it
        if sub["missing_psnr_ext"].notna().any():
            row["PSNR vùng mất (*) (dB)"] = round(float(sub["missing_psnr_ext"].dropna().mean()), 2)
            row["MSE vùng mất (*)"] = round(float(sub["missing_mse_ext"].dropna().mean()), 5)
        row["Mốc Paper (Bảng)"] = str(first["paper_ref_table"]) if pd.notna(first["paper_ref_table"]) else "—"
        row["Paper PSNR"] = f"{float(first['paper_ref_psnr']):.2f}" if pd.notna(first["paper_ref_psnr"]) else "—"
        row["Paper SSIM"] = f"{float(first['paper_ref_ssim']):.2f}" if pd.notna(first["paper_ref_ssim"]) else "—"
        row["Paper KID"] = f"{float(first['paper_ref_kid']):.2f}" if pd.notna(first["paper_ref_kid"]) else "—"
        row["Paper FID"] = f"{float(first['paper_ref_fid']):.2f}" if pd.notna(first["paper_ref_fid"]) else "—"
        row["Paper NFEs"] = str(int(first["paper_ref_nfes"])) if pd.notna(first["paper_ref_nfes"]) else "—"
        note_parts = []
        if pd.notna(first["paper_ref_note"]) and str(first["paper_ref_note"]).strip():
            note_parts.append(str(first["paper_ref_note"]).strip())
        if dm.get("note"):
            note_parts.append(str(dm["note"]))
        row["Ghi chú đối chiếu"] = " | ".join(note_parts)
        rows.append(row)
    return pd.DataFrame(rows)


def build_comparison_figure_png(
    image_rows: List[Dict[str, Any]],
    title: str,
    subtitle: str,
    cell_size: int = 160,
) -> bytes:
    """
    Renders a crisp, publication-ready comparison grid PNG:
    Each item in `image_rows` has:
      - image_name: str
      - orig_pil: PIL.Image (optional in direct mode)
      - deg_pil: PIL.Image
      - method_entries: List[dict(name, source_label, pil, psnr, ssim, nfes)]
    """
    if not image_rows:
        img = Image.new("RGB", (600, 120), (255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    has_orig = any(r.get("orig_pil") is not None for r in image_rows)
    n_methods = len(image_rows[0]["method_entries"])
    n_cols = (1 if has_orig else 0) + 1 + n_methods
    n_rows = len(image_rows)

    pad = 14
    header_h = 66
    col_hdr_h = 46
    row_caption_h = 42
    row_h = cell_size + row_caption_h + pad

    total_w = pad + n_cols * (cell_size + pad)
    total_h = header_h + col_hdr_h + n_rows * row_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font_title = _get_unicode_font(14)
    font = _get_unicode_font(11)

    # Header banner
    draw.rectangle([0, 0, total_w, header_h], fill=(15, 23, 42))
    draw.text((pad, 12), title[:140], fill=(255, 255, 255), font=font_title)
    draw.text((pad, 36), subtitle[:160], fill=(148, 163, 184), font=font)

    # Column headers
    col_titles: List[Tuple[str, str]] = []
    if has_orig:
        col_titles.append(("Ảnh gốc (GT)", "Tham chiếu"))
    col_titles.append(("Phép đo y (Degraded)", "Đầu vào chung"))
    for me in image_rows[0]["method_entries"]:
        col_titles.append((str(me["name"]), str(me["source_label"])))

    for ci, (t1, t2) in enumerate(col_titles):
        cx = pad + ci * (cell_size + pad)
        cy = header_h + 6
        draw.rectangle([cx, cy, cx + cell_size, cy + col_hdr_h - 6], fill=(255, 255, 255), outline=(226, 232, 240))
        draw.text((cx + 6, cy + 6), t1[:24], fill=(15, 23, 42), font=font)
        badge_col = (29, 78, 216) if "Bảng" in t2 else ((4, 120, 87) if "Hình" in t2 else (180, 83, 9))
        draw.text((cx + 6, cy + 22), t2[:24], fill=badge_col, font=font)

    # Rows
    for ri, row in enumerate(image_rows):
        ry = header_h + col_hdr_h + ri * row_h
        col_cursor = 0

        if has_orig:
            cx = pad + col_cursor * (cell_size + pad)
            if row.get("orig_pil") is not None:
                canvas.paste(row["orig_pil"].resize((cell_size, cell_size), Image.NEAREST), (cx, ry))
            draw.rectangle([cx, ry, cx + cell_size, ry + cell_size], outline=(203, 213, 225))
            draw.text((cx + 4, ry + cell_size + 5), f"{row['image_name'][:22]}", fill=(51, 65, 85), font=font)
            col_cursor += 1

        # Degraded
        cx = pad + col_cursor * (cell_size + pad)
        canvas.paste(row["deg_pil"].resize((cell_size, cell_size), Image.NEAREST), (cx, ry))
        draw.rectangle([cx, ry, cx + cell_size, ry + cell_size], outline=(203, 213, 225))
        draw.text((cx + 4, ry + cell_size + 5), "Shared y_0", fill=(100, 116, 139), font=font)
        col_cursor += 1

        # Methods
        for me in row["method_entries"]:
            cx = pad + col_cursor * (cell_size + pad)
            canvas.paste(me["pil"].resize((cell_size, cell_size), Image.NEAREST), (cx, ry))
            draw.rectangle([cx, ry, cx + cell_size, ry + cell_size], outline=(203, 213, 225))
            psnr_str = f"{me['psnr']:.2f}dB" if me.get("psnr") is not None else "N/A"
            ssim_str = f"{me['ssim']:.3f}" if me.get("ssim") is not None else "N/A"
            draw.text((cx + 4, ry + cell_size + 4), f"PSNR {psnr_str} | SSIM {ssim_str}", fill=(15, 23, 42), font=font)
            draw.text((cx + 4, ry + cell_size + 20), f"NFEs: {me['nfes']} | {me['runtime']:.2f}s", fill=(100, 116, 139), font=font)
            col_cursor += 1

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def build_diversity_figure_png(
    orig_pil: Optional[Image.Image],
    deg_pil: Image.Image,
    sample_entries: List[Dict[str, Any]],
    mean_pil: Image.Image,
    std_pil: Image.Image,
    title: str,
    subtitle: str,
    cell_size: int = 148,
) -> bytes:
    """
    Renders a Figure 9-style posterior diversity strip PNG:
    [Orig x (if sim)] | [Shared y] | [Sample 1 .. K] | [Mean] | [Std x 4]
    """
    items: List[Tuple[str, Image.Image, str]] = []
    if orig_pil is not None:
        items.append(("Ảnh gốc x", orig_pil, "Ground Truth"))
    items.append(("Phép đo y", deg_pil, "Đầu vào chung"))
    for idx, se in enumerate(sample_entries):
        psnr_s = f"{se['psnr']:.2f}dB" if se.get("psnr") is not None else ""
        items.append((f"Mẫu #{idx + 1} (s={se['seed']})", se["pil"], psnr_s))
    items.append((f"Mean ({len(sample_entries)} mẫu)", mean_pil, "Trung bình hậu nghiệm"))
    items.append(("Std × 4", std_pil, "Độ bất định (×4)"))

    pad = 12
    header_h = 62
    cap_h = 34
    n_cols = len(items)
    total_w = pad + n_cols * (cell_size + pad)
    total_h = header_h + cell_size + cap_h + 2 * pad

    canvas = Image.new("RGB", (total_w, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font_title = _get_unicode_font(14)
    font = _get_unicode_font(11)

    draw.rectangle([0, 0, total_w, header_h], fill=(15, 23, 42))
    draw.text((pad, 10), title[:140], fill=(255, 255, 255), font=font_title)
    draw.text((pad, 34), subtitle[:160], fill=(148, 163, 184), font=font)

    ry = header_h + pad
    for ci, (lbl, pil_im, sub_lbl) in enumerate(items):
        cx = pad + ci * (cell_size + pad)
        canvas.paste(pil_im.resize((cell_size, cell_size), Image.NEAREST), (cx, ry))
        draw.rectangle([cx, ry, cx + cell_size, ry + cell_size], outline=(203, 213, 225))
        draw.text((cx + 3, ry + cell_size + 4), lbl[:22], fill=(15, 23, 42), font=font)
        if sub_lbl:
            draw.text((cx + 3, ry + cell_size + 19), sub_lbl[:22], fill=(100, 116, 139), font=font)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def build_report_zip_bytes(
    per_image_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    config_payload: Dict[str, Any],
    comparison_png: bytes,
    image_rows: List[Dict[str, Any]],
) -> bytes:
    """Packages all report artifacts (CSVs, JSON, comparison PNG, individual images) into a ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("per_image_metrics.csv", per_image_df.to_csv(index=False).encode("utf-8-sig"))
        zf.writestr("task_summary.csv", summary_df.to_csv(index=False).encode("utf-8-sig"))
        zf.writestr(
            "experiment_config.json",
            json.dumps(config_payload, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
        )
        zf.writestr("comparison_figure.png", comparison_png)
        for row in image_rows:
            stem = str(row["image_name"]).rsplit(".", 1)[0]
            if row.get("orig_pil") is not None:
                b = io.BytesIO()
                row["orig_pil"].save(b, format="PNG")
                zf.writestr(f"images/{stem}_orig.png", b.getvalue())
            b = io.BytesIO()
            row["deg_pil"].save(b, format="PNG")
            zf.writestr(f"images/{stem}_degraded_y0.png", b.getvalue())
            for me in row["method_entries"]:
                safe_m = str(me["method_id"]).replace("/", "_")
                seed_tag = f"_s{me['seed']}" if me.get("seed") is not None else ""
                b = io.BytesIO()
                me["pil"].save(b, format="PNG")
                zf.writestr(f"images/{stem}_{safe_m}{seed_tag}.png", b.getvalue())
    return buf.getvalue()
