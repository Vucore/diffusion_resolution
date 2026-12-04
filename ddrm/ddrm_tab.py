"""
ddrm_tab.py
-----------
Clean, card-based UI for Tab 1 ("🧪 Thực nghiệm DDRM"):
- Compact actual-condition & preset bar + 1-line provenance legend right beside selector.
- Balanced 2-card setup: (1) Task & H operator with LaTeX + concise (...) hints,
  (2) Input data, seeds & live side-by-side x -> y preview.
- Clean method compatibility matrix separating runnable vs unavailable methods clearly.
- Bottom 2-tab workspace: (A) Results, Before/After slider & Report Exports,
  (B) Interactive task-specific H operator analyzer.
"""

from __future__ import annotations

import base64
import datetime
import io
import json
import os
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image

from experiment_methods import (
    MIN_IMAGES_FOR_FID,
    MIN_IMAGES_FOR_KID,
    RECOMMENDED_IMAGES_FOR_FID,
    _save_tensor01_png,
    compute_distribution_metrics_from_dirs,
    compute_inpainting_missing_metrics,
    compute_psnr,
    compute_ssim,
    load_openai_diffusion_and_classifier,
    run_baseline,
    run_ddrm,
    run_ddrm_batch,
    run_dgp,
    run_h_pinv,
    run_ilvr,
    run_ilvr_batch,
    run_mmse_1step,
    run_mmse_1step_batch,
    run_red_sd,
    run_red_sd_batch,
    run_snips,
    run_snips_batch,
)
from experiment_spec import (
    EXPERIMENT_PRESETS,
    LABEL_EXT,
    METHOD_CATALOG,
    PAPER_TABLE3_ABLATION,
    PROVENANCE_LEGEND,
    STATUS_MISSING_CKPT,
    STATUS_RUNNABLE,
    STATUS_UNSUPPORTED_OP,
    TASK_CATALOG,
    RuntimeContext,
    SharedMeasurement,
    build_task_operator,
    create_shared_measurement,
    evaluate_combination,
    get_ordered_methods_for_task,
    get_task_provenance,
)
from h_visualizer import (
    build_comparison_figure_png,
    build_diversity_figure_png,
    build_per_image_dataframe,
    build_report_zip_bytes,
    build_task_summary_dataframe,
    inspect_colorization_pixel,
    inspect_cs_operator,
    inspect_deblur_operator,
    inspect_denoising_operator,
    inspect_inpainting_operator,
    inspect_sr_pixel,
    tensor01_to_pil,
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))


# ─────────────────────────────────────────────────────────────────────────────
# 1. NATIVE BIDIRECTIONAL INTERACTIVE COMPONENTS (Streamlit v2)
# ─────────────────────────────────────────────────────────────────────────────

_PIXEL_PICKER_CSS = """
.pp-wrap {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
    user-select: none;
}
.pp-canvas {
    border: 2px solid #CBD5E1;
    border-radius: 10px;
    cursor: crosshair;
    image-rendering: pixelated;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    touch-action: none;
}
.pp-hint {
    font-size: 12px;
    color: #475569;
    font-weight: 600;
}
"""

_PIXEL_PICKER_JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    parentElement.innerHTML = '';

    const wrap = document.createElement('div');
    wrap.className = 'pp-wrap';

    const canvas = document.createElement('canvas');
    canvas.className = 'pp-canvas';
    const dispSize = data.display_size || 224;
    const gridN = data.grid_n || 16;
    canvas.width = dispSize;
    canvas.height = dispSize;
    canvas.style.width = dispSize + 'px';
    canvas.style.height = dispSize + 'px';

    const hint = document.createElement('div');
    hint.className = 'pp-hint';
    hint.textContent = data.hint || ('Bấm chọn pixel (' + data.sel_r + ', ' + data.sel_c + ')');

    wrap.appendChild(canvas);
    wrap.appendChild(hint);
    parentElement.appendChild(wrap);

    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = false;

    const img = new Image();
    img.onload = () => {
        ctx.imageSmoothingEnabled = false;
        ctx.clearRect(0, 0, dispSize, dispSize);
        ctx.drawImage(img, 0, 0, dispSize, dispSize);
        const cell = dispSize / gridN;
        const x = data.sel_c * cell;
        const y = data.sel_r * cell;
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = Math.max(2, Math.min(4, cell / 4));
        ctx.strokeRect(x + 1, y + 1, Math.max(2, cell - 2), Math.max(2, cell - 2));
        ctx.strokeStyle = '#FACC15';
        ctx.lineWidth = 1.5;
        const cx = x + cell / 2;
        const cy = y + cell / 2;
        ctx.beginPath();
        ctx.moveTo(cx - 6, cy); ctx.lineTo(cx + 6, cy);
        ctx.moveTo(cx, cy - 6); ctx.lineTo(cx, cy + 6);
        ctx.stroke();
    };
    img.src = 'data:image/png;base64,' + data.img_b64;

    canvas.addEventListener('pointerdown', (e) => {
        const rect = canvas.getBoundingClientRect();
        const px = Math.max(0, Math.min(rect.width - 0.01, e.clientX - rect.left));
        const py = Math.max(0, Math.min(rect.height - 0.01, e.clientY - rect.top));
        const c = Math.min(gridN - 1, Math.max(0, Math.floor((px / rect.width) * gridN)));
        const r = Math.min(gridN - 1, Math.max(0, Math.floor((py / rect.height) * gridN)));
        setTriggerValue('picked', { r: r, c: c, ts: Date.now() });
    });
}
"""

_MASK_PAINTER_CSS = """
.mp-wrap {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    gap: 8px;
    user-select: none;
}
.mp-toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
}
.mp-btn {
    padding: 5px 10px;
    border-radius: 8px;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    color: #1E293B;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
}
.mp-btn.active {
    background: #4F46E5;
    color: #FFFFFF;
    border-color: #4F46E5;
}
.mp-btn.apply {
    background: #059669;
    color: #FFFFFF;
    border-color: #059669;
}
.mp-canvas {
    border: 2px solid #94A3B8;
    border-radius: 10px;
    cursor: crosshair;
    image-rendering: pixelated;
    touch-action: none;
}
.mp-info {
    font-size: 12px;
    color: #475569;
}
"""

_MASK_PAINTER_JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    parentElement.innerHTML = '';

    const gridN = data.grid_n || 64;
    const dispSize = data.display_size || 224;
    const mask = new Uint8Array(data.init_mask && data.init_mask.length === gridN * gridN ? data.init_mask : new Array(gridN * gridN).fill(1));

    let mode = 'erase';
    let brushR = 3;
    let drawing = false;

    const wrap = document.createElement('div');
    wrap.className = 'mp-wrap';

    const bar = document.createElement('div');
    bar.className = 'mp-toolbar';

    const btnErase = document.createElement('button');
    btnErase.className = 'mp-btn active';
    btnErase.textContent = '🖌️ Tô vùng mất';

    const btnKeep = document.createElement('button');
    btnKeep.className = 'mp-btn';
    btnKeep.textContent = '🧽 Giữ lại';

    const btnClear = document.createElement('button');
    btnClear.className = 'mp-btn';
    btnClear.textContent = '♻️ Xóa hết';

    const sizeLbl = document.createElement('span');
    sizeLbl.className = 'mp-info';
    sizeLbl.textContent = 'Bút: 3px';

    const sizeRange = document.createElement('input');
    sizeRange.type = 'range';
    sizeRange.min = '1';
    sizeRange.max = '10';
    sizeRange.value = '3';
    sizeRange.style.width = '70px';

    const btnApply = document.createElement('button');
    btnApply.className = 'mp-btn apply';
    btnApply.textContent = '✅ Áp dụng';

    bar.append(btnErase, btnKeep, sizeLbl, sizeRange, btnClear, btnApply);

    const canvas = document.createElement('canvas');
    canvas.className = 'mp-canvas';
    canvas.width = dispSize;
    canvas.height = dispSize;
    canvas.style.width = dispSize + 'px';
    canvas.style.height = dispSize + 'px';

    const info = document.createElement('div');
    info.className = 'mp-info';

    wrap.append(bar, canvas, info);
    parentElement.appendChild(wrap);

    const ctx = canvas.getContext('2d');
    const bgImg = new Image();

    function render() {
        ctx.imageSmoothingEnabled = false;
        ctx.clearRect(0, 0, dispSize, dispSize);
        if (bgImg.complete && bgImg.naturalWidth > 0) {
            ctx.drawImage(bgImg, 0, 0, dispSize, dispSize);
        }
        const cell = dispSize / gridN;
        let miss = 0;
        ctx.fillStyle = 'rgba(239, 68, 68, 0.58)';
        for (let r = 0; r < gridN; r++) {
            for (let c = 0; c < gridN; c++) {
                if (mask[r * gridN + c] === 0) {
                    miss++;
                    ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
                }
            }
        }
        const pct = ((miss / (gridN * gridN)) * 100).toFixed(1);
        info.textContent = 'Vùng che: ' + miss + '/' + (gridN * gridN) + ' px (' + pct + '%). Vẽ xong bấm "Áp dụng".';
    }

    bgImg.onload = render;
    bgImg.src = 'data:image/png;base64,' + data.img_b64;

    function paintAt(e) {
        const rect = canvas.getBoundingClientRect();
        const px = Math.max(0, Math.min(rect.width - 0.01, e.clientX - rect.left));
        const py = Math.max(0, Math.min(rect.height - 0.01, e.clientY - rect.top));
        const cc = Math.floor((px / rect.width) * gridN);
        const cr = Math.floor((py / rect.height) * gridN);
        const val = mode === 'erase' ? 0 : 1;
        const r2 = brushR * brushR;
        for (let r = Math.max(0, cr - brushR); r <= Math.min(gridN - 1, cr + brushR); r++) {
            for (let c = Math.max(0, cc - brushR); c <= Math.min(gridN - 1, cc + brushR); c++) {
                if ((r - cr) * (r - cr) + (c - cc) * (c - cc) <= r2) {
                    mask[r * gridN + c] = val;
                }
            }
        }
        render();
    }

    canvas.addEventListener('pointerdown', (e) => {
        canvas.setPointerCapture(e.pointerId);
        drawing = true;
        paintAt(e);
    });
    canvas.addEventListener('pointermove', (e) => { if (drawing) paintAt(e); });
    canvas.addEventListener('pointerup', () => { drawing = false; });
    canvas.addEventListener('pointercancel', () => { drawing = false; });

    btnErase.onclick = () => { mode = 'erase'; btnErase.classList.add('active'); btnKeep.classList.remove('active'); };
    btnKeep.onclick = () => { mode = 'restore'; btnKeep.classList.add('active'); btnErase.classList.remove('active'); };
    sizeRange.oninput = () => { brushR = parseInt(sizeRange.value, 10); sizeLbl.textContent = 'Bút: ' + brushR + 'px'; };
    btnClear.onclick = () => { mask.fill(1); render(); };
    btnApply.onclick = () => {
        setTriggerValue('drawn_mask', { flat: Array.from(mask), ts: Date.now() });
    };
}
"""

_PIXEL_PICKER_COMPONENT = None
_MASK_PAINTER_COMPONENT = None


def _get_pixel_picker():
    global _PIXEL_PICKER_COMPONENT
    if _PIXEL_PICKER_COMPONENT is None and hasattr(st.components, "v2"):
        _PIXEL_PICKER_COMPONENT = st.components.v2.component(
            "ddrm_pixel_picker_v1",
            css=_PIXEL_PICKER_CSS,
            js=_PIXEL_PICKER_JS,
        )
    return _PIXEL_PICKER_COMPONENT


def _get_mask_painter():
    global _MASK_PAINTER_COMPONENT
    if _MASK_PAINTER_COMPONENT is None and hasattr(st.components, "v2"):
        _MASK_PAINTER_COMPONENT = st.components.v2.component(
            "ddrm_mask_painter_v1",
            css=_MASK_PAINTER_CSS,
            js=_MASK_PAINTER_JS,
        )
    return _MASK_PAINTER_COMPONENT


def _pil_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ─────────────────────────────────────────────────────────────────────────────
# 2. CACHED MODEL LOADERS FOR OPTIONAL DDRM-CC
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_cc_model_cached(
    image_size: int,
    cc_ckpt_path: str,
    classifier_ckpt_path: str,
    classifier_scale: float,
    device_str: str,
):
    return load_openai_diffusion_and_classifier(
        image_size=int(image_size),
        diffusion_ckpt_path=cc_ckpt_path,
        device=torch.device(device_str),
        class_cond=True,
        classifier_ckpt_path=classifier_ckpt_path or None,
        classifier_scale=float(classifier_scale),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 3. COMPACT BADGE & LEGEND HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _badge_html(label: str, kind: Optional[str] = None) -> str:
    if kind is None:
        if "Bảng" in label:
            kind = "paper_table"
        elif "Hình" in label:
            kind = "paper_figure"
        else:
            kind = "group_extension"
    styles = {
        "paper_table": ("#1D4ED8", "#EFF6FF", "#BFDBFE"),
        "paper_figure": ("#047857", "#ECFDF5", "#A7F3D0"),
        "group_extension": ("#B45309", "#FFFBEB", "#FDE68A"),
    }
    fg, bg, bd = styles.get(kind, ("#334155", "#F1F5F9", "#CBD5E1"))
    return (
        f'<span style="display:inline-flex;align-items:center;padding:2px 8px;'
        f'border-radius:999px;font-size:11.5px;font-weight:700;'
        f'color:{fg};background:{bg};border:1px solid {bd};white-space:nowrap;">{label}</span>'
    )


def _status_badge_html(status: str) -> str:
    if status == STATUS_RUNNABLE:
        return (
            '<span style="display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;'
            'font-size:11px;font-weight:700;color:#047857;background:#ECFDF5;border:1px solid #A7F3D0;white-space:nowrap;">'
            '● Chạy được</span>'
        )
    if status == STATUS_MISSING_CKPT:
        return (
            '<span style="display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;'
            'font-size:11px;font-weight:700;color:#B45309;background:#FFFBEB;border:1px solid #FDE68A;white-space:nowrap;">'
            '▲ Thiếu checkpoint</span>'
        )
    return (
        '<span style="display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;'
        'font-size:11px;font-weight:700;color:#64748B;background:#F1F5F9;border:1px solid #CBD5E1;white-space:nowrap;">'
        '✕ Chưa tích hợp cho toán tử này</span>'
    )


def _render_legend_popover():
    """Compact clickable provenance legend right beside the task selector (zero visual clutter)."""
    with st.popover("ℹ️ Nguồn", width="stretch"):
        st.markdown("**Chú giải nhãn nguồn thí nghiệm**")
        st.markdown(
            f"""
            <div style="display:flex;flex-direction:column;gap:7px;font-size:12.5px;color:#334155;margin:4px 0 8px 0;">
                <div>{_badge_html("Paper · Bảng …", "paper_table")} &nbsp;Có mốc PSNR/SSIM gốc (chỉ hiện khi khớp đúng bảng, toán tử, nhiễu và phương pháp).</div>
                <div>{_badge_html("Paper · Hình …", "paper_figure")} &nbsp;Chỉ có hình minh họa định tính trong paper; PSNR/SSIM do nhóm tự đo.</div>
                <div>{_badge_html("(*) Mở rộng của nhóm", "group_extension")} &nbsp;Tác vụ, mặt nạ, tham số hoặc tổ hợp nhóm tự mở rộng thêm.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(r"Quy ước cường độ: ảnh $[0, 1] \leftrightarrow$ mô hình $[-1, 1]$ ($\sigma_0 = 2\sigma_y$).")


def _infer_inp_mask_from_degraded(input_tensor: torch.Tensor) -> Optional[np.ndarray]:
    is_black = input_tensor.squeeze(0).max(dim=0).values < (2.0 / 255.0)
    missing_ratio = float(is_black.float().mean().item())
    if 0.05 <= missing_ratio <= 0.85:
        return (~is_black).to(torch.uint8).cpu().numpy()
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 4. SIDEBAR CHECKPOINT & CONTEXT BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar_experiment_checkpoints(
    default_ckpt_path: str,
    config: Any,
    device_choice: str,
    diffusion_ready: bool,
    diffusion_error: str = "",
) -> Tuple[RuntimeContext, Dict[str, Any]]:
    """Optional DDRM-CC & DGP checkpoint inputs in Sidebar with concise (...) explanations."""
    with st.sidebar:
        with st.expander("🎯 DDRM-CC (chỉ ImageNet có nhãn lớp)", expanded=False):
            st.caption("Không áp dụng cho khuôn mặt vô điều kiện 64×64 (FFHQ/CelebA không có nhãn lớp ImageNet).")
            cc_ckpt = st.text_input(
                "Model CC (.pt)",
                value="",
                key="exp_cc_ckpt_path",
                help="Checkpoint guided-diffusion có điều kiện lớp (vd: 256x256_diffusion.pt).",
            )
            cc_cls_ckpt = st.text_input(
                "Classifier (.pt, tùy chọn)",
                value="",
                key="exp_cc_cls_path",
                help="Bộ phân loại dẫn hướng gradient (vd: 256x256_classifier.pt).",
            )
            cc_img_size = st.selectbox(
                "Cỡ ảnh (khớp checkpoint)",
                [256, 512, 64, 128],
                index=0,
                key="exp_cc_img_size",
            )
            cc_class_label = st.number_input(
                "Nhãn lớp (0–999)",
                min_value=0,
                max_value=999,
                value=207,
                step=1,
                key="exp_cc_class_id",
                help="ID lớp ImageNet muốn dẫn hướng phục hồi.",
            )
            cc_scale = st.number_input(
                "Độ mạnh lớp (tăng → bám lớp hơn)",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.25,
                key="exp_cc_scale",
                help="Tăng lên ảnh bám sát nhãn lớp hơn nhưng dễ kém tự nhiên.",
            )

        with st.expander("🧬 DGP · GAN (đang tạm khóa)", expanded=False):
            st.caption(
                "DGP chuẩn (Pan et al., ECCV 2020) yêu cầu checkpoint GAN 64×64 gồm đủ cả Generator G và "
                "Discriminator D (để tính Discriminator feature matching loss + mở khóa từng tầng). "
                "Đang tạm khóa để tránh dùng bản MSE-only gây sai lệch so với paper."
            )
            gan_ckpt = ""
            gan_arch = "dcgan64"
            gan_img_size = 64
            gan_class_id = 207

    cc_ready = False
    cc_reason = "Cần ckpt có điều kiện lớp + nhãn (cài ở Sidebar)"
    if cc_ckpt.strip():
        if not os.path.isfile(cc_ckpt.strip()):
            cc_reason = f"Không thấy file: {os.path.basename(cc_ckpt.strip())}"
        else:
            cc_ready = True
            cc_reason = "Sẵn sàng"

    gan_ready = False
    gan_reason = "Cần checkpoint GAN tương thích"
    if gan_ckpt.strip():
        if not os.path.isfile(gan_ckpt.strip()):
            gan_reason = "Cần checkpoint GAN tương thích (không thấy file)"
        else:
            gan_ready = True
            gan_reason = f"GAN {gan_arch}"

    image_size = int(config.data.image_size)
    dataset_name = str(getattr(config.data, "dataset", "CelebA_HQ"))
    ds_label = "Khuôn mặt 64 × 64" if (image_size == 64 and "celeba" in dataset_name.lower()) else f"{dataset_name} {image_size} × {image_size}"
    ckpt_base = os.path.basename(default_ckpt_path) if default_ckpt_path else "N/A"
    ckpt_label = f"checkpoint của nhóm ({ckpt_base})" if ckpt_base == "ckpt_708000.pth" else ckpt_base

    ctx = RuntimeContext(
        dataset_label=ds_label,
        image_size=image_size,
        device=device_choice,
        diffusion_ckpt_path=default_ckpt_path,
        diffusion_ckpt_label=ckpt_label,
        diffusion_arch=str(getattr(config.model, "type", "simple")),
        diffusion_ready=diffusion_ready,
        diffusion_reason=diffusion_error,
        cc_ckpt_path=cc_ckpt.strip(),
        cc_classifier_path=cc_cls_ckpt.strip(),
        cc_class_label=int(cc_class_label),
        cc_image_size=int(cc_img_size),
        cc_ready=cc_ready,
        cc_reason=cc_reason,
        gan_ckpt_path=gan_ckpt.strip(),
        gan_arch=gan_arch,
        gan_image_size=int(gan_img_size),
        gan_class_label=int(gan_class_id) if gan_arch.startswith("biggan") else None,
        gan_ready=gan_ready,
        gan_reason=gan_reason,
    )
    extra_cfg = {
        "cc_scale": float(cc_scale),
        "cc_class_label": int(cc_class_label),
        "gan_class_label": int(gan_class_id) if gan_arch.startswith("biggan") else None,
    }
    return ctx, extra_cfg


# ─────────────────────────────────────────────────────────────────────────────
# 5. PRESET LOADER & INTERACTIVE H VISUALIZER
# ─────────────────────────────────────────────────────────────────────────────

def _load_pil_face(source: Any, image_size: int, center_crop_square: bool = False) -> Image.Image:
    """Opens a path or PIL Image as RGB, optionally center-cropping to square before bicubic resize."""
    im = source.convert("RGB") if isinstance(source, Image.Image) else Image.open(source).convert("RGB")
    if center_crop_square and im.width != im.height:
        side = min(im.width, im.height)
        left = (im.width - side) // 2
        top = (im.height - side) // 2
        im = im.crop((left, top, left + side, top + side))
    if im.size != (image_size, image_size):
        im = im.resize((image_size, image_size), Image.BICUBIC)
    return im


def _apply_preset_to_state(preset_key: str):
    p = EXPERIMENT_PRESETS[preset_key]
    prefixes_to_clear = (
        "exp_sr_block_",
        "exp_sr_bicubic_",
        "exp_sigma_y_ui_",
        "exp_zero_thr_ui_",
        "exp_deb_uni_",
        "exp_aniso_",
        "exp_gauss_",
        "exp_inp_mode_ui",
        "exp_inp_ratio_slider",
        "exp_color_seeds_ui",
        "exp_cs_keep_pct_ui",
        "exp_ddrm_steps_ui",
        "exp_ddrm_eta_ui",
        "exp_ddrm_etaB_ui",
        "exp_ddrm_th32_ui",
        "exp_ddrm_alt_steps",
        "exp_red_steps_ui_",
        "exp_red_lam_ui",
        "exp_snips_steps_ui",
        "exp_snips_tau_ui",
        "exp_snips_c_ui",
        "exp_ilvr_steps_ui",
        "exp_chk_",
    )
    for k in list(st.session_state.keys()):
        if any(k.startswith(pref) for pref in prefixes_to_clear):
            del st.session_state[k]

    st.session_state["exp_task_id"] = p["task_id"]
    tp = p["task_params"]
    st.session_state["exp_sigma_y"] = float(tp.get("sigma_y", 0.0))
    if "factor" in tp:
        st.session_state["exp_sr_factor"] = int(tp["factor"])
    if "kernel_size" in tp:
        st.session_state["exp_deblur_k"] = int(tp["kernel_size"])
    if "boundary" in tp:
        st.session_state["exp_deblur_boundary"] = str(tp["boundary"])
    if "zero_threshold" in tp:
        st.session_state["exp_zero_thr"] = float(tp["zero_threshold"])
    if "sigma_horiz" in tp:
        st.session_state["exp_aniso_sh"] = float(tp["sigma_horiz"])
    if "sigma_vert" in tp:
        st.session_state["exp_aniso_sv"] = float(tp["sigma_vert"])
    if "sigma_kernel" in tp:
        st.session_state["exp_gauss_sigma"] = float(tp["sigma_kernel"])
    if "mask_mode" in tp:
        st.session_state["exp_inp_mode"] = str(tp["mask_mode"])
    if "missing_ratio" in tp:
        st.session_state["exp_inp_ratio"] = float(tp["missing_ratio"])
    if "keep_ratio" in tp:
        st.session_state["exp_cs_keep_ratio"] = float(tp["keep_ratio"])
    if "num_seeds" in tp:
        st.session_state["exp_color_seeds"] = int(tp["num_seeds"])
    st.session_state["exp_ddrm_steps"] = int(p.get("ddrm_steps", 20))
    st.session_state["exp_red_steps"] = int(p.get("red_steps", 100))
    st.session_state["exp_snips_steps"] = int(p.get("snips_steps", 1000))
    if "compare_ddrm_alt" in p:
        st.session_state["exp_ddrm_alt_steps"] = str(p["compare_ddrm_alt"])


def _render_h_visualizer_section(meas: SharedMeasurement, config: Any, zoom_factor: int):
    """Section 5: Clean, LaTeX-formatted interactive visualizer for operator H."""
    task_id = meas.task_id
    sz = config.data.image_size
    disp_size = min(max(sz * zoom_factor, 192), 256)
    picker = _get_pixel_picker()

    st.caption(f"Toán tử: `{meas.op_meta['summary']}`")

    if task_id in ("sr_block", "sr_bicubic"):
        y_dim = meas.op_meta["y_dim"]
        r_key = f"hvis_sr_r_{task_id}_{y_dim}"
        c_key = f"hvis_sr_c_{task_id}_{y_dim}"
        if r_key not in st.session_state:
            st.session_state[r_key] = y_dim // 2
        if c_key not in st.session_state:
            st.session_state[c_key] = y_dim // 2

        col_click, col_orig, col_kernel = st.columns([1.1, 1, 1], gap="medium")

        with col_click:
            st.markdown("**1. Bấm chọn pixel trên $y$**")
            lr_01 = ((meas.y_0.detach().cpu().view(3, y_dim, y_dim) + 1.0) / 2.0).clamp(0.0, 1.0)
            lr_pil = tensor01_to_pil(lr_01.unsqueeze(0))
            if picker is not None:
                res_pick = picker(
                    data={
                        "img_b64": _pil_b64(lr_pil),
                        "grid_n": y_dim,
                        "display_size": 216,
                        "sel_r": int(st.session_state[r_key]),
                        "sel_c": int(st.session_state[c_key]),
                        "hint": f"Pixel ({st.session_state[r_key]}, {st.session_state[c_key]}) / {y_dim}×{y_dim}",
                    },
                    key=f"picker_sr_{task_id}_{y_dim}_{meas.image_name}",
                    on_picked_change=lambda: None,
                )
                picked_val = getattr(res_pick, "picked", None) if res_pick is not None else None
                if isinstance(picked_val, dict) and "r" in picked_val and "c" in picked_val:
                    ts_key = f"picker_sr_ts_{task_id}_{y_dim}"
                    if st.session_state.get(ts_key) != picked_val.get("ts"):
                        st.session_state[ts_key] = picked_val.get("ts")
                        st.session_state[r_key] = int(picked_val["r"])
                        st.session_state[c_key] = int(picked_val["c"])
                        st.rerun()

            rc1, rc2 = st.columns(2)
            sel_r = rc1.number_input("Hàng $r_y$", min_value=0, max_value=y_dim - 1, key=r_key, step=1)
            sel_c = rc2.number_input("Cột $c_y$", min_value=0, max_value=y_dim - 1, key=c_key, step=1)

        vis = inspect_sr_pixel(meas, config, int(sel_r), int(sel_c), display_size=disp_size)
        with col_orig:
            st.markdown("**2. Vùng ảnh gốc $x$**")
            st.image(vis["orig_marked_pil"], caption=f"Hàng {vis['rows'].min()}..{vis['rows'].max()}, cột {vis['cols'].min()}..{vis['cols'].max()}", width=216)
            st.image(vis["patch_pil"], caption="Patch phóng to", width=132)

        with col_kernel:
            st.markdown("**3. Trọng số $H$**")
            st.image(vis["kernel_pil"], width=216)
            st.caption(vis["weight_note"])

        st.markdown(f"**4. Phép tính $y({int(sel_r)}, {int(sel_c)}) = \\sum w_{{pq}}\\,x_{{pq}} + z$**")
        st.dataframe(pd.DataFrame(vis["calc_table"]), width="stretch", hide_index=True)

    elif task_id in ("deblur_uni", "deblur_aniso", "deblur_gauss"):
        r_key = f"hvis_deb_r_{task_id}"
        c_key = f"hvis_deb_c_{task_id}"
        if r_key not in st.session_state:
            st.session_state[r_key] = sz // 2
        if c_key not in st.session_state:
            st.session_state[c_key] = sz // 2

        col_k, col_pick, col_nb = st.columns([1.1, 1.1, 1], gap="medium")

        with col_pick:
            st.markdown("**2. Chọn vị trí $(r, c)$ trên ảnh mờ**")
            if picker is not None:
                res_pick = picker(
                    data={
                        "img_b64": _pil_b64(tensor01_to_pil(meas.display_degraded_01)),
                        "grid_n": sz,
                        "display_size": 216,
                        "sel_r": int(st.session_state[r_key]),
                        "sel_c": int(st.session_state[c_key]),
                        "hint": f"Pixel ({st.session_state[r_key]}, {st.session_state[c_key]}) / {sz}×{sz}",
                    },
                    key=f"picker_deb_{task_id}_{meas.image_name}",
                    on_picked_change=lambda: None,
                )
                picked_val = getattr(res_pick, "picked", None) if res_pick is not None else None
                if isinstance(picked_val, dict) and "r" in picked_val:
                    ts_key = f"picker_deb_ts_{task_id}"
                    if st.session_state.get(ts_key) != picked_val.get("ts"):
                        st.session_state[ts_key] = picked_val.get("ts")
                        st.session_state[r_key] = int(picked_val["r"])
                        st.session_state[c_key] = int(picked_val["c"])
                        st.rerun()
            rc1, rc2 = st.columns(2)
            sel_r = rc1.number_input("Hàng $r$", min_value=0, max_value=sz - 1, key=r_key, step=1)
            sel_c = rc2.number_input("Cột $c$", min_value=0, max_value=sz - 1, key=c_key, step=1)

        vis = inspect_deblur_operator(meas, config, int(sel_r), int(sel_c), display_size=disp_size)

        with col_k:
            st.markdown("**1. Kernel $K$**")
            st.image(vis["kernel_pil"], width=230)
            st.caption(
                f"Biên `{vis['boundary']}` · $\\text{{ZERO}} = {vis['zero_threshold']}$ "
                f"→ cắt **{vis['num_zeroed_2d']}/{vis['total_2d']}** SV ({100.0 * vis['num_zeroed_2d'] / vis['total_2d']:.1f}%)."
            )

        with col_nb:
            st.markdown("**3. Vùng lân cận $x$**")
            st.image(vis["orig_marked_pil"], width=204)
            pad_note = f" (xanh đậm = ngoài biên)" if vis["oob_cells"] > 0 else ""
            st.image(vis["patch_pil"], caption=f"Patch lân cận{pad_note}", width=132)

        st.markdown(f"**4. Tích chập tại $({int(sel_r)}, {int(sel_c)})$** (tổng trọng số $= {vis['effective_weight_sum']:.4f}$)")
        st.dataframe(pd.DataFrame(vis["calc_table"]), width="stretch", hide_index=True)

        with st.expander("📉 Phổ giá trị kỳ dị 1D", expanded=False):
            st.line_chart(vis["sv_1d_df"].set_index("Chỉ số"), height=180)

    elif task_id == "inpainting":
        show_overlay = st.toggle(
            "Hiện lớp phủ đỏ trên vùng mất (tắt → xem ảnh đo bị che đen)",
            value=True,
            key="hvis_inp_overlay_toggle",
        )
        vis = inspect_inpainting_operator(meas, show_overlay=show_overlay, display_size=220)
        c1, c2, c3 = st.columns([1, 1, 1], gap="medium")
        with c1:
            st.markdown("**Mặt nạ** (Trắng = giữ, Đỏ = mất)")
            st.image(vis["mask_pil"], width=216)
        with c2:
            title_v = "Ảnh gốc + vùng mất" if show_overlay else "Phép đo $y$ (che đen)"
            st.markdown(f"**{title_v}**")
            st.image(vis["view_pil"], width=216)
        with c3:
            st.metric("Tỷ lệ mất", f"{vis['missing_ratio'] * 100:.1f}%")
            st.metric("Pixel mất / tổng", f"{vis['missing_pixels']:,} / {vis['total_pixels']:,}")
            st.caption(f"{vis['mask_desc']} · Seed `{vis['mask_seed']}`")

    elif task_id == "color":
        r_key = "hvis_col_r"
        c_key = "hvis_col_c"
        if r_key not in st.session_state:
            st.session_state[r_key] = sz // 2
        if c_key not in st.session_state:
            st.session_state[c_key] = sz // 2

        col_p, col_g, col_calc = st.columns([1.05, 1.0, 1.3], gap="medium")
        with col_p:
            st.markdown("**1. Chọn pixel ảnh gốc (RGB)**")
            if picker is not None:
                res_pick = picker(
                    data={
                        "img_b64": _pil_b64(tensor01_to_pil(meas.clean_01)),
                        "grid_n": sz,
                        "display_size": 216,
                        "sel_r": int(st.session_state[r_key]),
                        "sel_c": int(st.session_state[c_key]),
                        "hint": f"Pixel ({st.session_state[r_key]}, {st.session_state[c_key]})",
                    },
                    key=f"picker_color_{meas.image_name}",
                    on_picked_change=lambda: None,
                )
                picked_val = getattr(res_pick, "picked", None) if res_pick is not None else None
                if isinstance(picked_val, dict) and "r" in picked_val:
                    if st.session_state.get("picker_color_ts") != picked_val.get("ts"):
                        st.session_state["picker_color_ts"] = picked_val.get("ts")
                        st.session_state[r_key] = int(picked_val["r"])
                        st.session_state[c_key] = int(picked_val["c"])
                        st.rerun()
            rc1, rc2 = st.columns(2)
            sel_r = rc1.number_input("Hàng $r$", min_value=0, max_value=sz - 1, key=r_key, step=1)
            sel_c = rc2.number_input("Cột $c$", min_value=0, max_value=sz - 1, key=c_key, step=1)

        vis = inspect_colorization_pixel(meas, config, int(sel_r), int(sel_c), display_size=disp_size)
        with col_g:
            st.markdown("**2. Ảnh xám $y = Hx$**")
            st.image(vis["gray_marked_pil"], width=216)

        with col_calc:
            st.markdown("**3. Phép gộp RGB → Xám**")
            r01, g01, b01 = vis["rgb_01"]
            r255, g255, b255 = vis["rgb_255"]
            w0, w1, w2 = vis["weights"]
            gy = vis["gray_255"]
            alt1, alt2 = vis["alt_colors_255"]
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:10px;background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:9px 12px;margin-bottom:8px;">
                    <div style="width:34px;height:34px;border-radius:8px;background:rgb({r255},{g255},{b255});border:1px solid #94A3B8;"></div>
                    <div style="font-size:12.5px;"><b>RGB</b> ({r255}, {g255}, {b255})</div>
                    <div style="font-size:16px;font-weight:800;color:#4F46E5;">→</div>
                    <div style="width:34px;height:34px;border-radius:8px;background:rgb({gy},{gy},{gy});border:1px solid #94A3B8;"></div>
                    <div style="font-size:12.5px;"><b>Xám</b> {gy}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.latex(
                rf"{w0:.4f}\cdot {r01:.3f} + {w1:.4f}\cdot {g01:.3f} + {w2:.4f}\cdot {b01:.3f} = {vis['gray_calc_01']:.4f}"
            )
            st.markdown(
                f"""
                <div style="font-size:12px;color:#475569;">
                    <b>Màu khác cùng độ xám:</b>
                    <span style="display:inline-block;width:12px;height:12px;background:rgb({alt1[0]},{alt1[1]},{alt1[2]});border:1px solid #64748B;vertical-align:middle;border-radius:3px;"></span> ({alt1[0]},{alt1[1]},{alt1[2]}) ·
                    <span style="display:inline-block;width:12px;height:12px;background:rgb({alt2[0]},{alt2[1]},{alt2[2]});border:1px solid #64748B;vertical-align:middle;border-radius:3px;"></span> ({alt2[0]},{alt2[1]},{alt2[2]})
                </div>
                """,
                unsafe_allow_html=True,
            )

    elif task_id == "deno":
        vis = inspect_denoising_operator(meas, config, display_size=216)
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown("**Ảnh sạch $Hx = x$**")
            st.image(vis["hx_pil"], width=216, caption="$H = I$")
        with c2:
            st.markdown(r"**Nhiễu $z \sim \mathcal{N}(0, \sigma_y^2 I)$**")
            st.image(vis["z_pil"], width=216, caption=f"Đo thực tế: {vis['z_std_01']:.3f}")
        with c3:
            st.markdown("**Phép đo $y = x + z$**")
            st.image(vis["y_pil"], width=216, caption=f"SNR ≈ {vis['snr_db']:.2f} dB")
        st.caption(
            rf"Miền cường độ: $\sigma_y = {vis['sigma_y_01']:.3f}$ trên $[0, 1]$ $\leftrightarrow$ $\sigma_0 = 2\sigma_y = {vis['sigma_0_m11']:.3f}$ trên $[-1, 1]$."
        )

    elif task_id == "cs":
        vis = inspect_cs_operator(meas, config, display_size=188)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Giữ / kênh", f"{vis['keep_count_per_ch']:,} / {vis['total_per_ch']:,}")
        m2.metric("Tổng m / n", f"{vis['keep_count_total']:,} / {vis['total_dim']:,}")
        m3.metric("Tỷ lệ giữ", f"{vis['keep_ratio_actual'] * 100:.1f}%")
        m4.metric("Hệ số nén", f"{vis['compression_factor']:.2f}×")

        c1, c2, c3, c4 = st.columns(4, gap="small")
        c1.image(vis["sel_pil"], caption=f"Sơ đồ chọn (seed {vis['perm_seed']})", width=180)
        c2.image(vis["spec_full_pil"], caption="Phổ FWHT gốc", width=180)
        c3.image(vis["spec_kept_pil"], caption="Hệ số giữ lại", width=180)
        c4.image(vis["pinv_pil"], caption="Nghịch đảo giả $H^\\dagger y$", width=180)


# ─────────────────────────────────────────────────────────────────────────────
# 5B. INTERACTIVE ALTAIR TRADE-OFF CHARTS & ABLATION / DIVERSITY WORKSPACE
# ─────────────────────────────────────────────────────────────────────────────

def _render_tradeoff_charts(summary_df: pd.DataFrame):
    """Renders Perception-Distortion (PSNR vs KID/SSIM) and Speed-Quality (NFEs / s/it) charts."""
    if summary_df.empty or len(summary_df) < 2:
        return
    if "PSNR TB (dB)" not in summary_df.columns or summary_df["PSNR TB (dB)"].isna().all():
        return

    chart_df = summary_df.copy()
    chart_df["PSNR"] = pd.to_numeric(chart_df["PSNR TB (dB)"], errors="coerce")
    chart_df["SSIM"] = pd.to_numeric(chart_df["SSIM TB"], errors="coerce")
    chart_df["NFEs"] = pd.to_numeric(chart_df["NFEs TB"], errors="coerce")
    chart_df["NFEs_plot"] = chart_df["NFEs"].clip(lower=0.5)  # allow clean log-axis plotting for 0-NFE baselines
    has_kid = "KID (×10³)" in chart_df.columns and pd.to_numeric(chart_df["KID (×10³)"], errors="coerce").notna().sum() >= 2
    if has_kid:
        chart_df["KID"] = pd.to_numeric(chart_df["KID (×10³)"], errors="coerce")

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        if has_kid:
            st.markdown("**📈 Đánh đổi Độ trung thực – Cảm nhận (PSNR ↑ vs KID ↓)**")
            sub_pk = chart_df.dropna(subset=["PSNR", "KID"])
            pts = (
                alt.Chart(sub_pk)
                .mark_circle(size=140, opacity=0.9)
                .encode(
                    x=alt.X("PSNR:Q", title="PSNR TB (dB) ↑", scale=alt.Scale(zero=False)),
                    y=alt.Y("KID:Q", title="KID × 10³ ↓", scale=alt.Scale(zero=False)),
                    color=alt.Color("Phương pháp:N", legend=None),
                    tooltip=["Phương pháp", "PSNR TB (dB)", "SSIM TB", "KID (×10³)", "NFEs TB"],
                )
            )
            lbl = pts.mark_text(align="left", dx=9, dy=-6, fontSize=11, fontWeight="bold").encode(text="Phương pháp:N")
            st.altair_chart((pts + lbl).properties(height=250), width="stretch")
            st.caption("Góc dưới-phải là tốt nhất (PSNR cao hơn & KID thấp hơn).")
        else:
            st.markdown("**📈 So sánh Độ trung thực (PSNR ↑ vs SSIM ↑)**")
            sub_ps = chart_df.dropna(subset=["PSNR", "SSIM"])
            pts = (
                alt.Chart(sub_ps)
                .mark_circle(size=140, opacity=0.9)
                .encode(
                    x=alt.X("PSNR:Q", title="PSNR TB (dB) ↑", scale=alt.Scale(zero=False)),
                    y=alt.Y("SSIM:Q", title="SSIM TB ↑", scale=alt.Scale(zero=False)),
                    color=alt.Color("Phương pháp:N", legend=None),
                    tooltip=["Phương pháp", "PSNR TB (dB)", "SSIM TB", "NFEs TB"],
                )
            )
            lbl = pts.mark_text(align="left", dx=9, dy=-6, fontSize=11, fontWeight="bold").encode(text="Phương pháp:N")
            st.altair_chart((pts + lbl).properties(height=250), width="stretch")
            st.caption("Chọn ≥ 20 ảnh (khuyến nghị 100–1.000 ảnh) để hiện trục KID × 10³ chuẩn torch-fidelity.")

    with ch2:
        st.markdown("**⚡ Chi phí tính toán – Chất lượng (NFEs ↓ vs PSNR ↑)**")
        sub_np = chart_df.dropna(subset=["PSNR", "NFEs_plot"])
        pts2 = (
            alt.Chart(sub_np)
            .mark_circle(size=140, opacity=0.9)
            .encode(
                x=alt.X("NFEs_plot:Q", title="NFEs (thang log; 0 NFE đặt ở 0.5) ↓", scale=alt.Scale(type="log")),
                y=alt.Y("PSNR:Q", title="PSNR TB (dB) ↑", scale=alt.Scale(zero=False)),
                color=alt.Color("Phương pháp:N", legend=None),
                tooltip=["Phương pháp", "NFEs TB", "PSNR TB (dB)", "Thời gian TB (s)", "Tốc độ (s/it)"],
            )
        )
        lbl2 = pts2.mark_text(align="left", dx=9, dy=-6, fontSize=11, fontWeight="bold").encode(text="Phương pháp:N")
        st.altair_chart((pts2 + lbl2).properties(height=250), width="stretch")
        st.caption("Góc trên-trái là tốt nhất (PSNR cao với ít NFEs hơn).")


def _render_ablation_and_diversity_tab(
    selected_items: List[Tuple[str, Any]],
    center_crop_square: bool,
    primary_meas: SharedMeasurement,
    primary_pil: Image.Image,
    task_id: str,
    task_params: Dict[str, Any],
    config: Any,
    model: Any,
    ctx: RuntimeContext,
    device: torch.device,
    meas_seed: int,
    sampler_seed: int,
    batch_size: int,
    is_simulate: bool,
    effective_mask: Optional[np.ndarray],
    zoom_factor: int,
):
    """Dedicated clean workspace for Paper Table 3 (eta x eta_b), Table 4 (RED steps) & Figure 9 (Diversity)."""
    ab_mode = st.radio(
        "Chọn thí nghiệm phân tích theo Paper",
        [
            "🎛️ Bảng 3 · Quét lưới η × η_b (DDRM)",
            "📉 Bảng 4 · Số bước RED-SD (0 / 20 / 100 / 500)",
            "🎲 Hình 9 · Đa dạng nghiệm (K mẫu + Mean + Std × 4)",
        ],
        horizontal=True,
        key="exp_ablation_mode_radio",
    )

    n_avail = len(selected_items)
    image_size = int(config.data.image_size)

    # ── MODE 1: TABLE 3 (ETA x ETA_B GRID) ───────────────────────────────────
    if "Bảng 3" in ab_mode:
        st.caption(
            r"Tái hiện quy trình **Bảng 3 (Phụ lục E, tr. 19)**: quét lưới siêu tham số $\eta \times \eta_b$ của DDRM "
            "trên cùng tập ảnh và cùng phép đo $y_0$ để quan sát đánh đổi PSNR (độ trung thực) và KID (chất lượng cảm nhận)."
        )
        c1, c2, c3 = st.columns([1.4, 1.4, 1.0])
        etas_sel = c1.multiselect(
            r"Tập giá trị $\eta$ (chuẩn Bảng 3: 0.7, 0.8, 0.9, 1.0)",
            [0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 1.0],
            default=[0.7, 0.8, 0.9, 1.0],
            key="ab_t3_etas",
        )
        etaBs_sel = c2.multiselect(
            r"Tập giá trị $\eta_b$ (chuẩn Bảng 3: 0.7, 0.8, 0.9, 1.0)",
            [0.5, 0.7, 0.8, 0.9, 1.0],
            default=[0.7, 0.8, 0.9, 1.0],
            key="ab_t3_etaBs",
        )
        ab_t3_steps = c3.selectbox("Số bước DDRM", [20, 10, 50, 100], index=0, key="ab_t3_steps")
        ab_t3_max_n = min(n_avail, 1000)
        ab_t3_n = st.number_input(
            f"Số ảnh chạy quét lưới (đang chọn {n_avail} ảnh ở mục ②; ≥ 20 ảnh mới tính được KID)",
            min_value=1,
            max_value=max(1, ab_t3_max_n),
            value=min(n_avail, 50 if n_avail >= 50 else n_avail),
            step=1,
            key="ab_t3_n",
        )
        total_combos = len(etas_sel) * len(etaBs_sel)
        st.caption(
            f"Tổng số cấu hình: **{total_combos}** × **{int(ab_t3_n)}** ảnh × **{ab_t3_steps}** NFEs · "
            f"Tác vụ hiện tại: `{TASK_CATALOG[task_id]['short']}` (σ_y={float(task_params.get('sigma_y', 0.0)):.3f})."
        )

        if st.button(
            f"🚀 Chạy Ablation Bảng 3 ({total_combos} ô lưới)",
            type="primary",
            disabled=(not ctx.diffusion_ready) or total_combos == 0 or (not is_simulate),
            key="ab_t3_run_btn",
        ):
            pbar = st.progress(0.0)
            st_msg = st.empty()
            sub_items = selected_items[: int(ab_t3_n)]
            shared_op = build_task_operator(
                task_id, task_params, config.data.channels, image_size, device, custom_mask=effective_mask
            )
            meas_all: List[SharedMeasurement] = []
            for idx_i, (nm, src) in enumerate(sub_items):
                pil_i = _load_pil_face(src, image_size, center_crop_square)
                t01_i = transforms.ToTensor()(pil_i).unsqueeze(0).to(device)
                meas_all.append(
                    create_shared_measurement(
                        clean_01=t01_i, image_name=nm, task_id=task_id, task_params=task_params,
                        config=config, device=device, measurement_seed=int(meas_seed) + idx_i,
                        custom_mask=effective_mask, simulate=True, precomputed_operator=shared_op,
                    )
                )

            do_kid = int(ab_t3_n) >= MIN_IMAGES_FOR_KID
            grid_rows: List[Dict[str, Any]] = []
            with tempfile.TemporaryDirectory(prefix="ddrm_t3_") as tmp_root:
                orig_dir = os.path.join(tmp_root, "orig")
                os.makedirs(orig_dir, exist_ok=True)
                if do_kid:
                    for idx_i, m_i in enumerate(meas_all):
                        _save_tensor01_png(m_i.clean_01, os.path.join(orig_dir, f"{idx_i:06d}.png"))

                done_c = 0
                for eta_v in sorted(etas_sel):
                    for etaB_v in sorted(etaBs_sel):
                        st_msg.info(f"⏳ Đang chạy η = {eta_v:.2f}, η_b = {etaB_v:.2f} ({done_c + 1}/{total_combos})...")
                        rest_dir = os.path.join(tmp_root, f"e{eta_v}_b{etaB_v}")
                        if do_kid:
                            os.makedirs(rest_dir, exist_ok=True)
                        psnrs, ssims = [], []
                        for ch_start in range(0, len(meas_all), max(1, int(batch_size))):
                            chunk = meas_all[ch_start : ch_start + max(1, int(batch_size))]
                            res_list = run_ddrm_batch(
                                chunk, model, config, device, timesteps=int(ab_t3_steps),
                                eta=float(eta_v), etaB=float(etaB_v), seed=int(sampler_seed) + ch_start,
                            )
                            for loc_i, (m_i, r_i) in enumerate(zip(chunk, res_list)):
                                psnrs.append(compute_psnr(r_i.restored_01, m_i.clean_01))
                                ssims.append(compute_ssim(r_i.restored_01, m_i.clean_01))
                                if do_kid:
                                    _save_tensor01_png(r_i.restored_01, os.path.join(rest_dir, f"{ch_start + loc_i:06d}.png"))
                        dm = (
                            compute_distribution_metrics_from_dirs(orig_dir, rest_dir, len(meas_all), use_cuda=(ctx.device == "cuda"))
                            if do_kid
                            else {}
                        )
                        grid_rows.append({
                            "eta": float(eta_v),
                            "eta_b": float(etaB_v),
                            "PSNR (dB)": round(float(np.mean(psnrs)), 2),
                            "SSIM": round(float(np.mean(ssims)), 4),
                            "KID (×10³)": dm.get("kid_x1e3"),
                            "FID": dm.get("fid"),
                            "Số ảnh": len(meas_all),
                        })
                        done_c += 1
                        pbar.progress(done_c / max(1, total_combos))

            st_msg.success(f"✅ Hoàn tất quét lưới {total_combos} cấu hình trên {len(meas_all)} ảnh 64×64.")
            st.session_state["ddrm_ab_t3"] = {
                "df": pd.DataFrame(grid_rows),
                "task_label": f"{TASK_CATALOG[task_id]['short']} (σ_y={float(task_params.get('sigma_y', 0.0)):.3f})",
                "n": len(meas_all),
                "steps": int(ab_t3_steps),
            }

        if "ddrm_ab_t3" in st.session_state:
            t3 = st.session_state["ddrm_ab_t3"]
            df3 = t3["df"]
            st.markdown(f"**Kết quả thực nghiệm 64×64** — {t3['task_label']} · N = {t3['n']} · {t3['steps']} bước")
            hm1, hm2 = st.columns(2, gap="medium")
            with hm1:
                base_p = alt.Chart(df3).encode(
                    x=alt.X("eta_b:O", title="η_b"),
                    y=alt.Y("eta:O", title="η"),
                )
                rect_p = base_p.mark_rect().encode(
                    color=alt.Color("PSNR (dB):Q", scale=alt.Scale(scheme="blues")),
                    tooltip=["eta", "eta_b", "PSNR (dB)", "SSIM", "KID (×10³)"],
                )
                txt_p = base_p.mark_text(fontWeight="bold").encode(text=alt.Text("PSNR (dB):Q", format=".2f"))
                st.altair_chart((rect_p + txt_p).properties(title="PSNR (dB) ↑", height=240), width="stretch")
            with hm2:
                if df3["KID (×10³)"].notna().any():
                    base_k = alt.Chart(df3).encode(
                        x=alt.X("eta_b:O", title="η_b"),
                        y=alt.Y("eta:O", title="η"),
                    )
                    rect_k = base_k.mark_rect().encode(
                        color=alt.Color("KID (×10³):Q", scale=alt.Scale(scheme="oranges", reverse=True)),
                        tooltip=["eta", "eta_b", "PSNR (dB)", "KID (×10³)", "FID"],
                    )
                    txt_k = base_k.mark_text(fontWeight="bold").encode(text=alt.Text("KID (×10³):Q", format=".2f"))
                    st.altair_chart((rect_k + txt_k).properties(title="KID × 10³ ↓", height=240), width="stretch")
                else:
                    base_s = alt.Chart(df3).encode(x=alt.X("eta_b:O", title="η_b"), y=alt.Y("eta:O", title="η"))
                    rect_s = base_s.mark_rect().encode(color=alt.Color("SSIM:Q", scale=alt.Scale(scheme="greens")))
                    txt_s = base_s.mark_text(fontWeight="bold").encode(text=alt.Text("SSIM:Q", format=".4f"))
                    st.altair_chart((rect_s + txt_s).properties(title="SSIM ↑ (chọn ≥20 ảnh để hiện KID)", height=240), width="stretch")

            st.download_button(
                "📄 Tải CSV kết quả Bảng 3",
                data=df3.to_csv(index=False).encode("utf-8-sig"),
                file_name="ddrm_ablation_table3.csv",
                mime="text/csv",
                key="ab_t3_dl_csv",
            )

        with st.expander("📖 Đối chiếu số liệu gốc Bảng 3 trong Paper (ImageNet 1K 256×256, Khử mờ 9×9, σ_y=0.05)", expanded=False):
            ref_p_df = pd.DataFrame(PAPER_TABLE3_ABLATION["psnr"]).T
            ref_p_df.index.name = "η \\ η_b"
            ref_k_df = pd.DataFrame(PAPER_TABLE3_ABLATION["kid"]).T
            ref_k_df.index.name = "η \\ η_b"
            rp1, rp2 = st.columns(2)
            rp1.markdown("**(a) Paper PSNR (dB) ↑**")
            rp1.dataframe(ref_p_df, width="stretch")
            rp2.markdown("**(b) Paper KID × 10³ ↓**")
            rp2.dataframe(ref_k_df, width="stretch")

    # ── MODE 2: TABLE 4 (RED-SD STEPS 0 / 20 / 100 / 500) ────────────────────
    elif "Bảng 4" in ab_mode:
        if task_id not in METHOD_CATALOG["red_sd"]["supported_tasks"]:
            st.warning("⚠️ RED-SD chỉ hỗ trợ tác vụ Siêu phân giải (SR) và Khử mờ (Deblurring). Hãy chọn một tác vụ SR hoặc Khử mờ ở mục ①.")
            return
        st.caption(
            "Tái hiện **Bảng 4 (Phụ lục E, tr. 19)**: khảo sát ảnh hưởng số vòng lặp RED-SD (`0 / 20 / 100 / 500` NFEs) "
            "trên cùng phép đo $y_0$, so trực tiếp với DDRM-20."
        )
        c1, c2 = st.columns([2, 1])
        red_grid = c1.multiselect("Các mốc bước RED-SD", [0, 20, 100, 500], default=[0, 20, 100, 500], key="ab_t4_steps")
        ab_t4_n = c2.number_input(
            f"Số ảnh (tối đa {min(n_avail, 1000)})",
            min_value=1,
            max_value=max(1, min(n_avail, 1000)),
            value=min(n_avail, 20 if n_avail >= 20 else n_avail),
            step=1,
            key="ab_t4_n",
        )
        include_ddrm_ref = st.checkbox("Chạy thêm DDRM (20 bước) làm mốc đối chiếu", value=True, key="ab_t4_inc_ddrm")

        if st.button(
            f"🚀 Chạy Ablation Bảng 4 ({len(red_grid)} mốc RED-SD)",
            type="primary",
            disabled=(not ctx.diffusion_ready) or len(red_grid) == 0 or (not is_simulate),
            key="ab_t4_run_btn",
        ):
            pbar = st.progress(0.0)
            st_msg = st.empty()
            sub_items = selected_items[: int(ab_t4_n)]
            shared_op = build_task_operator(
                task_id, task_params, config.data.channels, image_size, device, custom_mask=effective_mask
            )
            meas_all = []
            for idx_i, (nm, src) in enumerate(sub_items):
                pil_i = _load_pil_face(src, image_size, center_crop_square)
                t01_i = transforms.ToTensor()(pil_i).unsqueeze(0).to(device)
                meas_all.append(
                    create_shared_measurement(
                        clean_01=t01_i, image_name=nm, task_id=task_id, task_params=task_params,
                        config=config, device=device, measurement_seed=int(meas_seed) + idx_i,
                        custom_mask=effective_mask, simulate=True, precomputed_operator=shared_op,
                    )
                )

            do_kid = int(ab_t4_n) >= MIN_IMAGES_FOR_KID
            t4_rows: List[Dict[str, Any]] = []
            jobs = [("red", int(s)) for s in sorted(red_grid)]
            if include_ddrm_ref:
                jobs.append(("ddrm", 20))

            with tempfile.TemporaryDirectory(prefix="ddrm_t4_") as tmp_root:
                orig_dir = os.path.join(tmp_root, "orig")
                os.makedirs(orig_dir, exist_ok=True)
                if do_kid:
                    for idx_i, m_i in enumerate(meas_all):
                        _save_tensor01_png(m_i.clean_01, os.path.join(orig_dir, f"{idx_i:06d}.png"))

                for j_idx, (kind, n_steps) in enumerate(jobs):
                    lbl = "Khởi tạo (0 bước)" if (kind == "red" and n_steps == 0) else (f"RED-SD ({n_steps} bước)" if kind == "red" else "DDRM (20 bước · đối chiếu)")
                    st_msg.info(f"⏳ Đang chạy {lbl} ({j_idx + 1}/{len(jobs)})...")
                    rest_dir = os.path.join(tmp_root, f"{kind}_{n_steps}")
                    if do_kid:
                        os.makedirs(rest_dir, exist_ok=True)
                    psnrs, ssims, secs = [], [], []
                    for ch_start in range(0, len(meas_all), max(1, int(batch_size))):
                        chunk = meas_all[ch_start : ch_start + max(1, int(batch_size))]
                        if kind == "red" and n_steps == 0:
                            res_list = [run_baseline(m_i, config, task_params, seed=int(sampler_seed)) for m_i in chunk]
                        elif kind == "red":
                            res_list = run_red_sd_batch(chunk, model, config, device, num_iters=n_steps, lam=500.0, seed=int(sampler_seed))
                        else:
                            res_list = run_ddrm_batch(chunk, model, config, device, timesteps=20, eta=0.85, etaB=1.0, seed=int(sampler_seed) + ch_start)
                        for loc_i, (m_i, r_i) in enumerate(zip(chunk, res_list)):
                            psnrs.append(compute_psnr(r_i.restored_01, m_i.clean_01))
                            ssims.append(compute_ssim(r_i.restored_01, m_i.clean_01))
                            secs.append(r_i.elapsed_sec)
                            if do_kid:
                                _save_tensor01_png(r_i.restored_01, os.path.join(rest_dir, f"{ch_start + loc_i:06d}.png"))
                    dm = (
                        compute_distribution_metrics_from_dirs(orig_dir, rest_dir, len(meas_all), use_cuda=(ctx.device == "cuda"))
                        if do_kid
                        else {}
                    )
                    rt_avg = float(np.mean(secs))
                    t4_rows.append({
                        "Cấu hình": lbl,
                        "Loại": "RED-SD" if kind == "red" else "DDRM",
                        "NFEs": n_steps,
                        "PSNR TB (dB)": round(float(np.mean(psnrs)), 2),
                        "SSIM TB": round(float(np.mean(ssims)), 4),
                        "KID (×10³)": dm.get("kid_x1e3"),
                        "Thời gian TB (s)": round(rt_avg, 3),
                        "Tốc độ (s/it)": round(rt_avg / n_steps, 4) if n_steps > 0 else None,
                    })
                    pbar.progress((j_idx + 1) / len(jobs))

            st_msg.success(f"✅ Hoàn tất Ablation Bảng 4 trên {len(meas_all)} ảnh 64×64.")
            st.session_state["ddrm_ab_t4"] = pd.DataFrame(t4_rows)

        if "ddrm_ab_t4" in st.session_state:
            df4 = st.session_state["ddrm_ab_t4"]
            st.dataframe(df4, width="stretch", hide_index=True)
            red_only = df4[df4["Loại"] == "RED-SD"]
            if len(red_only) >= 2:
                line = (
                    alt.Chart(red_only)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X("NFEs:Q", title="Số bước RED-SD (NFEs)"),
                        y=alt.Y("PSNR TB (dB):Q", title="PSNR TB (dB) ↑", scale=alt.Scale(zero=False)),
                        tooltip=["Cấu hình", "NFEs", "PSNR TB (dB)", "SSIM TB", "KID (×10³)"],
                    )
                    .properties(height=230)
                )
                st.altair_chart(line, width="stretch")
            st.download_button(
                "📄 Tải CSV kết quả Bảng 4",
                data=df4.to_csv(index=False).encode("utf-8-sig"),
                file_name="ddrm_ablation_table4.csv",
                mime="text/csv",
                key="ab_t4_dl_csv",
            )

    # ── MODE 3: FIGURE 9 (POSTERIOR DIVERSITY FOR ANY TASK) ──────────────────
    else:
        st.caption(
            "Tái hiện **Hình 9 (tr. 26)**: sinh $K$ mẫu độc lập bằng DDRM trên **cùng một phép đo $y_0$** "
            "(mặc định $K = 6$ mẫu) kèm **ảnh Trung bình (Mean)** và **bản đồ Độ lệch chuẩn ($\\text{Std} \\times 4$)** "
            "cho mọi tác vụ (SR ×4/×8/×16, Khử mờ, Vá ảnh, Tô màu, Khử nhiễu, CS)."
        )
        d1, d2, d3 = st.columns(3)
        k_samples = d1.slider("Số mẫu hậu nghiệm K (Hình 9 = 6)", 2, 8, 6, key="ab_f9_k")
        f9_steps = d2.selectbox("Số bước DDRM", [20, 100, 50], index=0, key="ab_f9_steps")
        f9_eta = d3.number_input(r"$\eta$ (Hình 9 dùng 0.85)", 0.0, 1.0, 0.85, 0.05, key="ab_f9_eta")

        if st.button(
            f"🎲 Sinh {k_samples} mẫu hậu nghiệm trên `{primary_meas.image_name}`",
            type="primary",
            disabled=not ctx.diffusion_ready,
            key="ab_f9_run_btn",
        ):
            pbar = st.progress(0.0)
            sample_entries: List[Dict[str, Any]] = []
            for s_i in range(int(k_samples)):
                sd = int(sampler_seed) + s_i
                res_i = run_ddrm(
                    primary_meas, model, config, device, timesteps=int(f9_steps),
                    eta=float(f9_eta), etaB=1.0, seed=sd,
                )
                psnr_i = compute_psnr(res_i.restored_01, primary_meas.clean_01) if is_simulate else None
                ssim_i = compute_ssim(res_i.restored_01, primary_meas.clean_01) if is_simulate else None
                sample_entries.append({
                    "seed": sd,
                    "tensor_01": res_i.restored_01.detach().cpu(),
                    "pil": tensor01_to_pil(res_i.restored_01),
                    "psnr": psnr_i,
                    "ssim": ssim_i,
                })
                pbar.progress((s_i + 1) / float(k_samples))

            stack = torch.cat([se["tensor_01"] for se in sample_entries], dim=0)
            mean_t = stack.mean(dim=0, keepdim=True)
            std_t = (stack.std(dim=0, keepdim=True) * 4.0).clamp(0.0, 1.0)
            mean_pil = tensor01_to_pil(mean_t)
            std_pil = tensor01_to_pil(std_t)
            mean_psnr = compute_psnr(mean_t, primary_meas.clean_01.cpu()) if is_simulate else None
            mean_ssim = compute_ssim(mean_t, primary_meas.clean_01.cpu()) if is_simulate else None

            fig9_png = build_diversity_figure_png(
                orig_pil=primary_pil if is_simulate else None,
                deg_pil=tensor01_to_pil(primary_meas.display_degraded_01),
                sample_entries=sample_entries,
                mean_pil=mean_pil,
                std_pil=std_pil,
                title=f"DDRM Hình 9 · Đa dạng nghiệm ({k_samples} mẫu) | {TASK_CATALOG[task_id]['short']}",
                subtitle=f"{ctx.summary_badge()} | {primary_meas.image_name} | σ_y={primary_meas.sigma_y_01:.3f}, η={f9_eta:.2f}",
                cell_size=max(128, min(image_size * zoom_factor, 176)),
            )
            st.session_state["ddrm_ab_f9"] = {
                "image_name": primary_meas.image_name,
                "orig_pil": primary_pil if is_simulate else None,
                "deg_pil": tensor01_to_pil(primary_meas.display_degraded_01),
                "sample_entries": sample_entries,
                "mean_pil": mean_pil,
                "std_pil": std_pil,
                "mean_psnr": mean_psnr,
                "mean_ssim": mean_ssim,
                "fig9_png": fig9_png,
            }

        if "ddrm_ab_f9" in st.session_state:
            f9 = st.session_state["ddrm_ab_f9"]
            st.markdown(f"**Kết quả đa dạng hậu nghiệm — `{f9['image_name']}`**")
            disp_w = min(max(image_size * zoom_factor, 132), 184)
            top_items = []
            if f9["orig_pil"] is not None:
                top_items.append(("Ảnh gốc $x$", f9["orig_pil"], "Ground Truth"))
            top_items.append(("Phép đo $y$", f9["deg_pil"], "Đầu vào chung"))
            m_cap = f"PSNR `{f9['mean_psnr']:.2f}` dB · SSIM `{f9['mean_ssim']:.3f}`" if f9["mean_psnr"] is not None else "Trung bình"
            top_items.append((f"Mean ({len(f9['sample_entries'])} mẫu)", f9["mean_pil"], m_cap))
            top_items.append((r"$\text{Std} \times 4$", f9["std_pil"], "Vùng bất định cao sáng hơn"))

            tcols = st.columns(len(top_items))
            for col_t, (ttl, im_t, cap_t) in zip(tcols, top_items):
                col_t.markdown(f"**{ttl}**")
                col_t.image(im_t.resize((disp_w, disp_w), Image.NEAREST), width=disp_w)
                col_t.caption(cap_t)

            st.markdown("**Các mẫu hậu nghiệm độc lập (cùng phép đo $y_0$):**")
            s_entries = f9["sample_entries"]
            n_per_row = min(4, len(s_entries))
            for st_i in range(0, len(s_entries), n_per_row):
                chunk = s_entries[st_i : st_i + n_per_row]
                scols = st.columns(len(chunk))
                for c_s, se in zip(scols, chunk):
                    c_s.markdown(f"**Mẫu (seed `{se['seed']}`)**")
                    c_s.image(se["pil"].resize((disp_w, disp_w), Image.NEAREST), width=disp_w)
                    if se["psnr"] is not None:
                        c_s.caption(f"PSNR `{se['psnr']:.2f}` dB · SSIM `{se['ssim']:.3f}`")

            st.download_button(
                "🖼️ Tải hình tổng hợp Hình 9 (PNG)",
                data=f9["fig9_png"],
                file_name=f"ddrm_fig9_diversity_{f9['image_name'].rsplit('.', 1)[0]}.png",
                mime="image/png",
                key="ab_f9_dl_png",
            )


# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN TAB RENDERER: 🧪 THỰC NGHIỆM DDRM
# ─────────────────────────────────────────────────────────────────────────────

def render_ddrm_experiment_tab(
    config: Any,
    model: Any,
    ctx: RuntimeContext,
    extra_ckpt_cfg: Dict[str, Any],
    zoom_factor: int,
    render_compare_slider: Callable,
):
    image_size = int(config.data.image_size)
    device = torch.device(ctx.device)
    test_dir = os.path.join(PROJECT_ROOT, "Test")
    degraded_base_dir = os.path.join(PROJECT_ROOT, "Test_Degraded")

    if "exp_task_id" not in st.session_state:
        _apply_preset_to_state("demo_default")

    # ── TOP BAR: ACTUAL CONDITION + QUICK PRESET ─────────────────────────────
    with st.container(border=True):
        top_l, top_r = st.columns([1.2, 1.4], gap="medium", vertical_alignment="center")
        with top_l:
            st.markdown(
                f"""
                <div style="font-size:10.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.4px;color:#64748B;">
                    Điều kiện chạy thực tế (tách riêng mốc Paper)
                </div>
                <div style="font-size:13.5px;font-weight:700;color:#0F172A;margin-top:2px;">
                    🖥️ {ctx.dataset_label} · {ctx.diffusion_ckpt_label} · {ctx.device.upper()}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_r:
            preset_keys = list(EXPERIMENT_PRESETS.keys())
            p_c1, p_c2 = st.columns([3.3, 1.0], vertical_alignment="bottom")
            with p_c1:
                chosen_preset = st.selectbox(
                    "⚡ Preset mẫu (nạp sẵn cấu hình paper)",
                    preset_keys,
                    format_func=lambda k: EXPERIMENT_PRESETS[k]["label"],
                    index=0,
                    key="exp_preset_select",
                    help="Chọn thí nghiệm mẫu theo Bảng/Hình paper rồi bấm Áp dụng.",
                )
            with p_c2:
                if st.button("Áp dụng", width="stretch", key="exp_apply_preset_btn"):
                    _apply_preset_to_state(chosen_preset)
                    st.rerun()

    # ── STEP 1 & STEP 2: TWO BALANCED CARDS ──────────────────────────────────
    col_left, col_right = st.columns([1.08, 1.0], gap="medium")

    with col_left:
        with st.container(border=True):
            h_l, h_r = st.columns([2.2, 1.15], vertical_alignment="center")
            with h_l:
                st.markdown("#### ① Tác vụ & Tham số")
            with h_r:
                _render_legend_popover()

            task_keys = list(TASK_CATALOG.keys())
            task_id = st.selectbox(
                "Tác vụ phục hồi",
                task_keys,
                format_func=lambda k: f"{TASK_CATALOG[k]['icon']} {TASK_CATALOG[k]['name']}",
                key="exp_task_id",
            )

            t_info = TASK_CATALOG[task_id]
            provenance_slot = st.container()

            task_params: Dict[str, Any] = {}
            custom_mask_np: Optional[np.ndarray] = None

            if task_id == "sr_block":
                c1, c2 = st.columns(2, vertical_alignment="bottom")
                with c1:
                    valid_factors = [f for f in [2, 4, 8, 16] if image_size % f == 0]
                    cur_f = st.session_state.get("exp_sr_factor", 4)
                    if cur_f not in valid_factors:
                        cur_f = valid_factors[0]
                    factor = st.selectbox(
                        "Tỷ lệ giảm (tăng → khó hơn)",
                        valid_factors,
                        index=valid_factors.index(cur_f),
                        format_func=lambda f: f"×{f} ({image_size // f}×{image_size // f})",
                        key="exp_sr_block_factor_ui",
                        help="Mỗi pixel đầu ra là trung bình một khối r×r trên ảnh gốc.",
                    )
                    st.session_state["exp_sr_factor"] = factor
                with c2:
                    sigma_y = st.number_input(
                        r"Nhiễu $\sigma_y$ (tăng → nhiễu hơn)",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(st.session_state.get("exp_sigma_y", 0.05)),
                        step=0.01,
                        format="%.3f",
                        key="exp_sigma_y_ui_sr_block",
                        help="Nhiễu Gaussian trên miền [0, 1] (trong mô hình [-1, 1] là σ₀ = 2σ_y). 0 = sạch.",
                    )
                    st.session_state["exp_sigma_y"] = sigma_y
                task_params = {"factor": int(factor), "sigma_y": float(sigma_y)}

            elif task_id == "sr_bicubic":
                c1, c2 = st.columns(2)
                with c1:
                    valid_factors = [f for f in [2, 4, 8] if image_size % f == 0]
                    cur_f = st.session_state.get("exp_sr_factor", 4)
                    if cur_f not in valid_factors:
                        cur_f = 4 if 4 in valid_factors else valid_factors[0]
                    factor = st.selectbox(
                        "Tỷ lệ bicubic (tăng → khó hơn)",
                        valid_factors,
                        index=valid_factors.index(cur_f),
                        format_func=lambda f: f"×{f}" + (" (Bảng 7–8)" if f == 4 else " (*)"),
                        key="exp_sr_bicubic_factor_ui",
                        help="Toán tử giảm mẫu bằng kernel bicubic (tách riêng với bicubic phóng ảnh đối chứng).",
                    )
                    st.session_state["exp_sr_factor"] = factor
                with c2:
                    sigma_y = st.number_input(
                        r"Nhiễu $\sigma_y$ (tăng → nhiễu hơn)",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(st.session_state.get("exp_sigma_y", 0.0)),
                        step=0.01,
                        format="%.3f",
                        key="exp_sigma_y_ui_sr_bic",
                        help="Nhiễu Gaussian trên miền [0, 1] (σ₀ = 2σ_y). 0 = sạch.",
                    )
                    st.session_state["exp_sigma_y"] = sigma_y
                zero_thr = st.number_input(
                    r"Ngưỡng $\text{ZERO}$ (tăng → ổn định, bớt nét)",
                    min_value=0.0,
                    max_value=0.2,
                    value=float(st.session_state.get("exp_zero_thr", 0.03)),
                    step=0.005,
                    format="%.3f",
                    key="exp_zero_thr_ui_bic",
                    help="Cắt giá trị kỳ dị nhỏ hơn ngưỡng về 0 để tránh khuếch đại nhiễu.",
                )
                st.session_state["exp_zero_thr"] = zero_thr
                st.caption(r"Toán tử $H$: giảm mẫu bicubic (khác đối chứng phóng ảnh bicubic).")
                task_params = {"factor": int(factor), "sigma_y": float(sigma_y), "zero_threshold": float(zero_thr)}

            elif task_id == "deblur_uni":
                c1, c2 = st.columns(2)
                with c1:
                    k_opts = [5, 7, 9, 11]
                    cur_k = int(st.session_state.get("exp_deblur_k", 9))
                    k_size = st.selectbox(
                        "Kernel (tăng → nhòe rộng hơn)",
                        k_opts,
                        index=k_opts.index(cur_k) if cur_k in k_opts else 2,
                        format_func=lambda k: f"{k}×{k}" + (" (Paper)" if k == 9 else " (*)"),
                        key="exp_deb_uni_k_ui",
                    )
                with c2:
                    sigma_y = st.number_input(
                        r"Nhiễu $\sigma_y$ (tăng → nhiễu hơn)",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(st.session_state.get("exp_sigma_y", 0.0)),
                        step=0.01,
                        format="%.3f",
                        key="exp_sigma_y_ui_deb_uni",
                        help="Nhiễu Gaussian trên miền [0, 1] (σ₀ = 2σ_y). 0 = sạch.",
                    )
                    st.session_state["exp_sigma_y"] = sigma_y
                c3, c4 = st.columns(2)
                with c3:
                    boundary = st.selectbox(
                        "Biên (zero = chuẩn paper)",
                        ["zero", "reflect"],
                        index=0 if st.session_state.get("exp_deblur_boundary", "zero") == "zero" else 1,
                        format_func=lambda b: "zero-pad (Paper)" if b == "zero" else "reflect (*)",
                        key="exp_deb_uni_bnd_ui",
                        help="Cách đệm rìa ảnh khi tích chập: zero-pad (chuẩn paper) hoặc reflect (rìa sáng hơn).",
                    )
                with c4:
                    zero_thr = st.number_input(
                        r"Ngưỡng $\text{ZERO}$ (cắt SV nhỏ)",
                        min_value=0.0,
                        max_value=0.2,
                        value=float(st.session_state.get("exp_zero_thr", 0.03)),
                        step=0.005,
                        format="%.3f",
                        key="exp_deb_uni_zero_ui",
                        help="Tăng lên giúp ổn định hơn khi có nhiễu nhưng ảnh hơi mờ hơn (chuẩn = 0.03).",
                    )
                task_params = {
                    "kernel_size": int(k_size),
                    "boundary": boundary,
                    "zero_threshold": float(zero_thr),
                    "sigma_y": float(sigma_y),
                }

            elif task_id == "deblur_aniso":
                c1, c2 = st.columns(2)
                with c1:
                    sh = st.number_input(
                        r"Mờ ngang $\sigma_x$ (tăng → vệt dài hơn)",
                        min_value=0.2,
                        max_value=50.0,
                        value=float(st.session_state.get("exp_aniso_sh", 20.0)),
                        step=1.0,
                        key="exp_aniso_sh_ui",
                        help="Độ lệch chuẩn Gaussian theo trục ngang (chuẩn Bảng 7–8 = 20).",
                    )
                with c2:
                    sv = st.number_input(
                        r"Mờ dọc $\sigma_y$ (tăng → mờ dọc hơn)",
                        min_value=0.2,
                        max_value=50.0,
                        value=float(st.session_state.get("exp_aniso_sv", 1.0)),
                        step=0.5,
                        key="exp_aniso_sv_ui",
                        help="Độ lệch chuẩn Gaussian theo trục dọc (chuẩn Bảng 7–8 = 1).",
                    )
                c3, c4 = st.columns(2)
                with c3:
                    sigma_y = st.number_input(
                        r"Nhiễu đo $\sigma$ (tăng → nhiều hạt hơn)",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(st.session_state.get("exp_sigma_y", 0.0)),
                        step=0.01,
                        format="%.3f",
                        key="exp_sigma_y_ui_deb_aniso",
                    )
                    st.session_state["exp_sigma_y"] = sigma_y
                with c4:
                    zero_thr = st.number_input(
                        r"Ngưỡng $\text{ZERO}$ (cắt SV nhỏ)",
                        min_value=0.0,
                        max_value=0.2,
                        value=float(st.session_state.get("exp_zero_thr", 0.03)),
                        step=0.005,
                        format="%.3f",
                        key="exp_aniso_zero_ui",
                    )
                boundary = st.radio(
                    "Biên (zero = chuẩn paper)",
                    ["zero", "reflect"],
                    horizontal=True,
                    format_func=lambda b: "zero-pad (Bảng 7–8)" if b == "zero" else "reflect (*)",
                    key="exp_aniso_bnd_ui",
                )
                task_params = {
                    "kernel_size": 9,
                    "sigma_horiz": float(sh),
                    "sigma_vert": float(sv),
                    "boundary": boundary,
                    "zero_threshold": float(zero_thr),
                    "sigma_y": float(sigma_y),
                }

            elif task_id == "deblur_gauss":
                c1, c2 = st.columns(2)
                with c1:
                    k_size = st.selectbox(
                        "Kernel (tăng → vùng mờ rộng hơn)",
                        [3, 5, 7, 9, 11],
                        index=1,
                        format_func=lambda k: f"{k}×{k}",
                        key="exp_gauss_k_ui",
                    )
                with c2:
                    sigma_k = st.number_input(
                        r"Độ rộng $\sigma$ (tăng → mờ mịn hơn)",
                        min_value=0.3,
                        max_value=30.0,
                        value=float(st.session_state.get("exp_gauss_sigma", 10.0)),
                        step=0.5,
                        key="exp_gauss_sig_ui",
                    )
                sigma_y = st.number_input(
                    r"Nhiễu $\sigma_y$ (tăng → nhiễu hơn)",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(st.session_state.get("exp_sigma_y", 0.0)),
                    step=0.01,
                    format="%.3f",
                    key="exp_sigma_y_ui_deb_gauss",
                )
                st.session_state["exp_sigma_y"] = sigma_y
                task_params = {
                    "kernel_size": int(k_size),
                    "sigma_kernel": float(sigma_k),
                    "boundary": "zero",
                    "zero_threshold": 0.03,
                    "sigma_y": float(sigma_y),
                }

            elif task_id == "inpainting":
                mask_modes = ["random_50", "lorem", "lolcat", "random_custom", "rect", "custom_draw"]
                cur_mode = st.session_state.get("exp_inp_mode", "random_50")
                if cur_mode not in mask_modes:
                    cur_mode = "random_50"
                mask_mode = st.selectbox(
                    "Mặt nạ che (vùng pixel cần vá)",
                    mask_modes,
                    index=mask_modes.index(cur_mode),
                    format_func=lambda m: {
                        "random_50": "Mất ngẫu nhiên 50% (Hình 3, 8)",
                        "lorem": "Mặt nạ chữ Lorem (Hình 1)",
                        "lolcat": "Mặt nạ chữ Lolcat (Hình 3)",
                        "random_custom": "Tỷ lệ mất tùy chỉnh (*)",
                        "rect": "Hộp chữ nhật (*)",
                        "custom_draw": "Tự vẽ / tải mặt nạ (*)",
                    }[m],
                    key="exp_inp_mode_ui",
                )
                st.session_state["exp_inp_mode"] = mask_mode

                c1, c2 = st.columns(2)
                with c1:
                    mask_seed = st.number_input(
                        "Seed mặt nạ (đổi → vị trí khác)",
                        min_value=0,
                        max_value=999999,
                        value=1234,
                        step=1,
                        key="exp_inp_seed_ui",
                    )
                with c2:
                    sigma_y = st.number_input(
                        r"Nhiễu $\sigma_y$ (0 = sạch)",
                        min_value=0.0,
                        max_value=0.5,
                        value=float(st.session_state.get("exp_sigma_y", 0.0)),
                        step=0.01,
                        format="%.3f",
                        key="exp_sigma_y_ui_inp",
                    )
                    st.session_state["exp_sigma_y"] = sigma_y

                missing_ratio = 0.5
                rect_x, rect_y, rect_w, rect_h = image_size // 4, image_size // 4, image_size // 2, image_size // 2
                if mask_mode == "random_custom":
                    missing_ratio = st.slider(
                        "Tỷ lệ mất (tăng → khó vá hơn)",
                        0.05,
                        0.90,
                        0.70,
                        0.05,
                        key="exp_inp_ratio_slider",
                    )
                elif mask_mode == "rect":
                    rc1, rc2, rc3, rc4 = st.columns(4)
                    rect_x = rc1.number_input("$x_0$", 0, image_size - 2, image_size // 4, key="exp_rect_x")
                    rect_y = rc2.number_input("$y_0$", 0, image_size - 2, image_size // 4, key="exp_rect_y")
                    rect_w = rc3.number_input("Rộng $w$", 2, image_size, image_size // 2, key="exp_rect_w")
                    rect_h = rc4.number_input("Cao $h$", 2, image_size, image_size // 2, key="exp_rect_h")

                baseline_interp = st.checkbox(
                    "Đối chứng vá nội suy (*) (tắt → giữ vùng che đen)",
                    value=True,
                    key="exp_inp_base_interp",
                )
                task_params = {
                    "mask_mode": mask_mode,
                    "missing_ratio": float(missing_ratio),
                    "mask_seed": int(mask_seed),
                    "rect_x": int(rect_x),
                    "rect_y": int(rect_y),
                    "rect_w": int(rect_w),
                    "rect_h": int(rect_h),
                    "sigma_y": float(sigma_y),
                    "baseline_inpaint_interp": bool(baseline_interp),
                }

            elif task_id == "color":
                c1, c2 = st.columns(2)
                with c1:
                    num_seeds = st.slider(
                        "Số phương án màu (chạy nhiều seed)",
                        min_value=1,
                        max_value=6,
                        value=int(st.session_state.get("exp_color_seeds", 4)),
                        step=1,
                        key="exp_color_seeds_ui",
                        help="Chạy nhiều seed trên cùng 1 ảnh xám để xem các cách tô màu khác nhau.",
                    )
                    st.session_state["exp_color_seeds"] = num_seeds
                with c2:
                    sigma_y = st.number_input(
                        r"Nhiễu $\sigma_y$ (0 = sạch)",
                        min_value=0.0,
                        max_value=0.5,
                        value=float(st.session_state.get("exp_sigma_y", 0.0)),
                        step=0.01,
                        format="%.3f",
                        key="exp_sigma_y_ui_color",
                    )
                    st.session_state["exp_sigma_y"] = sigma_y
                task_params = {"sigma_y": float(sigma_y), "num_seeds": int(num_seeds)}

            elif task_id == "deno":
                cur_sy = float(st.session_state.get("exp_sigma_y", 0.75))
                sigma_y = st.number_input(
                    r"Nhiễu $\sigma_y$ trên $[0, 1]$ (tăng → nhiễu mạnh hơn)",
                    min_value=0.01,
                    max_value=1.50,
                    value=cur_sy if cur_sy > 0 else 0.75,
                    step=0.05,
                    format="%.3f",
                    key="exp_sigma_y_ui_deno",
                    help="Độ lệch chuẩn nhiễu cộng trên miền ảnh [0, 1]. Hình 15 dùng 0.75.",
                )
                st.session_state["exp_sigma_y"] = sigma_y
                st.caption(rf"Miền cường độ: $[0, 1] \leftrightarrow [-1, 1]$ ($\sigma_0 = 2\sigma_y = {2.0 * sigma_y:.2f}$).")
                task_params = {"sigma_y": float(sigma_y)}

            elif task_id == "cs":
                c1, c2 = st.columns(2)
                with c1:
                    keep_pct = st.slider(
                        "Hệ số giữ % (giảm → nén mạnh hơn)",
                        min_value=5,
                        max_value=75,
                        value=int(round(float(st.session_state.get("exp_cs_keep_ratio", 0.50)) * 100)),
                        step=5,
                        key="exp_cs_keep_pct_ui",
                    )
                    keep_ratio = keep_pct / 100.0
                    st.session_state["exp_cs_keep_ratio"] = keep_ratio
                with c2:
                    perm_seed = st.number_input(
                        "Seed nén (đổi → mẫu đo khác)",
                        min_value=0,
                        max_value=999999,
                        value=1234,
                        step=1,
                        key="exp_cs_perm_seed",
                    )
                sigma_y = st.number_input(
                    r"Nhiễu $\sigma_y$ (0 = sạch)",
                    min_value=0.0,
                    max_value=0.5,
                    value=float(st.session_state.get("exp_sigma_y", 0.0)),
                    step=0.01,
                    format="%.3f",
                    key="exp_sigma_y_ui_cs",
                )
                st.session_state["exp_sigma_y"] = sigma_y
                task_params = {"keep_ratio": float(keep_ratio), "perm_seed": int(perm_seed), "sigma_y": float(sigma_y)}

            # Populate ONE clean provenance line right below task selector
            t_src_label, t_src_kind, t_src_note = get_task_provenance(task_id, task_params)
            with provenance_slot:
                pb1, pb2 = st.columns([0.95, 2.05], vertical_alignment="center")
                with pb1:
                    st.markdown(_badge_html(t_src_label, t_src_kind), unsafe_allow_html=True)
                with pb2:
                    st.caption(t_src_note)

    # ── CARD ②: VISUAL-FIRST INPUT IMAGES & LIVE x -> y PREVIEW ──────────────
    with col_right:
        with st.container(border=True):
            st.markdown("#### ② Ảnh mẫu & Xem trước")
            source_options = ["🖼️ Test/ (3k FFHQ)", "📂 Thư mục ngoài", "📁 Tải lên"]
            if os.path.isdir(degraded_base_dir):
                source_options.insert(1, "📦 Ảnh lỗi sẵn")

            input_source = st.radio(
                "Nguồn ảnh",
                source_options,
                horizontal=True,
                key="exp_input_source_radio",
                label_visibility="collapsed",
            )

            picker_slot = st.container()
            preview_box = st.container()

            default_sim_idx = 1 if "lỗi sẵn" in input_source else 0
            is_folder_source = ("Test/" in input_source and os.path.isdir(test_dir)) or ("Thư mục ngoài" in input_source)
            with st.expander("⚙️ Nâng cao: Nhiều ảnh · Batch · KID/FID · Seed", expanded=False):
                eval_scope = "1 ảnh"
                if is_folder_source:
                    eval_scope = st.radio(
                        "Phạm vi đánh giá (nhiều ảnh → tính PSNR/SSIM TB + KID/FID)",
                        ["1 ảnh", "Tập nhiều ảnh (2 → 3.000+)"],
                        horizontal=True,
                        key="exp_eval_scope_radio",
                    )
                sim_choice = st.radio(
                    "Chế độ đo (Mô phỏng → có PSNR/SSIM/KID/FID)",
                    ["Mô phỏng chuẩn", "Khôi phục trực tiếp"],
                    index=default_sim_idx,
                    horizontal=True,
                    key=f"exp_sim_mode_{input_source}",
                    help="Mô phỏng: tự tạo 1 phép đo y chung để chấm PSNR/SSIM/KID/FID. Trực tiếp: dùng ảnh đã hư tổn sẵn.",
                )
                center_crop_square = st.checkbox(
                    "Cắt vuông tâm (center-crop) trước khi resize về 64×64",
                    value=("Thư mục ngoài" in input_source),
                    key=f"exp_center_crop_{input_source}",
                    help="Bật khi đánh giá tập chữ nhật như CelebA (178×218) để tránh méo tỷ lệ khuôn mặt.",
                )
                b1, b2 = st.columns(2)
                batch_size = b1.selectbox(
                    "Batch size (tăng → nhanh hơn)",
                    [1, 4, 8, 16, 32],
                    index=2,
                    key="exp_batch_size_ui",
                    help="Xử lý song song nhiều ảnh cùng toán tử H khi đánh giá tập lớn.",
                )
                preview_limit = b2.number_input(
                    "Số ảnh hiện lưới preview",
                    min_value=1,
                    max_value=24,
                    value=8,
                    step=1,
                    key="exp_preview_limit_ui",
                    help="Giới hạn số ảnh vẽ lên giao diện & PNG khi chạy hàng trăm/nghìn ảnh (chỉ số vẫn tính đủ 100%).",
                )
                s1, s2 = st.columns(2)
                meas_seed = s1.number_input(
                    "Seed đo (đổi → nhiễu khác)",
                    min_value=0,
                    max_value=999999,
                    value=1234,
                    step=1,
                    key="exp_meas_seed",
                )
                sampler_seed = s2.number_input(
                    "Seed chạy (đổi → kết quả khác)",
                    min_value=0,
                    max_value=999999,
                    value=1234,
                    step=1,
                    key="exp_sampler_seed",
                )
            is_simulate = "Mô phỏng" in sim_choice

            # Lazy list of (image_name, file_path_or_PIL_Image) so 3,000-image selection has 0ms UI lag
            selected_items: List[Tuple[str, Any]] = []
            dataset_source_label = ctx.dataset_label
            valid_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

            with picker_slot:
                if "lỗi sẵn" in input_source and os.path.isdir(degraded_base_dir):
                    subfolders = sorted([f for f in os.listdir(degraded_base_dir) if os.path.isdir(os.path.join(degraded_base_dir, f))])
                    sf1, sf2 = st.columns(2)
                    sel_folder = sf1.selectbox("Thư mục lỗi", subfolders, index=0, key="exp_deg_folder_sel")
                    folder_path = os.path.join(degraded_base_dir, sel_folder)
                    deg_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(valid_exts)])
                    sel_deg_file = sf2.selectbox("Ảnh", deg_files, index=0, key="exp_deg_file_sel")
                    selected_items = [(f"{sel_folder}/{sel_deg_file}", os.path.join(folder_path, sel_deg_file))]
                    dataset_source_label = f"Test_Degraded/{sel_folder} ({image_size}×{image_size})"

                elif is_folder_source:
                    if "Thư mục ngoài" in input_source:
                        ext_dir = st.text_input(
                            "Đường dẫn thư mục ảnh (vd. CelebA / CelebA-HQ)",
                            value="",
                            key="exp_external_dir_path",
                            placeholder="/path/to/celeba_hq_64",
                            help="Hỗ trợ đánh giá chéo tập dữ liệu (cross-dataset) như CelebA-HQ hoặc CelebA trên cùng mô hình 64×64.",
                        ).strip()
                        active_dir = ext_dir if (ext_dir and os.path.isdir(ext_dir)) else ""
                        if ext_dir and not active_dir:
                            st.error("❌ Không tìm thấy thư mục. Kiểm tra lại đường dẫn tuyệt đối.")
                        dir_tag = os.path.basename(active_dir.rstrip("/")) if active_dir else "Ngoài"
                    else:
                        active_dir = test_dir
                        dir_tag = "Test/ (FFHQ)"

                    if active_dir:
                        all_imgs = sorted([f for f in os.listdir(active_dir) if f.lower().endswith(valid_exts)])
                        total_avail = len(all_imgs)
                        dataset_source_label = f"{dir_tag} ({total_avail:,} ảnh · {image_size}×{image_size})"
                        if total_avail == 0:
                            st.warning("⚠️ Thư mục không có ảnh (.png/.jpg/.webp/.bmp).")
                        elif "Tập nhiều ảnh" in eval_scope:
                            quick_opts = [q for q in [10, 50, 100, 500, 1000] if q < total_avail] + [total_avail]
                            q_labels = {
                                q: (
                                    f"Toàn tập ({q:,} ảnh)"
                                    if q == total_avail
                                    else (f"{q:,} ảnh (chuẩn KID paper)" if q == 1000 else f"{q:,} ảnh")
                                )
                                for q in quick_opts
                            }
                            qc1, qc2 = st.columns([1.4, 1.0])
                            quick_pick = qc1.selectbox(
                                "Chọn nhanh cỡ mẫu",
                                ["Tùy chỉnh"] + quick_opts,
                                index=1 if len(quick_opts) >= 1 else 0,
                                format_func=lambda x: x if isinstance(x, str) else q_labels[x],
                                key=f"exp_quick_n_{dir_tag}",
                            )
                            if isinstance(quick_pick, int):
                                n_sub = quick_pick
                            else:
                                n_sub = int(
                                    qc2.number_input(
                                        f"Số ảnh (2–{total_avail:,})",
                                        min_value=2,
                                        max_value=total_avail,
                                        value=min(50, total_avail),
                                        step=1,
                                        key=f"exp_custom_n_{dir_tag}",
                                    )
                                )
                            sc1, sc2 = st.columns(2)
                            sample_mode = sc1.selectbox(
                                "Cách lấy mẫu",
                                ["Liên tiếp", "Ngẫu nhiên (cố định seed)"],
                                index=0,
                                key=f"exp_sample_mode_{dir_tag}",
                            )
                            if sample_mode == "Liên tiếp":
                                start_idx = int(
                                    sc2.number_input(
                                        "Từ vị trí",
                                        min_value=0,
                                        max_value=max(0, total_avail - n_sub),
                                        value=0,
                                        step=1,
                                        key=f"exp_subset_start_{dir_tag}",
                                    )
                                )
                                chosen_files = all_imgs[start_idx : start_idx + n_sub]
                            else:
                                samp_seed = int(
                                    sc2.number_input("Seed lấy mẫu", 0, 999999, 1234, step=1, key=f"exp_samp_seed_{dir_tag}")
                                )
                                rng = np.random.default_rng(samp_seed)
                                idxs = sorted(rng.choice(total_avail, size=n_sub, replace=False).tolist())
                                chosen_files = [all_imgs[i] for i in idxs]

                            selected_items = [(fn, os.path.join(active_dir, fn)) for fn in chosen_files]
                            head_txt = ", ".join(chosen_files[:4]) + (" ..." if len(chosen_files) > 4 else "")
                            st.caption(f"Đã chọn **{len(chosen_files):,} / {total_avail:,}** ảnh (`{head_txt}`).")
                        else:
                            pool = all_imgs[:500]
                            cs1, cs2 = st.columns([2.8, 1.1], vertical_alignment="bottom")
                            with cs1:
                                sel_file = st.selectbox(f"Ảnh khuôn mặt ({dir_tag})", pool, index=0, key=f"exp_single_img_sel_{dir_tag}")
                            with cs2:
                                if st.button("🎲 Đổi", width="stretch", key=f"exp_rand_img_btn_{dir_tag}"):
                                    st.session_state[f"exp_single_img_sel_{dir_tag}"] = str(np.random.choice(pool))
                                    st.rerun()
                            selected_items = [(sel_file, os.path.join(active_dir, sel_file))]
                else:
                    uploaded_files = st.file_uploader(
                        "Tải 1 hoặc nhiều ảnh",
                        type=["png", "jpg", "jpeg", "webp", "bmp"],
                        accept_multiple_files=True,
                        key="exp_file_uploader",
                    )
                    if uploaded_files:
                        for uf in uploaded_files:
                            p_img = _load_pil_face(Image.open(uf), image_size, center_crop_square)
                            selected_items.append((uf.name, p_img))
                        dataset_source_label = f"Tải lên ({len(selected_items)} ảnh · {image_size}×{image_size})"

            if not selected_items:
                st.warning("⚠️ Vui lòng chọn thư mục hợp lệ hoặc tải lên ít nhất một ảnh.")
                return

            primary_name, primary_src = selected_items[0]
            primary_pil = _load_pil_face(primary_src, image_size, center_crop_square)

            # Custom mask painter when Inpainting -> custom_draw
            if task_id == "inpainting" and task_params.get("mask_mode") == "custom_draw":
                with preview_box:
                    st.markdown("**🖌️ Vẽ vùng cần vá (*)**")
                    mask_state_key = f"exp_drawn_mask_{image_size}"
                    if mask_state_key not in st.session_state:
                        init_m = np.ones((image_size, image_size), dtype=np.uint8)
                        q = image_size // 4
                        init_m[q : 3 * q, q : 3 * q] = 0
                        st.session_state[mask_state_key] = init_m

                    painter = _get_mask_painter()
                    if painter is not None:
                        res_draw = painter(
                            data={
                                "img_b64": _pil_b64(primary_pil),
                                "grid_n": image_size,
                                "display_size": 208,
                                "init_mask": st.session_state[mask_state_key].reshape(-1).tolist(),
                            },
                            key=f"mask_painter_{image_size}_{primary_name}",
                            on_drawn_mask_change=lambda: None,
                        )
                        drawn_val = getattr(res_draw, "drawn_mask", None) if res_draw is not None else None
                        if isinstance(drawn_val, dict) and "flat" in drawn_val:
                            if st.session_state.get("mask_painter_ts") != drawn_val.get("ts"):
                                st.session_state["mask_painter_ts"] = drawn_val.get("ts")
                                st.session_state[mask_state_key] = np.array(drawn_val["flat"], dtype=np.uint8).reshape(image_size, image_size)
                                st.rerun()

                    up_mask = st.file_uploader("Hoặc tải mặt nạ (PNG/NPY)", type=["png", "npy"], key="exp_custom_mask_upload")
                    if up_mask is not None:
                        if up_mask.name.endswith(".npy"):
                            arr_u = np.load(up_mask)
                            arr_u = arr_u[:, :, 0] if arr_u.ndim == 3 else arr_u
                            arr_u = (arr_u > 0).astype(np.uint8)
                        else:
                            im_u = Image.open(up_mask).convert("L").resize((image_size, image_size), Image.NEAREST)
                            arr_u = (np.array(im_u) > 127).astype(np.uint8)
                        st.session_state[mask_state_key] = arr_u
                    custom_mask_np = st.session_state[mask_state_key]

    # Build live shared measurement for primary image
    primary_tensor_01 = transforms.ToTensor()(primary_pil).unsqueeze(0).to(device)
    inferred_mask = _infer_inp_mask_from_degraded(primary_tensor_01) if (task_id == "inpainting" and not is_simulate and custom_mask_np is None) else None
    effective_mask = custom_mask_np if custom_mask_np is not None else inferred_mask

    preview_meas = create_shared_measurement(
        clean_01=primary_tensor_01,
        image_name=primary_name,
        task_id=task_id,
        task_params=task_params,
        config=config,
        device=device,
        measurement_seed=int(meas_seed),
        custom_mask=effective_mask,
        simulate=is_simulate,
    )

    # Render live x -> y preview cleanly INSIDE Card ② (above the advanced expander!)
    if not (task_id == "inpainting" and task_params.get("mask_mode") == "custom_draw"):
        with preview_box:
            pv1, pv2 = st.columns(2)
            with pv1:
                st.image(primary_pil.resize((156, 156), Image.NEAREST), caption=r"Ảnh gốc $x$", width=156)
            with pv2:
                st.image(
                    tensor01_to_pil(preview_meas.display_degraded_01).resize((156, 156), Image.NEAREST),
                    caption=r"Phép đo $y = Hx + z$",
                    width=156,
                )

    # ── STEP 3: METHOD COMPATIBILITY CARD + HYPERPARAMETERS + RUN BUTTON ─────
    with st.container(border=True):
        st.markdown("#### ③ Chọn phương pháp & Chạy")

        with st.expander("⚙️ Chỉnh siêu tham số thuật toán (mặc định theo paper)", expanded=False):
            hp1, hp2, hp3, hp4 = st.columns(4)
            with hp1:
                st.markdown("**DDRM / DDRM-CC**")
                ddrm_steps = st.selectbox(
                    "Số bước (tăng → sát hơn, chậm hơn)",
                    [20, 100, 10, 50],
                    index=[20, 100, 10, 50].index(int(st.session_state.get("exp_ddrm_steps", 20))) if int(st.session_state.get("exp_ddrm_steps", 20)) in [20, 100, 10, 50] else 0,
                    format_func=lambda s: {20: "20 bước (Paper)", 100: "100 bước (Bảng 5–6)", 10: "10 bước (*)", 50: "50 bước (*)"}[s],
                    key="exp_ddrm_steps_ui",
                )
                st.session_state["exp_ddrm_steps"] = ddrm_steps
                ddrm_theorem32 = st.checkbox(
                    "Lịch Định lý 3.2 (η=1, η_b thích ứng)",
                    value=False,
                    key="exp_ddrm_th32_ui",
                    help="Định lý 3.2: η=1 và η_b(t, s_i) = 2σ_t²/(σ_t² + σ_y²/s_i²) để ELBO tương đương DDPM/DDIM (lưu ý: khi σ_y=0 thì η_b=2).",
                )
                ddrm_eta = st.number_input(
                    r"$\eta$ (tăng → ngẫu nhiên & nét hơn)",
                    0.0,
                    1.0,
                    0.85,
                    0.05,
                    disabled=ddrm_theorem32,
                    key="exp_ddrm_eta_ui",
                    help="0 = tất định; chuẩn paper = 0.85.",
                )
                ddrm_etaB = st.number_input(
                    r"$\eta_b$ (tăng → bám sát $y$ hơn)",
                    0.0,
                    1.0,
                    1.0,
                    0.05,
                    disabled=ddrm_theorem32,
                    key="exp_ddrm_etaB_ui",
                    help="Mức tin cậy phép đo y; chuẩn paper = 1.0.",
                )
                compare_ddrm_alt = st.selectbox(
                    "So thêm mốc bước",
                    ["Không", "Thêm DDRM-100 (Bảng 5–6)", "Thêm DDRM-10 (*)"],
                    index=0,
                    key="exp_ddrm_alt_steps",
                )
            with hp2:
                st.markdown("**RED-SD**")
                default_red = int(st.session_state.get("exp_red_steps", 100 if task_id.startswith("sr") else 500))
                if default_red not in (20, 100, 500):
                    default_red = 100 if task_id.startswith("sr") else 500
                red_steps = st.selectbox(
                    "Số vòng (tăng → nét hơn, lâu hơn)",
                    [20, 100, 500],
                    index=[20, 100, 500].index(default_red),
                    format_func=lambda s: f"{s} vòng" + (" (Paper SR)" if s == 100 else (" (Paper mờ)" if s == 500 else " (Nhanh)")),
                    key=f"exp_red_steps_ui_{task_id}",
                )
                red_lam = st.number_input(
                    r"$\lambda$ (tăng → ảnh mịn hơn)",
                    min_value=1.0,
                    max_value=5000.0,
                    value=500.0,
                    step=50.0,
                    key="exp_red_lam_ui",
                    help="Hệ số chính quy hóa denoiser (chuẩn paper = 500). Lặp trên kênh sáng Y, giữ nguyên Cb/Cr.",
                )
                st.caption(r"Dùng denoiser $t=0$ trên kênh $Y$, giữ $Cb, Cr$.")
            with hp3:
                st.markdown("**SNIPS**")
                snips_steps = st.selectbox(
                    "Số mốc (giảm → chạy thử nhanh)",
                    [1000, 200, 100],
                    index=0,
                    format_func=lambda s: "1000 mốc (Paper)" if s == 1000 else f"{s} mốc (* nhanh)",
                    key="exp_snips_steps_ui",
                )
                snips_tau = st.number_input(
                    r"$\tau$ (tăng → lặp kỹ & chậm hơn)",
                    min_value=1,
                    max_value=5,
                    value=1,
                    step=1,
                    key="exp_snips_tau_ui",
                    help="Số bước Langevin mỗi mốc nhiễu (chuẩn paper = 1).",
                )
                snips_c = st.number_input(
                    r"$c$ (tăng → bước nhảy lớn hơn)",
                    min_value=0.05,
                    max_value=1.0,
                    value=0.67,
                    step=0.05,
                    key="exp_snips_c_ui",
                    help="Cỡ bước Langevin (chuẩn paper = 0.67).",
                )
            with hp4:
                st.markdown("**ILVR (Phụ lục H)**")
                ilvr_steps = st.selectbox(
                    "Bước ILVR (tăng → mượt hơn)",
                    [20, 100, 250],
                    index=0,
                    format_func=lambda s: {20: "20 bước (Phụ lục H)", 100: "100 bước (*)", 250: "250 bước (ILVR gốc)"}[s],
                    key="exp_ilvr_steps_ui",
                    help="Phụ lục H: ILVR ≡ DDRM với η = η_b = 1, σ_y = 0 (bản gốc Choi et al. 2021 dùng 250 bước).",
                )
                dgp_steps = 1500
                st.caption("DGP đang khóa chờ checkpoint GAN 64×64 đủ (G + D) + Discriminator loss.")

        method_params = {
            "ddrm_steps": int(ddrm_steps),
            "ddrm_eta": float(ddrm_eta),
            "ddrm_etaB": float(ddrm_etaB),
            "ddrm_theorem32": bool(ddrm_theorem32),
            "red_steps": int(red_steps),
            "red_lambda": float(red_lam),
            "snips_steps": int(snips_steps),
            "snips_tau": int(snips_tau),
            "snips_c": float(snips_c),
            "dgp_steps": int(dgp_steps),
            "ilvr_steps": int(ilvr_steps),
        }

        ordered_methods = get_ordered_methods_for_task(task_id, include_extensions=True)
        specs = [evaluate_combination(task_id, task_params, mid, method_params, ctx) for mid in ordered_methods]
        runnable_specs = [sp for sp in specs if sp.status == STATUS_RUNNABLE]
        blocked_specs = [sp for sp in specs if sp.status != STATUS_RUNNABLE]

        selected_method_ids: List[str] = []
        spec_by_id: Dict[str, Any] = {sp.method_id: sp for sp in specs}

        # Clean interactive checklist ONLY for runnable methods (zero dead checkboxes!)
        if runnable_specs:
            hdr = st.columns([0.55, 2.35, 1.4, 1.7])
            hdr[0].markdown("**Chọn**")
            hdr[1].markdown("**Phương pháp sẵn sàng**")
            hdr[2].markdown("**Nguồn**")
            hdr[3].markdown("**Mốc Paper**")

            for sp in runnable_specs:
                row_cols = st.columns([0.55, 2.35, 1.4, 1.7], vertical_alignment="center")
                chk_key = f"exp_chk_{task_id}_{sp.method_id}"
                with row_cols[0]:
                    checked = st.checkbox(
                        " ",
                        value=sp.default_checked,
                        key=chk_key,
                        label_visibility="collapsed",
                    )
                    if checked:
                        selected_method_ids.append(sp.method_id)
                with row_cols[1]:
                    extra_note = f' <span style="font-size:11.5px;color:#64748B;">· {sp.status_reason}</span>' if sp.status_reason not in ("Sẵn sàng", "0 NFEs") else ""
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">'
                        f'<span style="font-size:13.5px;font-weight:700;color:#0F172A;">{sp.display_name}</span>'
                        f'{_status_badge_html(sp.status)}{extra_note}</div>',
                        unsafe_allow_html=True,
                    )
                with row_cols[2]:
                    st.markdown(_badge_html(sp.source_label, sp.source_kind), unsafe_allow_html=True)
                with row_cols[3]:
                    if sp.paper_ref is not None:
                        p_psnr = sp.paper_ref.get("psnr")
                        p_ssim = sp.paper_ref.get("ssim")
                        ssim_txt = f" / {p_ssim:.2f}" if p_ssim is not None else ""
                        st.markdown(
                            f'<span style="font-size:12px;color:#1E3A8A;font-weight:600;">'
                            f'{sp.paper_ref_table}: {p_psnr:.2f} dB{ssim_txt}</span>',
                            unsafe_allow_html=True,
                        )
                    elif sp.source_kind == "paper_figure":
                        st.markdown('<span style="font-size:12px;color:#047857;">Định tính</span>', unsafe_allow_html=True)
                    else:
                        st.markdown('<span style="font-size:12px;color:#94A3B8;">—</span>', unsafe_allow_html=True)

        # Compact muted summary for unavailable methods (exact status + reason, zero clutter)
        if blocked_specs:
            blocked_rows_html = ""
            for sp in blocked_specs:
                ref_part = ""
                if sp.paper_ref is not None:
                    p_psnr = sp.paper_ref.get("psnr")
                    ref_part = f' <span style="color:#64748B;">({sp.paper_ref_table}: {p_psnr:.2f} dB)</span>'
                blocked_rows_html += (
                    f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:3px 0;font-size:12px;color:#475569;">'
                    f'<span style="font-weight:700;color:#334155;min-width:155px;">{sp.display_name}</span>'
                    f'{_status_badge_html(sp.status)}'
                    f'<span>{sp.status_reason}{ref_part}</span>'
                    f'</div>'
                )
            st.markdown(
                f"""
                <div style="background:#F8FAFC;border:1px dashed #CBD5E1;border-radius:10px;padding:8px 12px;margin-top:8px;">
                    <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:#64748B;margin-bottom:4px;">
                        Chưa chạy ngay được ({len(blocked_specs)})
                    </div>
                    {blocked_rows_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

        n_selected = len(selected_items)
        can_dist = is_simulate and n_selected >= MIN_IMAGES_FOR_KID
        dist_help = (
            f"Tính KID (×10³) khi N ≥ {MIN_IMAGES_FOR_KID} và FID khi N ≥ {MIN_IMAGES_FOR_FID} "
            f"bằng đúng `torch-fidelity` (TF Inception-v3) như paper DDRM."
        )
        enable_dist_metrics = st.checkbox(
            f"📏 Tính KID (×10³) & FID chuẩn `torch-fidelity` ({'sẵn sàng' if can_dist else f'cần ≥ {MIN_IMAGES_FOR_KID} ảnh mô phỏng'})",
            value=can_dist,
            disabled=not can_dist,
            key="exp_enable_dist_metrics",
            help=dist_help,
        )

        if "snips" in selected_method_ids and int(snips_steps) >= 1000 and ctx.device == "cpu" and n_selected > 1:
            st.warning(f"⏱️ SNIPS 1000 mốc trên CPU cho {n_selected:,} ảnh sẽ chạy lâu — nên chọn MPS/CUDA ở Sidebar hoặc giảm số mốc thử nhanh.")

        st.write("")
        run_btn = st.button(
            f"🚀 Chạy đánh giá ({len(selected_method_ids)} phương pháp · {n_selected:,} ảnh · batch {int(batch_size)})",
            type="primary",
            width="stretch",
            disabled=len(selected_method_ids) == 0,
            key="exp_run_eval_btn",
        )

    # ── RUN FAIR SINGLE-MEASUREMENT EVALUATION (BATCHED + TORCH-FIDELITY) ────
    if run_btn:
        exec_plan: List[Dict[str, Any]] = []
        for mid in selected_method_ids:
            sp = spec_by_id[mid]
            if task_id == "color" and mid == "ddrm" and int(task_params.get("num_seeds", 1)) > 1:
                for s_i in range(int(task_params["num_seeds"])):
                    seed_i = int(sampler_seed) + s_i
                    exec_plan.append({
                        "method_id": "ddrm",
                        "run_key": f"ddrm_seed{seed_i}",
                        "display_name": f"DDRM ({ddrm_steps}b · seed {seed_i})",
                        "spec": sp,
                        "seed": seed_i,
                        "ddrm_steps": int(ddrm_steps),
                        "is_color_variant": True,
                    })
            else:
                exec_plan.append({
                    "method_id": mid,
                    "run_key": mid,
                    "display_name": sp.display_name,
                    "spec": sp,
                    "seed": int(sampler_seed),
                    "ddrm_steps": int(ddrm_steps),
                    "is_color_variant": False,
                })

            if mid == "ddrm" and compare_ddrm_alt != "Không":
                alt_s = 100 if "100" in compare_ddrm_alt else 10
                if alt_s != int(ddrm_steps):
                    alt_mp = dict(method_params)
                    alt_mp["ddrm_steps"] = alt_s
                    alt_sp = evaluate_combination(task_id, task_params, "ddrm", alt_mp, ctx)
                    exec_plan.append({
                        "method_id": "ddrm",
                        "run_key": f"ddrm_{alt_s}",
                        "display_name": alt_sp.display_name,
                        "spec": alt_sp,
                        "seed": int(sampler_seed),
                        "ddrm_steps": alt_s,
                        "is_color_variant": False,
                    })

        cc_model, cc_cls_fn = None, None
        if any(item["method_id"] == "ddrm_cc" for item in exec_plan):
            with st.spinner("Đang nạp mô hình DDRM-CC..."):
                cc_model, cc_cls_fn = load_cc_model_cached(
                    ctx.cc_image_size,
                    ctx.cc_ckpt_path,
                    ctx.cc_classifier_path,
                    extra_ckpt_cfg["cc_scale"],
                    ctx.device,
                )

        pbar = st.progress(0.0)
        status_box = st.empty()
        n_total_imgs = len(selected_items)
        eff_batch = max(1, min(int(batch_size), n_total_imgs))
        can_share_op = is_simulate or (task_id != "inpainting")
        shared_op = (
            build_task_operator(
                task_id, task_params, config.data.channels, image_size, device, custom_mask=effective_mask
            )
            if can_share_op
            else None
        )
        if not can_share_op:
            eff_batch = 1

        run_dist = bool(enable_dist_metrics and is_simulate and n_total_imgs >= MIN_IMAGES_FOR_KID)
        total_chunks = (n_total_imgs + eff_batch - 1) // eff_batch
        total_units = total_chunks * len(exec_plan) + (len(exec_plan) if run_dist else 0)
        done_units = 0

        records: List[Dict[str, Any]] = []
        image_rows: List[Dict[str, Any]] = []
        color_gallery: Dict[str, List[Dict[str, Any]]] = {}
        dist_metrics_by_display: Dict[str, Dict[str, Any]] = {}
        actual_cond_str = f"{dataset_source_label} · {ctx.diffusion_ckpt_label} · {ctx.device.upper()}"

        try:
            with tempfile.TemporaryDirectory(prefix="ddrm_eval_stream_") as stream_root:
                orig_png_dir = os.path.join(stream_root, "orig")
                job_png_dirs: Dict[str, str] = {}
                if run_dist:
                    os.makedirs(orig_png_dir, exist_ok=True)
                    for j_i, job in enumerate(exec_plan):
                        d_j = os.path.join(stream_root, f"m_{j_i:02d}")
                        os.makedirs(d_j, exist_ok=True)
                        job_png_dirs[job["run_key"]] = d_j

                for chunk_start in range(0, n_total_imgs, eff_batch):
                    chunk_items = selected_items[chunk_start : chunk_start + eff_batch]
                    chunk_pils: List[Image.Image] = []
                    chunk_meas: List[SharedMeasurement] = []
                    chunk_row_entries: List[Optional[Dict[str, Any]]] = []

                    for loc_idx, (img_name, img_src) in enumerate(chunk_items):
                        g_idx = chunk_start + loc_idx
                        img_pil = _load_pil_face(img_src, image_size, center_crop_square)
                        chunk_pils.append(img_pil)
                        img_t01 = transforms.ToTensor()(img_pil).unsqueeze(0).to(device)
                        img_mask = custom_mask_np
                        if task_id == "inpainting" and not is_simulate and img_mask is None:
                            img_mask = _infer_inp_mask_from_degraded(img_t01)

                        sm = create_shared_measurement(
                            clean_01=img_t01,
                            image_name=img_name,
                            task_id=task_id,
                            task_params=task_params,
                            config=config,
                            device=device,
                            measurement_seed=int(meas_seed) + g_idx,
                            custom_mask=img_mask,
                            simulate=is_simulate,
                            precomputed_operator=shared_op,
                        )
                        chunk_meas.append(sm)
                        if run_dist:
                            _save_tensor01_png(sm.clean_01, os.path.join(orig_png_dir, f"{g_idx:06d}.png"))

                        if g_idx < int(preview_limit):
                            re_dict: Dict[str, Any] = {
                                "image_name": img_name,
                                "orig_pil": img_pil if is_simulate else None,
                                "deg_pil": tensor01_to_pil(sm.display_degraded_01),
                                "method_entries": [],
                            }
                            chunk_row_entries.append(re_dict)
                            color_gallery[img_name] = []
                        else:
                            chunk_row_entries.append(None)

                    for job in exec_plan:
                        mid = job["method_id"]
                        sp = job["spec"]
                        job_seed = int(job["seed"]) + chunk_start
                        batch_lbl = (
                            f"Ảnh {chunk_start + 1}–{chunk_start + len(chunk_items)}/{n_total_imgs}"
                            if len(chunk_items) > 1
                            else f"Ảnh {chunk_start + 1}/{n_total_imgs} (`{chunk_items[0][0]}`)"
                        )
                        status_box.info(f"⏳ {batch_lbl} · **{job['display_name']}**...")

                        def _cb(step_i: int, step_n: int, _base=done_units, _tot=total_units, _lbl=job["display_name"], _bl=batch_lbl):
                            frac = (_base + (step_i / max(1, step_n))) / max(1, _tot)
                            pbar.progress(min(1.0, frac))
                            status_box.info(f"⏳ {_bl} · **{_lbl}**: bước {step_i}/{step_n}")

                        if mid == "baseline":
                            mres_list = [run_baseline(m_i, config, task_params, seed=job_seed) for m_i in chunk_meas]
                            used_ckpt = "Không dùng checkpoint"
                        elif mid == "h_pinv":
                            mres_list = [run_h_pinv(m_i, config, seed=job_seed) for m_i in chunk_meas]
                            used_ckpt = "Không dùng checkpoint"
                        elif mid == "ddrm":
                            mres_list = run_ddrm_batch(
                                chunk_meas, model, config, device,
                                timesteps=job["ddrm_steps"], eta=float(ddrm_eta), etaB=float(ddrm_etaB),
                                seed=job_seed, method_id="ddrm", progress_cb=_cb,
                                theorem32_schedule=bool(ddrm_theorem32),
                            )
                            used_ckpt = os.path.basename(ctx.diffusion_ckpt_path)
                        elif mid == "ddrm_cc":
                            mres_list = run_ddrm_batch(
                                chunk_meas, cc_model, config, device,
                                timesteps=job["ddrm_steps"], eta=float(ddrm_eta), etaB=float(ddrm_etaB),
                                seed=job_seed, cls_fn=cc_cls_fn, class_label=ctx.cc_class_label,
                                method_id="ddrm_cc", progress_cb=_cb,
                                theorem32_schedule=bool(ddrm_theorem32),
                            )
                            used_ckpt = os.path.basename(ctx.cc_ckpt_path)
                        elif mid == "red_sd":
                            mres_list = run_red_sd_batch(
                                chunk_meas, model, config, device,
                                num_iters=int(red_steps), lam=float(red_lam), seed=job_seed, progress_cb=_cb,
                            )
                            used_ckpt = os.path.basename(ctx.diffusion_ckpt_path)
                        elif mid == "snips":
                            mres_list = run_snips_batch(
                                chunk_meas, model, config, device,
                                timesteps=int(snips_steps), tau=int(snips_tau), c_param=float(snips_c),
                                seed=job_seed, progress_cb=_cb,
                            )
                            used_ckpt = os.path.basename(ctx.diffusion_ckpt_path)
                        elif mid == "mmse_1step":
                            mres_list = run_mmse_1step_batch(chunk_meas, model, config, device, seed=job_seed)
                            used_ckpt = os.path.basename(ctx.diffusion_ckpt_path)
                        elif mid == "ilvr":
                            mres_list = run_ilvr_batch(
                                chunk_meas, model, config, device,
                                timesteps=int(ilvr_steps), seed=job_seed, progress_cb=_cb,
                            )
                            used_ckpt = os.path.basename(ctx.diffusion_ckpt_path)
                        else:
                            raise ValueError(f"Unsupported or locked method_id: {mid}")

                        for loc_idx, (sm, mres, row_entry) in enumerate(zip(chunk_meas, mres_list, chunk_row_entries)):
                            g_idx = chunk_start + loc_idx
                            img_name = sm.image_name
                            if run_dist:
                                _save_tensor01_png(
                                    mres.restored_01,
                                    os.path.join(job_png_dirs[job["run_key"]], f"{g_idx:06d}.png"),
                                )

                            psnr_val = compute_psnr(mres.restored_01, sm.clean_01) if is_simulate else None
                            ssim_val = compute_ssim(mres.restored_01, sm.clean_01) if is_simulate else None
                            s_per_it = round(mres.elapsed_sec / mres.nfes, 5) if mres.nfes > 0 else None

                            miss_psnr, miss_mse, miss_mae = None, None, None
                            if task_id == "inpainting" and is_simulate:
                                mm = compute_inpainting_missing_metrics(
                                    mres.restored_01, sm.clean_01, sm.op_meta["mask_np"]
                                )
                                miss_psnr, miss_mse, miss_mae = mm["missing_psnr"], mm["missing_mse"], mm["missing_mae"]

                            ref_note = sp.paper_ref_condition or sp.qualitative_only_note or "Nhóm tự đo (*)."

                            records.append({
                                "image_name": img_name,
                                "task_id": task_id,
                                "task_name": t_info["name"],
                                "H_config": sm.op_meta["summary"],
                                "method_id": mid,
                                "method_display": job["display_name"],
                                "source_label": sp.source_label,
                                "actual_condition": actual_cond_str,
                                "sigma_y_01": sm.sigma_y_01,
                                "sigma_0_m11": sm.sigma_0_m11,
                                "empirical_noise_std_01": round(sm.empirical_noise_std_01, 5),
                                "measurement_seed": sm.measurement_seed,
                                "sampler_seed": job_seed,
                                "checkpoint": used_ckpt,
                                "device": ctx.device,
                                "nfes": mres.nfes,
                                "runtime_sec": round(mres.elapsed_sec, 4),
                                "sec_per_nfe": s_per_it,
                                "psnr": round(psnr_val, 3) if psnr_val is not None else None,
                                "ssim": round(ssim_val, 4) if ssim_val is not None else None,
                                "missing_psnr_ext": round(miss_psnr, 3) if miss_psnr is not None else None,
                                "missing_mse_ext": round(miss_mse, 6) if miss_mse is not None else None,
                                "missing_mae_ext": round(miss_mae, 5) if miss_mae is not None else None,
                                "paper_ref_table": sp.paper_ref_table,
                                "paper_ref_psnr": sp.paper_ref.get("psnr") if sp.paper_ref else None,
                                "paper_ref_ssim": sp.paper_ref.get("ssim") if sp.paper_ref else None,
                                "paper_ref_kid": sp.paper_ref.get("kid") if sp.paper_ref else None,
                                "paper_ref_fid": sp.paper_ref.get("fid") if sp.paper_ref else None,
                                "paper_ref_nfes": sp.paper_ref.get("nfes") if sp.paper_ref else None,
                                "paper_ref_note": ref_note,
                            })

                            if row_entry is not None:
                                out_pil = tensor01_to_pil(mres.restored_01)
                                me_dict = {
                                    "method_id": mid,
                                    "run_key": job["run_key"],
                                    "name": job["display_name"],
                                    "source_label": sp.source_label,
                                    "source_kind": sp.source_kind,
                                    "pil": out_pil,
                                    "tensor_01": mres.restored_01.detach().cpu(),
                                    "psnr": psnr_val,
                                    "ssim": ssim_val,
                                    "missing_psnr_ext": miss_psnr,
                                    "missing_mse_ext": miss_mse,
                                    "nfes": mres.nfes,
                                    "runtime": mres.elapsed_sec,
                                    "sec_per_nfe": s_per_it,
                                    "seed": job_seed,
                                    "details": mres.details,
                                }
                                row_entry["method_entries"].append(me_dict)
                                if job["is_color_variant"]:
                                    color_gallery[img_name].append(me_dict)

                        done_units += 1
                        pbar.progress(min(1.0, done_units / max(1, total_units)))

                    for re_dict in chunk_row_entries:
                        if re_dict is not None:
                            image_rows.append(re_dict)

                # Compute exact KID x 10^3 and FID via torch-fidelity (official TF Inception-v3)
                if run_dist:
                    for job in exec_plan:
                        status_box.info(
                            f"📏 Đang tính KID/FID (`torch-fidelity`) cho **{job['display_name']}** trên {n_total_imgs:,} ảnh..."
                        )
                        dm = compute_distribution_metrics_from_dirs(
                            orig_dir=orig_png_dir,
                            rest_dir=job_png_dirs[job["run_key"]],
                            n_images=n_total_imgs,
                            use_cuda=(ctx.device == "cuda"),
                        )
                        dist_metrics_by_display[job["display_name"]] = dm
                        done_units += 1
                        pbar.progress(min(1.0, done_units / max(1, total_units)))

            status_box.success(
                f"✅ Hoàn tất {len(exec_plan)} phương pháp trên **{n_total_imgs:,} ảnh** (cùng phép đo $y_0$)."
            )

            config_payload = {
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                "actual_condition": actual_cond_str,
                "dataset_label": dataset_source_label,
                "image_size": image_size,
                "n_images": n_total_imgs,
                "batch_size": eff_batch,
                "center_crop_square": bool(center_crop_square),
                "device": ctx.device,
                "diffusion_checkpoint": ctx.diffusion_ckpt_path,
                "cc_checkpoint": ctx.cc_ckpt_path or None,
                "gan_checkpoint": ctx.gan_ckpt_path or None,
                "task_id": task_id,
                "task_name": t_info["name"],
                "task_provenance": t_src_label,
                "task_params": task_params,
                "H_summary": preview_meas.op_meta["summary"],
                "intensity_domain": {"pixel_domain": "[0, 1]", "model_domain": "[-1, 1]", "sigma_0_relation": "sigma_0 = 2 * sigma_y"},
                "ssim_protocol": "Wang et al. (2004) valid convolution (padding=0, window=11, sigma=1.5)",
                "perceptual_metrics_protocol": "torch-fidelity (TF Inception-v3)" if run_dist else "skipped",
                "distribution_metrics": dist_metrics_by_display,
                "simulate_mode": is_simulate,
                "measurement_seed": int(meas_seed),
                "sampler_seed": int(sampler_seed),
                "method_params": method_params,
                "evaluated_methods": [
                    {
                        "method_id": j["method_id"],
                        "display_name": j["display_name"],
                        "source_label": j["spec"].source_label,
                        "paper_ref_table": j["spec"].paper_ref_table,
                        "seed": j["seed"],
                    }
                    for j in exec_plan
                ],
                "images_preview": [name for name, _ in selected_items[:20]],
            }

            per_image_df = build_per_image_dataframe(records)
            summary_df = build_task_summary_dataframe(records, dist_metrics_by_display=dist_metrics_by_display)
            comp_png = build_comparison_figure_png(
                image_rows=image_rows,
                title=f"DDRM: {t_info['short']} ({t_src_label}) | N={n_total_imgs} | σ_y={float(task_params.get('sigma_y', 0.0)):.3f}",
                subtitle=f"Thực tế: {actual_cond_str} | {preview_meas.op_meta['summary']}",
                cell_size=max(128, min(image_size * zoom_factor, 192)),
            )
            zip_bytes = build_report_zip_bytes(per_image_df, summary_df, config_payload, comp_png, image_rows)

            st.session_state["ddrm_exp_run"] = {
                "task_id": task_id,
                "task_name": t_info["name"],
                "task_provenance": t_src_label,
                "task_provenance_kind": t_src_kind,
                "actual_condition": actual_cond_str,
                "n_total_imgs": n_total_imgs,
                "is_simulate": is_simulate,
                "records": records,
                "per_image_df": per_image_df,
                "summary_df": summary_df,
                "dist_metrics": dist_metrics_by_display,
                "image_rows": image_rows,
                "color_gallery": color_gallery,
                "config_payload": config_payload,
                "comp_png": comp_png,
                "zip_bytes": zip_bytes,
            }
        except Exception as exc:
            status_box.error(f"❌ Lỗi khi chạy thực nghiệm: {exc}")
            st.exception(exc)

    # ── BOTTOM CLEAN 3-TAB WORKSPACE: RESULTS | ABLATIONS & FIG 9 | H ANALYZER ─
    sub_res, sub_ab, sub_h = st.tabs([
        "📊 Kết quả & Xuất báo cáo",
        "🎛️ Ablation & Đa dạng (Bảng 3, 4 · Hình 9)",
        "🔬 Phân tích toán tử H",
    ])

    with sub_h:
        with st.container(border=True):
            _render_h_visualizer_section(preview_meas, config, zoom_factor)

    with sub_ab:
        with st.container(border=True):
            _render_ablation_and_diversity_tab(
                selected_items=selected_items,
                center_crop_square=center_crop_square,
                primary_meas=preview_meas,
                primary_pil=primary_pil,
                task_id=task_id,
                task_params=task_params,
                config=config,
                model=model,
                ctx=ctx,
                device=device,
                meas_seed=int(meas_seed),
                sampler_seed=int(sampler_seed),
                batch_size=int(batch_size),
                is_simulate=is_simulate,
                effective_mask=effective_mask,
                zoom_factor=zoom_factor,
            )

    with sub_res:
        if "ddrm_exp_run" not in st.session_state:
            st.info("👆 Chọn tác vụ và phương pháp ở trên rồi bấm **🚀 Chạy đánh giá** để xem kết quả so sánh và xuất báo cáo.")
            return

        run_data = st.session_state["ddrm_exp_run"]
        n_run_imgs = int(run_data.get("n_total_imgs", len(run_data["image_rows"])))
        st.markdown(
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px;">'
            f'<span style="font-size:15px;font-weight:800;color:#0F172A;">{run_data["task_name"]}</span>'
            f'{_badge_html(run_data["task_provenance"], run_data["task_provenance_kind"])}'
            f'<span style="font-size:12px;color:#475569;">· {run_data["actual_condition"]} · N = {n_run_imgs:,}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            "📌 Các phương pháp trong bảng được so sánh công bằng trên **cùng tập ảnh khuôn mặt 64×64 và cùng phép đo y₀** "
            "(SSIM chuẩn Wang-2004 `valid` conv; KID/FID chuẩn `torch-fidelity` khi N đủ ngưỡng). "
            "Cột mốc Paper (ImageNet 256×256) chỉ mang tính đối chiếu xu hướng vì khác độ phân giải và tỷ lệ kernel."
        )
        if not run_data["is_simulate"]:
            st.caption("ℹ️ Chế độ khôi phục trực tiếp không có ảnh gốc sạch để tính PSNR/SSIM/KID/FID.")

        # Summary Table
        st.dataframe(run_data["summary_df"], width="stretch", hide_index=True)

        # Interactive Perception-Distortion & Speed-Quality Altair Charts
        if run_data["is_simulate"]:
            _render_tradeoff_charts(run_data["summary_df"])

        # Visual comparison strip (capped at preview_limit so 1,000-3,000 runs stay snappy)
        if n_run_imgs > len(run_data["image_rows"]):
            st.caption(
                f"🖼️ Đang hiển thị lưới ảnh cho **{len(run_data['image_rows'])} / {n_run_imgs:,}** ảnh đại diện; "
                "toàn bộ PSNR/SSIM/KID/FID/NFEs/`s/it` ở bảng trên được tính đầy đủ trên 100% ảnh."
            )
        comp_w = min(max(image_size * zoom_factor, 140), 210)
        for row in run_data["image_rows"]:
            st.markdown(f"**🖼️ `{row['image_name']}`**")
            card_items: List[Dict[str, Any]] = []
            if row["orig_pil"] is not None:
                card_items.append({"title": "Ảnh gốc $x$", "badge": None, "pil": row["orig_pil"], "foot": "Tham chiếu"})
            card_items.append({"title": "Phép đo $y$", "badge": None, "pil": row["deg_pil"], "foot": "Đầu vào chung"})
            for me in row["method_entries"]:
                psnr_s = f"PSNR `{me['psnr']:.2f}` dB" if me["psnr"] is not None else "N/A"
                ssim_s = f"SSIM `{me['ssim']:.3f}`" if me["ssim"] is not None else ""
                sit_s = f" · `{me['sec_per_nfe']:.3f} s/it`" if me.get("sec_per_nfe") is not None else ""
                foot = f"{psnr_s} · {ssim_s} · `{me['nfes']}` NFEs · `{me['runtime']:.2f}s`{sit_s}"
                if me.get("missing_psnr_ext") is not None:
                    foot += f"  \nVùng mất (*): `{me['missing_psnr_ext']:.2f}` dB"
                if me["method_id"] == "mmse_1step" and "matched_t" in me.get("details", {}):
                    d = me["details"]
                    foot += rf"  " + f"\n$t^* = {d['matched_t']}$ ($\\sigma_{{t^*}} = {d['sigma_t_01']:.3f}$)"
                card_items.append({
                    "title": me["name"],
                    "badge": (me["source_label"], me["source_kind"]),
                    "pil": me["pil"],
                    "foot": foot,
                })

            cols_per_row = min(len(card_items), 5)
            for start_i in range(0, len(card_items), cols_per_row):
                chunk = card_items[start_i : start_i + cols_per_row]
                grid_cols = st.columns(len(chunk))
                for gcol, item in zip(grid_cols, chunk):
                    with gcol:
                        st.markdown(f"**{item['title']}**")
                        if item["badge"]:
                            st.markdown(_badge_html(item["badge"][0], item["badge"][1]), unsafe_allow_html=True)
                        st.image(item["pil"].resize((comp_w, comp_w), Image.NEAREST), width=comp_w)
                        st.caption(item["foot"])

        # Colorization multi-seed diversity summary
        if run_data["task_id"] == "color":
            for img_name, variants in run_data["color_gallery"].items():
                if len(variants) >= 2:
                    st.markdown(f"**🎨 Đa dạng nghiệm màu từ cùng ảnh xám (`{img_name}` · Hình 5 & Hình 9)**")
                    st.caption("Nhiều tông màu hợp lý khác nhau đều khớp cùng một ảnh xám — khác màu ảnh gốc không mặc nhiên là lỗi phục hồi.")
                    stack = torch.cat([v["tensor_01"] for v in variants], dim=0)
                    mean_pil = tensor01_to_pil(stack.mean(dim=0, keepdim=True))
                    std_pil = tensor01_to_pil((stack.std(dim=0, keepdim=True) * 4.0).clamp(0.0, 1.0))
                    cm1, cm2 = st.columns(2)
                    cm1.image(mean_pil.resize((176, 176), Image.NEAREST), caption=f"Trung bình {len(variants)} seed", width=176)
                    cm2.image(std_pil.resize((176, 176), Image.NEAREST), caption=r"Độ lệch chuẩn ($\times 4$)", width=176)

        # Interactive Before/After comparison slider
        first_row = run_data["image_rows"][0]
        slider_choices: Dict[str, Image.Image] = {"Phép đo y": first_row["deg_pil"]}
        if first_row["orig_pil"] is not None:
            slider_choices["Ảnh gốc"] = first_row["orig_pil"]
        for me in first_row["method_entries"]:
            slider_choices[me["name"]] = me["pil"]

        if len(slider_choices) >= 2:
            with st.expander("↔️ Kéo thanh trượt so sánh trực tiếp 2 ảnh", expanded=True):
                keys_sl = list(slider_choices.keys())
                sc1, sc2 = st.columns(2)
                left_choice = sc1.selectbox("Bên trái:", keys_sl, index=0, key="exp_slider_left")
                right_choice = sc2.selectbox("Bên phải:", keys_sl, index=len(keys_sl) - 1, key="exp_slider_right")
                sl_l, sl_c, sl_r = st.columns([1, 3.5, 1])
                with sl_c:
                    cw = max(min(image_size * zoom_factor, 400), 320)
                    render_compare_slider(
                        slider_choices[left_choice].resize((cw, cw), Image.NEAREST),
                        slider_choices[right_choice].resize((cw, cw), Image.NEAREST),
                        width=cw,
                        height=cw,
                        key=f"exp_cmp_{run_data['task_id']}_{len(keys_sl)}",
                        label_left=left_choice,
                        label_right=right_choice,
                    )

        with st.expander("📋 Bảng số liệu chi tiết từng ảnh", expanded=False):
            st.dataframe(run_data["per_image_df"], width="stretch", hide_index=True)

        # Export toolbar
        st.markdown("**📤 Xuất số liệu & hình so sánh báo cáo:**")
        ts_tag = run_data["config_payload"]["timestamp"].replace(":", "").replace("-", "")
        base_name = f"ddrm_{run_data['task_id']}_{ts_tag}"
        e1, e2, e3, e4, e5 = st.columns(5)
        e1.download_button(
            "📄 CSV từng ảnh",
            data=run_data["per_image_df"].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{base_name}_per_image.csv",
            mime="text/csv",
            width="stretch",
            key="exp_dl_per_img_csv",
        )
        e2.download_button(
            "📊 Bảng tổng hợp",
            data=run_data["summary_df"].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{base_name}_summary.csv",
            mime="text/csv",
            width="stretch",
            key="exp_dl_summary_csv",
        )
        e3.download_button(
            "⚙️ JSON cấu hình",
            data=json.dumps(run_data["config_payload"], ensure_ascii=False, indent=2, default=str).encode("utf-8"),
            file_name=f"{base_name}_config.json",
            mime="application/json",
            width="stretch",
            key="exp_dl_config_json",
        )
        e4.download_button(
            "🖼️ Hình so sánh",
            data=run_data["comp_png"],
            file_name=f"{base_name}_comparison.png",
            mime="image/png",
            width="stretch",
            key="exp_dl_comp_png",
        )
        e5.download_button(
            "📦 Trọn bộ (ZIP)",
            data=run_data["zip_bytes"],
            file_name=f"{base_name}_report.zip",
            mime="application/zip",
            width="stretch",
            key="exp_dl_zip",
        )
