"""
ddrm_tab.py
-----------
Compact, single-viewport evaluation UI for Tab 1 ("🧪 Thực nghiệm DDRM"):
- ① All 9 restoration tasks visible simultaneously in a 3×3 grid with live config summaries + inline editable parameters.
- ② Two evaluation sources (FFHQ Test/ 3,000 images & external CelebA folder) with selectable run-count limit (1 to all), live x → y preview & inline run settings.
- ③ All comparison methods for the selected task in a compact multi-column grid with concise explanations & main adjustable configs.
- ④ Direct main-canvas results: Rows = Methods × Columns = Metrics, export toolbar, trade-off charts, and compact visual preview.
"""

from __future__ import annotations

import datetime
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
    StyleGAN2Bundle,
    _save_tensor01_png,
    compute_distribution_metrics_from_dirs,
    compute_inpainting_missing_metrics,
    compute_psnr,
    compute_ssim,
    run_baseline,
    run_ddrm_batch,
    run_dgp_batch,
    run_h_pinv,
    run_mmse_1step_batch,
    run_red_sd_batch,
    run_snips_batch,
)
from experiment_spec import (
    METHOD_CATALOG,
    TASK_CATALOG,
    RuntimeContext,
    SharedMeasurement,
    _baseline_display_name,
    build_task_operator,
    create_shared_measurement,
    get_ordered_methods_for_task,
)
from h_visualizer import (
    build_comparison_figure_png,
    build_per_image_dataframe,
    build_report_zip_bytes,
    build_task_summary_dataframe,
    tensor01_to_pil,
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

TASK_ORDER = [
    "sr_block",
    "sr_bicubic",
    "deblur_uni",
    "deblur_aniso",
    "deblur_gauss",
    "inpainting",
    "color",
    "deno",
    "cs",
]

TASK_SHORT_LABELS: Dict[str, str] = {
    "sr_block": "🔍 SR khối",
    "sr_bicubic": "🔎 SR bicubic",
    "deblur_uni": "📷 Mờ đều",
    "deblur_aniso": "🌊 Mờ lệch",
    "deblur_gauss": "🌫️ Mờ Gauss",
    "inpainting": "🩹 Vá ảnh",
    "color": "🎨 Tô màu",
    "deno": "🧹 Khử nhiễu",
    "cs": "📡 Nén CS",
}

DEFAULT_TASK_CONFIGS: Dict[str, Dict[str, Any]] = {
    "sr_block": {"factor": 4, "sigma_y": 0.05},
    "sr_bicubic": {"factor": 4, "sigma_y": 0.0, "zero_threshold": 0.03},
    "deblur_uni": {"kernel_size": 9, "boundary": "zero", "zero_threshold": 0.03, "sigma_y": 0.05},
    "deblur_aniso": {
        "kernel_size": 9,
        "sigma_horiz": 20.0,
        "sigma_vert": 1.0,
        "boundary": "zero",
        "zero_threshold": 0.03,
        "sigma_y": 0.0,
    },
    "deblur_gauss": {
        "kernel_size": 5,
        "sigma_kernel": 10.0,
        "boundary": "zero",
        "zero_threshold": 0.03,
        "sigma_y": 0.0,
    },
    "inpainting": {
        "mask_mode": "random_50",
        "missing_ratio": 0.50,
        "mask_seed": 1234,
        "rect_x": 16,
        "rect_y": 16,
        "rect_w": 32,
        "rect_h": 32,
        "sigma_y": 0.0,
        "baseline_inpaint_interp": True,
    },
    "color": {"sigma_y": 0.0, "num_seeds": 1},
    "deno": {"sigma_y": 0.75},
    "cs": {"keep_ratio": 0.50, "perm_seed": 1234, "sigma_y": 0.0},
}

BASELINE_DESC_BY_TASK: Dict[str, str] = {
    "sr_block": r"Phóng ảnh bằng nội suy Bicubic cổ điển (không dùng mạng AI).",
    "sr_bicubic": r"Phóng ảnh bằng nội suy Bicubic cổ điển (không dùng mạng AI).",
    "deblur_uni": r"Giữ nguyên ảnh mờ đầu vào $y$ làm mức sàn ($0$ bước tính).",
    "deblur_aniso": r"Giữ nguyên ảnh mờ lệch hướng $y$ làm mức sàn ($0$ bước tính).",
    "deblur_gauss": r"Giữ nguyên ảnh mờ Gaussian $y$ làm mức sàn ($0$ bước tính).",
    "inpainting": r"Mức sàn không dùng AI: nội suy mượt vùng mất hoặc giữ nguyên vùng che đen.",
    "color": r"Giữ nguyên ảnh xám đầu vào $y$ làm mức sàn (không tô màu).",
    "deno": r"Giữ nguyên ảnh nhiễu đầu vào $y$ làm mức sàn ($0$ bước tính).",
    "cs": r"Giải ngược tuyến tính trực tiếp $H^\dagger y$ bằng biến đổi Walsh–Hadamard (không dùng AI).",
}

METHOD_SHORT_DESC: Dict[str, str] = {
    "h_pinv": r"Giải ngược đại số $H^\dagger y$ bằng phân tích SVD (không dùng AI): sạch khi $\sigma_y = 0$, vỡ mạnh khi có nhiễu.",
    "mmse_1step": r"Tự khớp mốc thời gian $t^*$ theo mức nhiễu $\sigma_y$ rồi gọi mạng đúng $1$ lần: rất nhanh, PSNR cao nhưng ảnh dễ hơi mịn.",
    "ddrm": r"Suy luận biến phân trong miền phổ SVD của $H$, kết hợp phép đo $y$ với tri thức khuôn mặt từ mô hình khuếch tán.",
    "red_sd": r"Tối ưu lặp hạ dốc đứng trên kênh độ sáng $Y$ dùng mạng khử nhiễu ở bước cuối $t = 0$ (giữ nguyên màu $C_b, C_r$).",
    "snips": r"Lấy mẫu hậu nghiệm bằng động lực học Langevin trong miền phổ SVD qua chuỗi nhiều mốc nhiễu.",
    "dgp": r"Tối ưu vector ẩn $w$ và mở khóa tinh chỉnh dần các tầng bộ sinh $G$, dùng hàm mất mát đặc trưng từ bộ phân biệt $D$.",
}

METHOD_SHORT_TAG: Dict[str, str] = {
    "baseline": "0 lần gọi AI",
    "h_pinv": "0 AI · Đại số SVD",
    "mmse_1step": "1 lần gọi AI",
    "ddrm": "Khuếch tán SVD",
    "red_sd": "Lặp trên kênh Y",
    "snips": "Lấy mẫu Langevin",
    "dgp": "Mạng GAN (G + D)",
}

METHOD_DEFAULT_CHECKED: Dict[str, bool] = {
    "baseline": True,
    "h_pinv": True,
    "mmse_1step": True,
    "ddrm": True,
    "red_sd": True,
    "snips": False,
    "dgp": False,
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONTEXT & HELPER UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar_experiment_checkpoints(
    default_ckpt_path: str,
    config: Any,
    device_choice: str,
    diffusion_ready: bool,
    diffusion_error: str = "",
    gan_ckpt_path: str = "",
    gan_ready: bool = False,
    gan_error: str = "",
) -> RuntimeContext:
    """Builds clean RuntimeContext for the active diffusion + optional StyleGAN2 DGP models."""
    image_size = int(config.data.image_size)
    dataset_name = str(getattr(config.data, "dataset", "CelebA_HQ"))
    ds_label = (
        "Khuôn mặt 64×64"
        if (image_size == 64 and "celeba" in dataset_name.lower())
        else f"{dataset_name} {image_size}×{image_size}"
    )
    ckpt_base = os.path.basename(default_ckpt_path) if default_ckpt_path else "N/A"
    return RuntimeContext(
        dataset_label=ds_label,
        image_size=image_size,
        device=device_choice,
        diffusion_ckpt_path=default_ckpt_path,
        diffusion_ckpt_label=ckpt_base,
        diffusion_arch="simple",
        diffusion_ready=diffusion_ready,
        diffusion_reason="" if diffusion_ready else (diffusion_error or "Thiếu checkpoint diffusion"),
        gan_ckpt_path=gan_ckpt_path,
        gan_arch="stylegan2",
        gan_image_size=image_size,
        gan_ready=gan_ready,
        gan_reason="" if gan_ready else (gan_error or "Nhập checkpoint GAN .pkl ở Sidebar"),
    )


def _load_pil_face(src: Any, image_size: int, center_crop_square: bool = False) -> Image.Image:
    im = src.convert("RGB") if isinstance(src, Image.Image) else Image.open(src).convert("RGB")
    if center_crop_square and im.width != im.height:
        side = min(im.width, im.height)
        left = (im.width - side) // 2
        top = (im.height - side) // 2
        im = im.crop((left, top, left + side, top + side))
    if im.size != (image_size, image_size):
        im = im.resize((image_size, image_size), Image.BICUBIC)
    return im


def _fmt_sigma(val: float) -> str:
    return "0" if abs(val) < 1e-9 else f"{val:g}"


def _read_live_task_cfg(tid: str) -> Dict[str, Any]:
    """Reads live config for task `tid` directly from session state so all 9 tiles stay in sync."""
    base = dict(DEFAULT_TASK_CONFIGS[tid])
    saved = st.session_state.get("exp_task_cfgs", {}).get(tid, {})
    base.update(saved)

    if tid == "sr_block":
        base["factor"] = int(st.session_state.get("tcfg_sr_block_factor", base["factor"]))
        base["sigma_y"] = float(st.session_state.get("tcfg_sr_block_sigma", base["sigma_y"]))
    elif tid == "sr_bicubic":
        base["factor"] = int(st.session_state.get("tcfg_sr_bicubic_factor", base["factor"]))
        base["sigma_y"] = float(st.session_state.get("tcfg_sr_bicubic_sigma", base["sigma_y"]))
    elif tid == "deblur_uni":
        base["kernel_size"] = int(st.session_state.get("tcfg_deblur_uni_k", base["kernel_size"]))
        base["sigma_y"] = float(st.session_state.get("tcfg_deblur_uni_sigma", base["sigma_y"]))
    elif tid == "deblur_aniso":
        base["sigma_horiz"] = float(st.session_state.get("tcfg_deblur_aniso_sh", base["sigma_horiz"]))
        base["sigma_vert"] = float(st.session_state.get("tcfg_deblur_aniso_sv", base["sigma_vert"]))
        base["sigma_y"] = float(st.session_state.get("tcfg_deblur_aniso_sigma", base["sigma_y"]))
    elif tid == "deblur_gauss":
        base["kernel_size"] = int(st.session_state.get("tcfg_deblur_gauss_k", base["kernel_size"]))
        base["sigma_kernel"] = float(st.session_state.get("tcfg_deblur_gauss_sk", base["sigma_kernel"]))
        base["sigma_y"] = float(st.session_state.get("tcfg_deblur_gauss_sigma", base["sigma_y"]))
    elif tid == "inpainting":
        base["mask_mode"] = str(st.session_state.get("tcfg_inp_mode", base["mask_mode"]))
        base["missing_ratio"] = float(st.session_state.get("tcfg_inp_ratio", base["missing_ratio"]))
        base["rect_x"] = int(st.session_state.get("tcfg_inp_rx", base["rect_x"]))
        base["rect_y"] = int(st.session_state.get("tcfg_inp_ry", base["rect_y"]))
        base["rect_w"] = int(st.session_state.get("tcfg_inp_rw", base["rect_w"]))
        base["rect_h"] = int(st.session_state.get("tcfg_inp_rh", base["rect_h"]))
        base["sigma_y"] = float(st.session_state.get("tcfg_inp_sigma", base["sigma_y"]))
        base["baseline_inpaint_interp"] = bool(st.session_state.get("exp_inp_base_interp", base["baseline_inpaint_interp"]))
    elif tid == "color":
        base["sigma_y"] = float(st.session_state.get("tcfg_color_sigma", base["sigma_y"]))
    elif tid == "deno":
        base["sigma_y"] = float(st.session_state.get("tcfg_deno_sigma", base["sigma_y"]))
    elif tid == "cs":
        pct = st.session_state.get("tcfg_cs_keep_pct")
        if pct is not None:
            base["keep_ratio"] = float(pct) / 100.0
        base["sigma_y"] = float(st.session_state.get("tcfg_cs_sigma", base["sigma_y"]))
    return base


def _task_tile_label(tid: str, cfg: Dict[str, Any]) -> str:
    """Compact 1-line button label showing task name + live key config with clean LaTeX."""
    head = TASK_SHORT_LABELS[tid]
    sig = _fmt_sigma(float(cfg.get("sigma_y", 0.0)))
    if tid in ("sr_block", "sr_bicubic"):
        return rf"{head} ($\times {int(cfg['factor'])} \cdot \sigma_y = {sig}$)"
    if tid == "deblur_uni":
        k = int(cfg["kernel_size"])
        return rf"{head} (${k}\times{k} \cdot \sigma_y = {sig}$)"
    if tid == "deblur_aniso":
        return rf"{head} ($\sigma_x={cfg['sigma_horiz']:g}, \sigma_y={cfg['sigma_vert']:g} \cdot \sigma={sig}$)"
    if tid == "deblur_gauss":
        k = int(cfg["kernel_size"])
        return rf"{head} (${k}\times{k} \cdot \sigma_y = {sig}$)"
    if tid == "inpainting":
        m = cfg["mask_mode"]
        m_tag = {
            "random_50": "50%",
            "lorem": "Lorem",
            "lolcat": "Lolcat",
            "random_custom": f"{int(round(float(cfg['missing_ratio']) * 100))}%",
            "rect": rf"${int(cfg['rect_w'])}\times{int(cfg['rect_h'])}$",
        }.get(m, m)
        return rf"{head} ({m_tag} · $\sigma_y = {sig}$)"
    if tid == "color":
        return rf"{head} ($\sigma_y = {sig}$)"
    if tid == "deno":
        return rf"{head} ($\sigma_y = {sig}$)"
    # cs
    pct = int(round(float(cfg["keep_ratio"]) * 100))
    return rf"{head} (giữ {pct}% · $\sigma_y = {sig}$)"


def render_metrics_formula_guide():
    """Renders complete LaTeX formulas and plain-Vietnamese explanations for every evaluation metric."""
    st.markdown(
        r"""
        Gọi $x \in [0, 1]^{C \times H \times W}$ là ảnh gốc sạch, $\hat{x} \in [0, 1]^{C \times H \times W}$ là ảnh khôi phục từ phép đo chung $y = Hx + z$, và $N$ là tổng số ảnh đánh giá.

        ---

        **1. PSNR — Peak Signal-to-Noise Ratio *(Tỷ số tín hiệu cực đại trên nhiễu, đơn vị dB · ↑ càng cao càng sát ảnh gốc)***
        $$\text{MSE}(x, \hat{x}) = \frac{1}{C H W}\sum_{c=1}^{C}\sum_{i=1}^{H}\sum_{j=1}^{W}\left(x_{c,i,j} - \hat{x}_{c,i,j}\right)^2, \qquad \text{PSNR}(x, \hat{x}) = 10 \log_{10}\!\left(\frac{1}{\text{MSE}(x, \hat{x})}\right)$$
        - **Ý nghĩa:** Đo sai lệch cường độ trung bình theo từng điểm ảnh. Giá trị càng cao nghĩa là ít sai lệch pixel; tuy nhiên một ảnh bị làm mịn quá mức đôi khi vẫn có PSNR cao dù nhìn mờ.
        - **PSNR ±:** Độ lệch chuẩn của PSNR trên toàn bộ $N$ ảnh (phản ánh mức độ đồng đều giữa các khuôn mặt).

        **2. SSIM — Structural Similarity Index *(Chỉ số tương đồng cấu trúc, miền $[0, 1]$ · ↑ càng gần $1$ càng tốt)***
        $$\text{SSIM}(x, \hat{x}) = \frac{(2\mu_x \mu_{\hat{x}} + C_1)(2\sigma_{x\hat{x}} + C_2)}{(\mu_x^2 + \mu_{\hat{x}}^2 + C_1)(\sigma_x^2 + \sigma_{\hat{x}}^2 + C_2)}$$
        - **Cách tính & Ý nghĩa:** Tính cục bộ trên cửa sổ Gaussian $11 \times 11$ ($\sigma = 1.5$, tích chập `valid` không đệm biên theo Wang et al., 2004; $C_1 = 0.01^2,\; C_2 = 0.03^2$). So sánh đồng thời **độ sáng** ($\mu$), **độ tương phản** ($\sigma$) và **cấu trúc đường nét** ($\sigma_{x\hat{x}}$), sát với cảm nhận mắt người hơn PSNR.

        **3. KID — Kernel Inception Distance *(Khoảng cách nhân trên đặc trưng Inception, đơn vị $\times 10^3$ · ↓ càng thấp / càng gần $0$ càng tự nhiên)***
        $$\text{KID}(P_r, P_g) = \text{MMD}^2\!\left(\phi(X_r), \phi(X_g)\right) = \mathbb{E}[k(u, u')] + \mathbb{E}[k(v, v')] - 2\,\mathbb{E}[k(u, v)], \qquad k(u, v) = \left(\frac{1}{d}\,u^\top v + 1\right)^3$$
        - **Cách tính & Ý nghĩa:** Đưa toàn bộ tập ảnh gốc $X_r$ và ảnh khôi phục $X_g$ qua mạng **Inception-v3** (`torch-fidelity`) để trích đặc trưng $\phi(\cdot) \in \mathbb{R}^{d}$ ($d = 2048$), sau đó đo bình phương khoảng cách MMD **không chệch** theo cỡ mẫu (không cần giả định phân phối chuẩn). Phản ánh trực tiếp **độ sắc nét và chân thực** ở mức toàn tập ảnh (tự bật khi $N \ge 20$; có thêm `KID ±` khi $N > 1000$).

        **4. FID — Fréchet Inception Distance *(Khoảng cách Fréchet trên đặc trưng Inception · ↓ càng thấp càng giống ảnh thật)***
        $$\text{FID}(P_r, P_g) = \left\|\mu_r - \mu_g\right\|_2^2 + \operatorname{Tr}\!\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right)$$
        - **Cách tính & Ý nghĩa:** Với $(\mu_r, \Sigma_r)$ và $(\mu_g, \Sigma_g)$ lần lượt là kỳ vọng và ma trận hiệp phương sai của đặc trưng Inception-v3 trên tập gốc và tập khôi phục. FID càng thấp thì phân phối ảnh khôi phục càng trùng khớp phân phối ảnh khuôn mặt thật (tự bật khi $N \ge 50$ để ma trận hiệp phương sai ổn định).

        **5. NFEs — Number of Function Evaluations *(Số lần gọi mạng AI / ảnh · ↓ càng nhỏ càng tiết kiệm tính toán)***
        $$\text{NFEs} = \text{tổng số lượt đánh giá mạng neural cho } 1 \text{ ảnh}$$
        - **Ý nghĩa:** Thước đo chi phí tính toán độc lập với phần cứng (`0` với Baseline & $H^\dagger y$, `1` với MMSE 1 bước, `20` với DDRM mặc định, `100–500` với RED-SD, `300–1500` với DGP, `1000` với SNIPS).

        **6. Thời gian TB (s) & Tốc độ (`s/it`) *(↓ càng nhỏ càng nhanh)***
        $$\text{Thời gian TB} = \frac{T_{\text{tổng}}}{N}, \qquad \text{Tốc độ (s/it)} = \frac{\text{Thời gian TB}}{\text{NFEs}} \quad (\text{khi } \text{NFEs} > 0)$$
        - **Ý nghĩa:** Đo thời gian chạy thực tế trung bình trên mỗi ảnh và chi phí thời gian cho mỗi lần gọi mạng trên thiết bị đang dùng (CPU / MPS / CUDA).

        **7. Chỉ số chuyên biệt cho tác vụ Vá ảnh *(Inpainting)* — `PSNR vùng mất` & `MSE vùng mất`**
        $$\text{MSE}_{\text{mất}} = \frac{1}{|\Omega_{\text{mất}}|}\sum_{p \in \Omega_{\text{mất}}} \left(x_p - \hat{x}_p\right)^2, \qquad \text{PSNR}_{\text{mất}} = 10\log_{10}\!\left(\frac{1}{\text{MSE}_{\text{mất}}}\right)$$
        - **Ý nghĩa:** Chỉ tính sai số trên tập điểm ảnh bị che mất $\Omega_{\text{mất}}$, tránh bị các vùng không bị che (giữ nguyên) làm nhiễu đánh giá chất lượng vá ảnh.
        """
    )


def _render_tradeoff_charts(summary_df: pd.DataFrame):
    """Compact Perception-Distortion and Speed-Quality Altair charts."""
    if summary_df.empty or len(summary_df) < 2:
        return
    if "PSNR TB (dB)" not in summary_df.columns or summary_df["PSNR TB (dB)"].isna().all():
        return

    chart_df = summary_df.copy()
    chart_df["PSNR"] = pd.to_numeric(chart_df["PSNR TB (dB)"], errors="coerce")
    chart_df["SSIM"] = pd.to_numeric(chart_df["SSIM TB"], errors="coerce")
    chart_df["NFEs_num"] = pd.to_numeric(chart_df["NFEs"], errors="coerce")
    chart_df["NFEs_plot"] = chart_df["NFEs_num"].clip(lower=0.5)
    has_kid = "KID (×10³)" in chart_df.columns and pd.to_numeric(chart_df["KID (×10³)"], errors="coerce").notna().sum() >= 2
    if has_kid:
        chart_df["KID"] = pd.to_numeric(chart_df["KID (×10³)"], errors="coerce")

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        if has_kid:
            sub = chart_df.dropna(subset=["PSNR", "KID"])
            pts = (
                alt.Chart(sub)
                .mark_circle(size=120, opacity=0.9)
                .encode(
                    x=alt.X("PSNR:Q", title="PSNR TB (dB) ↑", scale=alt.Scale(zero=False)),
                    y=alt.Y("KID:Q", title="KID × 10³ ↓", scale=alt.Scale(zero=False)),
                    color=alt.Color("Phương pháp:N", legend=None),
                    tooltip=["Phương pháp", "PSNR TB (dB)", "SSIM TB", "KID (×10³)", "NFEs"],
                )
            )
            lbl = pts.mark_text(align="left", dx=8, dy=-5, fontSize=11, fontWeight="bold").encode(text="Phương pháp:N")
            st.altair_chart((pts + lbl).properties(height=200, title="PSNR ↑ vs KID ↓ (dưới-phải tốt hơn)"), width="stretch")
        else:
            sub = chart_df.dropna(subset=["PSNR", "SSIM"])
            pts = (
                alt.Chart(sub)
                .mark_circle(size=120, opacity=0.9)
                .encode(
                    x=alt.X("PSNR:Q", title="PSNR TB (dB) ↑", scale=alt.Scale(zero=False)),
                    y=alt.Y("SSIM:Q", title="SSIM TB ↑", scale=alt.Scale(zero=False)),
                    color=alt.Color("Phương pháp:N", legend=None),
                    tooltip=["Phương pháp", "PSNR TB (dB)", "SSIM TB", "NFEs"],
                )
            )
            lbl = pts.mark_text(align="left", dx=8, dy=-5, fontSize=11, fontWeight="bold").encode(text="Phương pháp:N")
            st.altair_chart((pts + lbl).properties(height=200, title="PSNR ↑ vs SSIM ↑"), width="stretch")

    with ch2:
        sub2 = chart_df.dropna(subset=["PSNR", "NFEs_plot"])
        pts2 = (
            alt.Chart(sub2)
            .mark_circle(size=120, opacity=0.9)
            .encode(
                x=alt.X("NFEs_plot:Q", title="NFEs (log; 0 NFE ở 0.5) ↓", scale=alt.Scale(type="log")),
                y=alt.Y("PSNR:Q", title="PSNR TB (dB) ↑", scale=alt.Scale(zero=False)),
                color=alt.Color("Phương pháp:N", legend=None),
                tooltip=["Phương pháp", "NFEs", "PSNR TB (dB)", "Thời gian TB (s)", "Tốc độ (s/it)"],
            )
        )
        lbl2 = pts2.mark_text(align="left", dx=8, dy=-5, fontSize=11, fontWeight="bold").encode(text="Phương pháp:N")
        st.altair_chart((pts2 + lbl2).properties(height=200, title="NFEs ↓ vs PSNR ↑ (trên-trái tốt hơn)"), width="stretch")


# ─────────────────────────────────────────────────────────────────────────────
# 2. MAIN TAB RENDERER: 🧪 THỰC NGHIỆM DDRM
# ─────────────────────────────────────────────────────────────────────────────

def render_ddrm_experiment_tab(
    config: Any,
    model: Any,
    ctx: RuntimeContext,
    zoom_factor: int,
    render_compare_slider: Callable,
    gan_bundle: Optional[StyleGAN2Bundle] = None,
):
    image_size = int(config.data.image_size)
    device = torch.device(ctx.device)
    test_dir = os.environ.get("DDRM_TEST_DIR") or os.path.join(PROJECT_ROOT, "Test")
    local_celeba_cand = os.path.join(PROJECT_ROOT, "CelebA_HQ_64")
    default_celeba_dir = os.environ.get("DDRM_CELEBA_DIR") or (local_celeba_cand if os.path.isdir(local_celeba_cand) else "")
    results_dir = os.environ.get("DDRM_RESULTS_DIR", "").strip()

    if "exp_task_id" not in st.session_state or st.session_state["exp_task_id"] not in TASK_ORDER:
        st.session_state["exp_task_id"] = "sr_block"
    if "exp_task_cfgs" not in st.session_state:
        st.session_state["exp_task_cfgs"] = {k: dict(v) for k, v in DEFAULT_TASK_CONFIGS.items()}

    # ── TOP BAND: ① ALL 9 TASKS + ACTIVE CONFIG  |  ② DATASET + PREVIEW ──────
    col_tasks, col_data = st.columns([1.48, 1.02], gap="small")

    with col_tasks:
        with st.container(border=True):
            st.markdown("**① Tác vụ suy biến $H$** *(9 tác vụ — bấm chọn trực tiếp)*")

            # 3×3 grid displaying ALL 9 tasks with their live configs simultaneously
            for row_i in range(3):
                tcols = st.columns(3, gap="small")
                for col_i in range(3):
                    tid = TASK_ORDER[row_i * 3 + col_i]
                    live_cfg = _read_live_task_cfg(tid)
                    is_active = st.session_state["exp_task_id"] == tid
                    if tcols[col_i].button(
                        _task_tile_label(tid, live_cfg),
                        type="primary" if is_active else "secondary",
                        width="stretch",
                        key=f"exp_task_tile_{tid}",
                    ):
                        st.session_state["exp_task_id"] = tid
                        st.rerun()

            task_id = st.session_state["exp_task_id"]
            t_info = TASK_CATALOG[task_id]
            cfg = _read_live_task_cfg(task_id)

            # Inline compact config bar for the currently active task
            st.caption(f"**{t_info['name']}** — {t_info['desc']}")

            if task_id == "sr_block":
                c1, c2 = st.columns(2)
                f_opts = [2, 4, 8, 16]
                factor = c1.selectbox(
                    "Hệ số phóng",
                    f_opts,
                    index=f_opts.index(int(cfg["factor"])) if int(cfg["factor"]) in f_opts else 1,
                    format_func=lambda f: f"×{f} ({image_size // f}×{image_size // f} → {image_size}×{image_size})",
                    key="tcfg_sr_block_factor",
                    help="Hệ số càng lớn → ảnh đầu vào càng nhỏ, bài toán càng khó.",
                )
                sigma_y = c2.number_input(
                    r"Nhiễu đo $\sigma_y$ ($0$ = không nhiễu)",
                    min_value=0.0,
                    max_value=0.5,
                    value=float(cfg["sigma_y"]),
                    step=0.01,
                    format="%.2f",
                    key="tcfg_sr_block_sigma",
                    help=r"Độ lệch chuẩn nhiễu Gaussian cộng vào phép đo trên miền $[0, 1]$ ($y = Hx + z,\; z \sim \mathcal{N}(0, \sigma_y^2 I)$).",
                )
                task_params: Dict[str, Any] = {"factor": int(factor), "sigma_y": float(sigma_y)}

            elif task_id == "sr_bicubic":
                c1, c2 = st.columns(2)
                f_opts = [2, 4, 8]
                factor = c1.selectbox(
                    "Hệ số phóng",
                    f_opts,
                    index=f_opts.index(int(cfg["factor"])) if int(cfg["factor"]) in f_opts else 1,
                    format_func=lambda f: f"×{f} ({image_size // f}×{image_size // f} → {image_size}×{image_size})",
                    key="tcfg_sr_bicubic_factor",
                    help=r"Giảm mẫu bằng kernel bicubic chuẩn $a = -0.5$.",
                )
                sigma_y = c2.number_input(
                    r"Nhiễu đo $\sigma_y$ ($0$ = không nhiễu)",
                    min_value=0.0,
                    max_value=0.5,
                    value=float(cfg["sigma_y"]),
                    step=0.01,
                    format="%.2f",
                    key="tcfg_sr_bicubic_sigma",
                )
                task_params = {"factor": int(factor), "sigma_y": float(sigma_y), "zero_threshold": 0.03}

            elif task_id == "deblur_uni":
                c1, c2 = st.columns(2)
                k_opts = [5, 7, 9, 11]
                k_size = c1.selectbox(
                    r"Kích thước kernel mờ $k \times k$",
                    k_opts,
                    index=k_opts.index(int(cfg["kernel_size"])) if int(cfg["kernel_size"]) in k_opts else 2,
                    format_func=lambda k: f"{k}×{k}",
                    key="tcfg_deblur_uni_k",
                    help="Kernel càng lớn → ảnh càng nhòe rộng.",
                )
                sigma_y = c2.number_input(
                    r"Nhiễu đo $\sigma_y$ ($0$ = không nhiễu)",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg["sigma_y"]),
                    step=0.01,
                    format="%.2f",
                    key="tcfg_deblur_uni_sigma",
                )
                task_params = {
                    "kernel_size": int(k_size),
                    "boundary": "zero",
                    "zero_threshold": 0.03,
                    "sigma_y": float(sigma_y),
                }

            elif task_id == "deblur_aniso":
                c1, c2, c3 = st.columns(3)
                sh = c1.number_input(
                    r"Độ mờ ngang $\sigma_x$",
                    min_value=0.2,
                    max_value=50.0,
                    value=float(cfg["sigma_horiz"]),
                    step=1.0,
                    format="%.1f",
                    key="tcfg_deblur_aniso_sh",
                    help="Tăng → vệt mờ kéo dài hơn theo chiều ngang.",
                )
                sv = c2.number_input(
                    r"Độ mờ dọc $\sigma_y$",
                    min_value=0.2,
                    max_value=50.0,
                    value=float(cfg["sigma_vert"]),
                    step=0.5,
                    format="%.1f",
                    key="tcfg_deblur_aniso_sv",
                    help="Tăng → mờ mạnh hơn theo chiều dọc.",
                )
                sigma_y = c3.number_input(
                    r"Nhiễu đo $\sigma$",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg["sigma_y"]),
                    step=0.01,
                    format="%.2f",
                    key="tcfg_deblur_aniso_sigma",
                )
                task_params = {
                    "kernel_size": 9,
                    "sigma_horiz": float(sh),
                    "sigma_vert": float(sv),
                    "boundary": "zero",
                    "zero_threshold": 0.03,
                    "sigma_y": float(sigma_y),
                }

            elif task_id == "deblur_gauss":
                c1, c2, c3 = st.columns(3)
                k_opts = [3, 5, 7, 9, 11]
                k_size = c1.selectbox(
                    r"Kích thước kernel $k \times k$",
                    k_opts,
                    index=k_opts.index(int(cfg["kernel_size"])) if int(cfg["kernel_size"]) in k_opts else 1,
                    format_func=lambda k: f"{k}×{k}",
                    key="tcfg_deblur_gauss_k",
                )
                sk = c2.number_input(
                    r"Độ rộng Gaussian $\sigma_k$",
                    min_value=0.3,
                    max_value=30.0,
                    value=float(cfg["sigma_kernel"]),
                    step=0.5,
                    format="%.1f",
                    key="tcfg_deblur_gauss_sk",
                )
                sigma_y = c3.number_input(
                    r"Nhiễu đo $\sigma_y$",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(cfg["sigma_y"]),
                    step=0.01,
                    format="%.2f",
                    key="tcfg_deblur_gauss_sigma",
                )
                task_params = {
                    "kernel_size": int(k_size),
                    "sigma_kernel": float(sk),
                    "boundary": "zero",
                    "zero_threshold": 0.03,
                    "sigma_y": float(sigma_y),
                }

            elif task_id == "inpainting":
                mask_modes = ["random_50", "lorem", "lolcat", "random_custom", "rect"]
                mask_lbls = {
                    "random_50": "Ngẫu nhiên 50%",
                    "lorem": "Mặt nạ chữ Lorem",
                    "lolcat": "Mặt nạ chữ Lolcat",
                    "random_custom": "Ngẫu nhiên tùy tỷ lệ",
                    "rect": "Hộp chữ nhật",
                }
                c1, c2 = st.columns([1.4, 1.0])
                mask_mode = c1.selectbox(
                    r"Kiểu mặt nạ che $M$",
                    mask_modes,
                    index=mask_modes.index(cfg["mask_mode"]) if cfg["mask_mode"] in mask_modes else 0,
                    format_func=lambda m: mask_lbls[m],
                    key="tcfg_inp_mode",
                )
                sigma_y = c2.number_input(
                    r"Nhiễu đo $\sigma_y$",
                    min_value=0.0,
                    max_value=0.5,
                    value=float(cfg["sigma_y"]),
                    step=0.01,
                    format="%.2f",
                    key="tcfg_inp_sigma",
                )
                missing_ratio = float(cfg["missing_ratio"])
                rx, ry, rw, rh = int(cfg["rect_x"]), int(cfg["rect_y"]), int(cfg["rect_w"]), int(cfg["rect_h"])
                if mask_mode == "random_custom":
                    missing_ratio = st.slider(
                        "Tỷ lệ điểm ảnh bị che mất",
                        0.05,
                        0.90,
                        float(cfg["missing_ratio"]),
                        0.05,
                        key="tcfg_inp_ratio",
                    )
                elif mask_mode == "rect":
                    r1, r2, r3, r4 = st.columns(4)
                    rx = r1.number_input(r"Tọa độ $x_0$", 0, image_size - 2, rx, key="tcfg_inp_rx")
                    ry = r2.number_input(r"Tọa độ $y_0$", 0, image_size - 2, ry, key="tcfg_inp_ry")
                    rw = r3.number_input(r"Rộng $w$", 2, image_size, rw, key="tcfg_inp_rw")
                    rh = r4.number_input(r"Cao $h$", 2, image_size, rh, key="tcfg_inp_rh")

                task_params = {
                    "mask_mode": mask_mode,
                    "missing_ratio": float(missing_ratio),
                    "mask_seed": 1234,
                    "rect_x": int(rx),
                    "rect_y": int(ry),
                    "rect_w": int(rw),
                    "rect_h": int(rh),
                    "sigma_y": float(sigma_y),
                    "baseline_inpaint_interp": bool(st.session_state.get("exp_inp_base_interp", True)),
                }

            elif task_id == "color":
                sigma_y = st.number_input(
                    r"Nhiễu đo $\sigma_y$ trên ảnh xám ($0$ = không nhiễu)",
                    min_value=0.0,
                    max_value=0.5,
                    value=float(cfg["sigma_y"]),
                    step=0.01,
                    format="%.2f",
                    key="tcfg_color_sigma",
                )
                task_params = {"sigma_y": float(sigma_y), "num_seeds": 1}

            elif task_id == "deno":
                sigma_y = st.slider(
                    r"Độ lớn nhiễu Gaussian $\sigma_y \in [0, 1]$ (tăng → nhiễu mạnh hơn)",
                    min_value=0.05,
                    max_value=1.50,
                    value=float(cfg["sigma_y"]) if float(cfg["sigma_y"]) >= 0.05 else 0.75,
                    step=0.05,
                    key="tcfg_deno_sigma",
                )
                task_params = {"sigma_y": float(sigma_y)}

            else:  # cs
                c1, c2 = st.columns(2)
                keep_pct = c1.slider(
                    "Tỷ lệ giữ hệ số (%)",
                    min_value=10,
                    max_value=90,
                    value=int(round(float(cfg["keep_ratio"]) * 100)),
                    step=5,
                    key="tcfg_cs_keep_pct",
                    help="Giảm → tỷ lệ nén cao hơn, bài toán khôi phục khó hơn.",
                )
                sigma_y = c2.number_input(
                    r"Nhiễu đo $\sigma_y$",
                    min_value=0.0,
                    max_value=0.5,
                    value=float(cfg["sigma_y"]),
                    step=0.01,
                    format="%.2f",
                    key="tcfg_cs_sigma",
                )
                task_params = {"keep_ratio": float(keep_pct) / 100.0, "perm_seed": 1234, "sigma_y": float(sigma_y)}

            st.session_state["exp_task_cfgs"][task_id] = dict(task_params)

    # ── CARD ②: DATASET (FFHQ / CELEBA) + RUN COUNT + LIVE PREVIEW ───────────
    with col_data:
        with st.container(border=True):
            st.markdown("**② Bộ dữ liệu & Xem trước**")
            dataset_choice = st.radio(
                "Nguồn dữ liệu",
                ["🖼️ FFHQ Test/ (3.000 ảnh)", "📂 CelebA / CelebA-HQ (Thư mục ngoài)"],
                horizontal=True,
                key="exp_dataset_source_radio",
                label_visibility="collapsed",
            )

            valid_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
            selected_items: List[Tuple[str, Any]] = []
            center_crop_square = False
            dataset_source_label = ""

            if "CelebA" in dataset_choice:
                c_path, c_crop = st.columns([2.1, 1.0], vertical_alignment="bottom")
                ext_dir = c_path.text_input(
                    "Thư mục ảnh CelebA / CelebA-HQ",
                    value=default_celeba_dir,
                    key="exp_celeba_dir_path",
                    placeholder="/vol/celeba_hq_64",
                ).strip()
                center_crop_square = c_crop.checkbox(
                    "Cắt vuông tâm",
                    value=True,
                    key="exp_celeba_center_crop",
                    help="Bật cho ảnh chữ nhật (vd. 178×218) để giữ tỷ lệ mặt khi đưa về 64×64.",
                )
                if ext_dir:
                    if os.path.isdir(ext_dir):
                        all_imgs = sorted([f for f in os.listdir(ext_dir) if f.lower().endswith(valid_exts)])
                        selected_items = [(fn, os.path.join(ext_dir, fn)) for fn in all_imgs]
                        dir_name = os.path.basename(ext_dir.rstrip("/")) or "CelebA"
                        dataset_source_label = f"CelebA ({dir_name})"
                        if not selected_items:
                            st.warning("⚠️ Thư mục chưa có ảnh hợp lệ (.png/.jpg/.webp).")
                    else:
                        st.error("❌ Không tìm thấy thư mục.")
                else:
                    st.info("📥 Nhập đường dẫn thư mục ảnh CelebA trên máy để nạp ảnh.")
            else:
                if os.path.isdir(test_dir):
                    all_imgs = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(valid_exts)])
                    selected_items = [(fn, os.path.join(test_dir, fn)) for fn in all_imgs]
                    dataset_source_label = "FFHQ Test/"
                else:
                    st.error("❌ Không tìm thấy thư mục `Test/`.")

            if not selected_items:
                return

            n_total_dataset = len(selected_items)
            preset_counts = [1, 4, 10, 20, 50, 100, 500, 1000]
            run_limit_opts: List[int] = [c for c in preset_counts if c < n_total_dataset]
            run_limit_opts.append(n_total_dataset)

            default_limit = 4 if 4 in run_limit_opts else run_limit_opts[0]
            default_limit_idx = run_limit_opts.index(default_limit)

            def _fmt_run_limit(n_val: int) -> str:
                if n_val == n_total_dataset:
                    return f"Toàn bộ ({n_val:,} ảnh)"
                if n_val == 1:
                    return "1 ảnh (đang xem)"
                if n_val == MIN_IMAGES_FOR_KID:
                    return f"{n_val:,} ảnh (bật KID)"
                if n_val == MIN_IMAGES_FOR_FID:
                    return f"{n_val:,} ảnh (bật KID & FID)"
                return f"{n_val:,} ảnh"

            rc_limit, rc_bs = st.columns([1.35, 1.0], gap="small")
            with rc_limit:
                run_limit = int(
                    st.selectbox(
                        "Số lượng ảnh chạy",
                        run_limit_opts,
                        index=default_limit_idx,
                        format_func=_fmt_run_limit,
                        key=f"exp_run_limit_ui_{n_total_dataset}",
                        help="Chọn số ảnh đánh giá (1 hoặc 4 ảnh để demo nhanh; ≥ 20 ảnh để bật KID; ≥ 50 ảnh để bật FID).",
                    )
                )
            with rc_bs:
                bs_opts = [4, 8, 16, 32, 64, 128, 256]
                bs_default_idx = 4 if ctx.device == "cuda" else 2
                batch_size = st.selectbox(
                    "Batch size",
                    bs_opts,
                    index=bs_default_idx,
                    key="exp_batch_size_ui",
                    help="Số ảnh chạy song song mỗi đợt (GPU CUDA khuyến nghị 64–256; CPU/MPS: 16–32).",
                )

            prev_idx_key = f"exp_prev_idx_{dataset_choice}"
            subset_key = f"exp_rand_subset_{dataset_choice}_{run_limit}"
            saved_indices = st.session_state.get(subset_key)
            has_valid_subset = (
                run_limit < n_total_dataset
                and isinstance(saved_indices, list)
                and len(saved_indices) == run_limit
                and all(0 <= int(i) < n_total_dataset for i in saved_indices)
            )
            is_random_subset = bool(has_valid_subset)

            if is_random_subset:
                eval_indices = [int(i) for i in saved_indices]
            else:
                eval_indices = list(range(run_limit))

            eval_items = [selected_items[i] for i in eval_indices]
            n_eval = len(eval_items)

            if prev_idx_key not in st.session_state or st.session_state[prev_idx_key] >= n_eval:
                st.session_state[prev_idx_key] = 0
            loc_prev_idx = int(st.session_state[prev_idx_key])
            primary_ds_idx = eval_indices[loc_prev_idx]

            preview_meas_seed = int(st.session_state.get("exp_run_seed", 1234)) + loc_prev_idx
            primary_name, primary_src = selected_items[primary_ds_idx]
            primary_pil = _load_pil_face(primary_src, image_size, center_crop_square)
            primary_t01 = transforms.ToTensor()(primary_pil).unsqueeze(0).to(device)
            preview_meas = create_shared_measurement(
                clean_01=primary_t01,
                image_name=primary_name,
                task_id=task_id,
                task_params=task_params,
                config=config,
                device=device,
                measurement_seed=preview_meas_seed,
                simulate=True,
            )

            # Side-by-side preview x -> y + compact inline controls (Random, Preview, Seed)
            pv_x, pv_y, pv_ctrl = st.columns([1.0, 1.0, 1.15], gap="small")
            with pv_x:
                st.image(primary_pil.resize((124, 124), Image.NEAREST), caption=f"Gốc $x$ (`{primary_name}`)", width=124)
            with pv_y:
                st.image(
                    tensor01_to_pil(preview_meas.display_degraded_01).resize((124, 124), Image.NEAREST),
                    caption=r"Đo $y = Hx + z$",
                    width=124,
                )
            with pv_ctrl:
                if run_limit == 1 and n_total_dataset > 1:
                    if st.button(
                        "🎲 Random ảnh khác",
                        width="stretch",
                        key=f"exp_rand_btn_{dataset_choice}_{run_limit}",
                        help=f"Chọn ngẫu nhiên 1 ảnh khác trong {n_total_dataset:,} ảnh để xem và chạy.",
                    ):
                        rng = np.random.default_rng()
                        nxt_ds_idx = int(rng.integers(0, n_total_dataset))
                        if nxt_ds_idx == primary_ds_idx:
                            nxt_ds_idx = (primary_ds_idx + 1) % n_total_dataset
                        st.session_state[subset_key] = [nxt_ds_idx]
                        st.session_state[prev_idx_key] = 0
                        st.rerun()
                elif 1 < run_limit < n_total_dataset:
                    b_rand, b_step = st.columns([1.45, 0.95], gap="small")
                    if b_rand.button(
                        f"🎲 Random {run_limit}",
                        width="stretch",
                        key=f"exp_rand_btn_{dataset_choice}_{run_limit}",
                        help=f"Lấy ngẫu nhiên {run_limit} ảnh mới từ toàn bộ {n_total_dataset:,} ảnh trong kho.",
                    ):
                        rng = np.random.default_rng()
                        sampled = sorted(int(i) for i in rng.choice(n_total_dataset, size=run_limit, replace=False))
                        if sampled == eval_indices and n_total_dataset > run_limit:
                            sampled = sorted(int(i) for i in rng.choice(n_total_dataset, size=run_limit, replace=False))
                        st.session_state[subset_key] = sampled
                        st.session_state[prev_idx_key] = 0
                        st.rerun()
                    if b_step.button(
                        f"👁️ {loc_prev_idx + 1}/{n_eval}",
                        width="stretch",
                        key=f"exp_step_prev_{dataset_choice}_{run_limit}",
                        help="Xem lần lượt từng ảnh trong danh sách sẽ chạy.",
                    ):
                        st.session_state[prev_idx_key] = (loc_prev_idx + 1) % n_eval
                        st.rerun()
                else:
                    if st.button("🎲 Đổi ảnh xem", width="stretch", key=f"exp_rand_prev_{dataset_choice}"):
                        if n_eval > 1:
                            nxt_idx = int(np.random.randint(0, n_eval))
                            if nxt_idx == loc_prev_idx:
                                nxt_idx = (loc_prev_idx + 1) % n_eval
                            st.session_state[prev_idx_key] = nxt_idx
                        else:
                            st.session_state[prev_idx_key] = 0
                        st.rerun()
                s_col1, s_col2 = st.columns(2, gap="small")
                preview_limit = s_col1.number_input(
                    "Ảnh xem",
                    min_value=1,
                    max_value=12,
                    value=4,
                    step=1,
                    key="exp_preview_limit_ui",
                    help="Số ảnh mẫu tối đa vẽ lưới sau khi chạy (metrics luôn tính đủ trên số lượng ảnh chạy).",
                )
                run_seed = s_col2.number_input(
                    "Seed",
                    min_value=0,
                    max_value=999999,
                    value=1234,
                    step=1,
                    key="exp_run_seed",
                    help=r"Cố định seed để mọi phương pháp dùng chung phép đo $y_0$ và tái lập được.",
                )

    # ── CARD ③: ALL COMPARISON METHODS IN COMPACT MULTI-COLUMN GRID ──────────
    with st.container(border=True):
        st.markdown("**③ Phương pháp đối sánh & Cấu hình chính**")

        ordered_methods = get_ordered_methods_for_task(task_id, include_extensions=True)
        sigma_y_cur = float(task_params.get("sigma_y", 0.0))

        selected_method_ids: List[str] = []
        method_display_map: Dict[str, str] = {}

        ddrm_steps = 20
        ddrm_eta = 0.85
        ddrm_etaB = 1.0
        red_steps = 100 if task_id.startswith("sr") else 500
        red_lam = 500.0
        snips_steps = 1000
        snips_c = 0.67
        dgp_steps = 600
        dgp_d_weight = 0.50
        dgp_finetune_g = True

        # 3-4 methods → 1 single balanced row; 5-6 methods → 2 tight rows of 3
        cols_per_row = len(ordered_methods) if len(ordered_methods) <= 4 else 3
        for row_start in range(0, len(ordered_methods), cols_per_row):
            chunk_mids = ordered_methods[row_start : row_start + cols_per_row]
            mcols = st.columns(cols_per_row, gap="small")

            for col_slot, mid in zip(mcols, chunk_mids):
                m_meta = METHOD_CATALOG[mid]
                if bool(m_meta["needs_gan"]):
                    is_available = bool(ctx.gan_ready and gan_bundle is not None)
                elif bool(m_meta["needs_diffusion"]):
                    is_available = bool(ctx.diffusion_ready)
                else:
                    is_available = True
                default_chk = bool(METHOD_DEFAULT_CHECKED.get(mid, False)) and is_available

                if mid == "baseline":
                    card_title = _baseline_display_name(task_id, task_params)
                    if task_id == "cs":
                        card_title = r"Nghịch đảo giả $H^\dagger y$ (Baseline)"
                    short_desc = BASELINE_DESC_BY_TASK.get(task_id, m_meta["desc"])
                elif mid == "h_pinv":
                    card_title = r"Nghịch đảo giả $H^\dagger y$"
                    short_desc = METHOD_SHORT_DESC["h_pinv"]
                else:
                    card_title = m_meta["short"]
                    short_desc = METHOD_SHORT_DESC.get(mid, m_meta["desc"])

                tag_txt = METHOD_SHORT_TAG.get(mid, "")

                with col_slot:
                    with st.container(border=True):
                        checked = st.checkbox(
                            f"**{card_title}** · `{tag_txt}`",
                            value=default_chk,
                            disabled=not is_available,
                            key=f"exp_chk_{task_id}_{mid}",
                        )
                        st.caption(short_desc)

                        if not is_available:
                            if bool(m_meta["needs_gan"]):
                                st.caption(f"⚠️ {ctx.gan_reason or 'Chưa nạp checkpoint GAN .pkl ở Sidebar.'}")
                            else:
                                st.caption("⚠️ Thiếu checkpoint diffusion.")

                        if mid == "baseline":
                            if task_id == "inpainting":
                                use_interp = st.checkbox(
                                    "Nội suy mượt vùng mất",
                                    value=bool(st.session_state.get("exp_inp_base_interp", True)),
                                    key="exp_inp_base_interp",
                                    help="Bật: nội suy mượt từ các điểm ảnh biên xung quanh. Tắt: giữ nguyên vùng che đen.",
                                )
                                task_params["baseline_inpaint_interp"] = bool(use_interp)
                                st.session_state["exp_task_cfgs"][task_id]["baseline_inpaint_interp"] = bool(use_interp)
                            method_display_map[mid] = _baseline_display_name(task_id, task_params)

                        elif mid == "h_pinv":
                            if sigma_y_cur > 0:
                                st.caption(r"⚠️ Đang có $\sigma_y > 0$: $H^\dagger y$ sẽ khuếch đại nhiễu đo rất mạnh.")
                            method_display_map[mid] = "Nghịch đảo giả H†y"

                        elif mid == "mmse_1step":
                            method_display_map[mid] = "MMSE 1 bước"

                        elif mid == "ddrm":
                            dc1, dc2, dc3 = st.columns([1.15, 1.0, 1.0], gap="small")
                            ddrm_steps = dc1.selectbox(
                                "Số bước",
                                [10, 20, 50, 100],
                                index=1,
                                key="exp_ddrm_steps_ui",
                                help="Số lần gọi mạng khuếch tán: tăng → chi tiết kỹ hơn nhưng chậm hơn tuyến tính.",
                            )
                            ddrm_eta = dc2.number_input(
                                r"$\eta$ (ngẫu nhiên)",
                                min_value=0.0,
                                max_value=1.0,
                                value=0.85,
                                step=0.05,
                                format="%.2f",
                                key="exp_ddrm_eta_ui",
                                help=r"Mức ngẫu nhiên sinh chi tiết: tăng (gần $1$) → ảnh sắc nét, tự nhiên hơn (giảm KID/FID); giảm (về $0$) → tất định, ảnh mịn hơn và thường tăng PSNR.",
                            )
                            ddrm_etaB = dc3.number_input(
                                r"$\eta_b$ (bám $y$)",
                                min_value=0.0,
                                max_value=1.0,
                                value=1.0,
                                step=0.05,
                                format="%.2f",
                                key="exp_ddrm_etaB_ui",
                                help=r"Trọng số tin cậy phép đo $y$: tăng (gần $1$) → bám sát dữ liệu đo; giảm → ưu tiên tri thức khuôn mặt của mô hình hơn.",
                            )
                            st.caption(
                                r"Số bước ↑: kỹ & chậm hơn · $\eta$ ↑: sắc nét, tự nhiên hơn (giảm $\eta$ → ảnh mịn hơn) · $\eta_b$ ↑: bám sát $y$."
                            )
                            if abs(ddrm_eta - 0.85) < 1e-6 and abs(ddrm_etaB - 1.0) < 1e-6:
                                method_display_map[mid] = f"DDRM ({ddrm_steps}b)"
                            else:
                                method_display_map[mid] = f"DDRM ({ddrm_steps}b · η={ddrm_eta:.2f}, ηb={ddrm_etaB:.2f})"

                        elif mid == "red_sd":
                            rc1, rc2 = st.columns(2, gap="small")
                            default_red = 100 if task_id.startswith("sr") else 500
                            red_steps = rc1.selectbox(
                                "Số vòng lặp",
                                [20, 100, 500],
                                index=[20, 100, 500].index(default_red),
                                key=f"exp_red_steps_ui_{task_id}",
                                help="Số vòng hạ dốc đứng: tăng → tối ưu sâu hơn nhưng thời gian tăng tuyến tính.",
                            )
                            red_lam = rc2.number_input(
                                r"$\lambda$ (làm mượt)",
                                min_value=50.0,
                                max_value=2000.0,
                                value=500.0,
                                step=50.0,
                                format="%.0f",
                                key="exp_red_lam_ui",
                                help=r"Hệ số chính quy hóa: tăng $\lambda$ → lực làm mượt từ mạng khử nhiễu mạnh hơn (đỡ nhiễu nhưng giảm nét); giảm $\lambda$ → bám sát $Hx \approx y$ hơn.",
                            )
                            st.caption(r"Vòng lặp ↑: tối ưu sâu & chậm hơn · $\lambda$ ↑: kéo ảnh mịn hơn (giảm $\lambda$ → bám sát $Hx \approx y$).")
                            if abs(red_lam - 500.0) < 1e-6:
                                method_display_map[mid] = f"RED-SD ({red_steps}v)"
                            else:
                                method_display_map[mid] = f"RED-SD ({red_steps}v · λ={int(red_lam)})"

                        elif mid == "snips":
                            sc1, sc2 = st.columns(2, gap="small")
                            snips_steps = sc1.selectbox(
                                "Số mốc nhiễu",
                                [1000, 200, 100],
                                index=0,
                                key="exp_snips_steps_ui",
                                help="Số mốc lịch nhiễu đi qua: giảm xuống 100–200 để chạy nhanh hơn 5–10 lần.",
                            )
                            snips_c = sc2.number_input(
                                r"$c$ (cỡ bước)",
                                min_value=0.10,
                                max_value=1.00,
                                value=0.67,
                                step=0.05,
                                format="%.2f",
                                key="exp_snips_c_ui",
                                help=r"Cỡ bước cập nhật Langevin: tăng $c$ → bước nhảy lớn, khám phá mạnh hơn nhưng dễ sinh nhiễu/bất ổn; giảm $c$ → ổn định hơn nhưng hội tụ chậm.",
                            )
                            st.caption(r"Số mốc ↑: bám lịch nhiễu chuẩn & rất chậm · $c$ ↑: bước nhảy lớn (nhạy hơn nhưng dễ bất ổn).")
                            if abs(snips_c - 0.67) < 1e-6:
                                method_display_map[mid] = f"SNIPS ({snips_steps}m)"
                            else:
                                method_display_map[mid] = f"SNIPS ({snips_steps}m · c={snips_c:.2f})"

                        elif mid == "dgp":
                            gc1, gc2 = st.columns(2, gap="small")
                            dgp_steps = gc1.selectbox(
                                "Số bước tối ưu",
                                [300, 600, 1500],
                                index=1,
                                key="exp_dgp_steps_ui",
                                help="Số vòng lặp cập nhật gradient cho mỗi ảnh: tăng → khớp ảnh kỹ hơn nhưng chậm tuyến tính.",
                            )
                            dgp_d_weight = gc2.number_input(
                                r"$\lambda_D$ (trọng số $D$)",
                                min_value=0.0,
                                max_value=2.0,
                                value=0.50,
                                step=0.10,
                                format="%.2f",
                                key="exp_dgp_dweight_ui",
                                help=r"Trọng số hàm mất mát đặc trưng từ bộ phân biệt $D$: tăng $\lambda_D$ → ưu tiên độ sắc nét và tự nhiên; đặt $\lambda_D = 0$ → chỉ tối ưu sai số MSE từng điểm ảnh.",
                            )
                            dgp_finetune_g = st.checkbox(
                                r"Mở khóa tinh chỉnh dần các tầng bộ sinh $G$",
                                value=True,
                                key="exp_dgp_finetune_ui",
                                help=r"Bật: tinh chỉnh dần từ tầng thô đến tầng mịn của StyleGAN2 đúng chuẩn DGP. Tắt: giữ cố định $G$, chỉ tối ưu vector ẩn $w$.",
                            )
                            dgp_note = r"Số bước ↑: kỹ & chậm · $\lambda_D$ ↑: ưu tiên độ tự nhiên từ đặc trưng $D$."
                            if "CelebA" in dataset_choice and "celeba" in os.path.basename(ctx.gan_ckpt_path).lower():
                                dgp_note += " ⚠️ Checkpoint GAN này train trên CelebA."
                            st.caption(dgp_note)
                            ft_tag = "" if dgp_finetune_g else " · cố định G"
                            method_display_map[mid] = f"DGP ({dgp_steps}b{ft_tag})"

                        if checked and is_available:
                            selected_method_ids.append(mid)

        method_params = {
            "ddrm_steps": int(ddrm_steps),
            "ddrm_eta": float(ddrm_eta),
            "ddrm_etaB": float(ddrm_etaB),
            "red_steps": int(red_steps),
            "red_lambda": float(red_lam),
            "snips_steps": int(snips_steps),
            "snips_tau": 1,
            "snips_c": float(snips_c),
            "dgp_steps": int(dgp_steps),
            "dgp_d_weight": float(dgp_d_weight),
            "dgp_finetune_g": bool(dgp_finetune_g),
        }

        # Compact single-row run bar
        can_dist = n_eval >= MIN_IMAGES_FOR_KID
        dist_lbl = (
            f"📏 Tính chỉ số độ chân thực phân phối **KID** & **FID** (Inception-v3 · {n_eval:,} ảnh)"
            if n_eval >= MIN_IMAGES_FOR_FID
            else (
                f"📏 Tính chỉ số khoảng cách phân phối **KID** (Inception-v3 · FID cần $N \\ge {MIN_IMAGES_FOR_FID}$)"
                if can_dist
                else f"📏 Chỉ số phân phối KID/FID cần $N \\ge {MIN_IMAGES_FOR_KID}$ ảnh (đang chọn {n_eval:,})"
            )
        )
        eff_bs_preview = max(1, min(int(batch_size), n_eval))
        if n_eval == n_total_dataset:
            run_scope_lbl = f"toàn bộ {n_eval:,}"
        elif is_random_subset:
            run_scope_lbl = f"{n_eval:,} ảnh ngẫu nhiên / {n_total_dataset:,}"
        else:
            run_scope_lbl = f"{n_eval:,} / {n_total_dataset:,}"
        bar_l, bar_r = st.columns([1.25, 1.25], vertical_alignment="center", gap="small")
        with bar_l:
            dist_help = (
                "KID (Kernel Inception Distance) và FID (Fréchet Inception Distance) đo khoảng cách phân phối đặc trưng "
                "Inception-v3 giữa tập ảnh khôi phục và tập ảnh gốc — phản ánh độ sắc nét & chân thực (càng thấp càng tốt)."
            )
            if can_dist:
                enable_dist_metrics = st.checkbox(
                    dist_lbl,
                    value=True,
                    key="exp_enable_dist_metrics",
                    help=dist_help,
                )
            else:
                st.checkbox(
                    dist_lbl,
                    value=False,
                    disabled=True,
                    key="exp_enable_dist_metrics_off",
                    help=dist_help,
                )
                enable_dist_metrics = False
        with bar_r:
            run_btn = st.button(
                f"🚀 Chạy đối sánh {run_scope_lbl} ảnh ({len(selected_method_ids)} phương pháp · batch {eff_bs_preview})",
                type="primary",
                width="stretch",
                disabled=len(selected_method_ids) == 0,
                key="exp_run_eval_btn",
            )

    # ── EXECUTION ENGINE (SELECTED SUBSET OR FULL DATASET, SHARED y_0, TORCH-FIDELITY) ─
    if run_btn:
        exec_plan: List[Dict[str, Any]] = [
            {
                "method_id": mid,
                "run_key": mid,
                "display_name": method_display_map[mid],
                "seed": int(run_seed),
            }
            for mid in selected_method_ids
        ]

        pbar = st.progress(0.0)
        status_box = st.empty()
        n_total_imgs = len(eval_items)
        eff_batch = max(1, min(int(batch_size), n_total_imgs))
        shared_op = build_task_operator(
            task_id, task_params, config.data.channels, image_size, device
        )

        run_dist = bool(enable_dist_metrics and n_total_imgs >= MIN_IMAGES_FOR_KID)
        total_chunks = (n_total_imgs + eff_batch - 1) // eff_batch
        total_units = total_chunks * len(exec_plan) + (len(exec_plan) if run_dist else 0)
        done_units = 0

        records: List[Dict[str, Any]] = []
        image_rows: List[Dict[str, Any]] = []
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
                    chunk_items = eval_items[chunk_start : chunk_start + eff_batch]
                    chunk_meas: List[SharedMeasurement] = []
                    chunk_row_entries: List[Optional[Dict[str, Any]]] = []

                    for loc_idx, (img_name, img_src) in enumerate(chunk_items):
                        g_idx = chunk_start + loc_idx
                        img_pil = _load_pil_face(img_src, image_size, center_crop_square)
                        img_t01 = transforms.ToTensor()(img_pil).unsqueeze(0).to(device)
                        sm = create_shared_measurement(
                            clean_01=img_t01,
                            image_name=img_name,
                            task_id=task_id,
                            task_params=task_params,
                            config=config,
                            device=device,
                            measurement_seed=int(run_seed) + g_idx,
                            simulate=True,
                            precomputed_operator=shared_op,
                        )
                        chunk_meas.append(sm)
                        if run_dist:
                            _save_tensor01_png(sm.clean_01, os.path.join(orig_png_dir, f"{g_idx:06d}.png"))

                        if g_idx < int(preview_limit):
                            chunk_row_entries.append({
                                "image_name": img_name,
                                "orig_pil": img_pil,
                                "deg_pil": tensor01_to_pil(sm.display_degraded_01),
                                "method_entries": [],
                            })
                        else:
                            chunk_row_entries.append(None)

                    for job in exec_plan:
                        mid = job["method_id"]
                        job_seed = int(job["seed"]) + chunk_start
                        batch_lbl = f"Ảnh {chunk_start + 1}–{chunk_start + len(chunk_items)}/{n_total_imgs:,}"
                        status_box.info(f"⏳ {batch_lbl} · **{job['display_name']}**...")

                        def _cb(step_i: int, step_n: int, _base=done_units, _tot=total_units, _lbl=job["display_name"], _bl=batch_lbl):
                            pbar.progress(min(1.0, (_base + step_i / max(1, step_n)) / max(1, _tot)))
                            status_box.info(f"⏳ {_bl} · **{_lbl}**: bước {step_i}/{step_n}")

                        if mid == "baseline":
                            mres_list = [run_baseline(m_i, config, task_params, seed=job_seed) for m_i in chunk_meas]
                            used_ckpt = "Không dùng"
                        elif mid == "h_pinv":
                            mres_list = [run_h_pinv(m_i, config, seed=job_seed) for m_i in chunk_meas]
                            used_ckpt = "Không dùng"
                        elif mid == "ddrm":
                            mres_list = run_ddrm_batch(
                                chunk_meas, model, config, device,
                                timesteps=int(ddrm_steps), eta=float(ddrm_eta), etaB=float(ddrm_etaB),
                                seed=job_seed, method_id="ddrm", progress_cb=_cb,
                            )
                            used_ckpt = ctx.diffusion_ckpt_label
                        elif mid == "red_sd":
                            mres_list = run_red_sd_batch(
                                chunk_meas, model, config, device,
                                num_iters=int(red_steps), lam=float(red_lam), seed=job_seed, progress_cb=_cb,
                            )
                            used_ckpt = ctx.diffusion_ckpt_label
                        elif mid == "snips":
                            mres_list = run_snips_batch(
                                chunk_meas, model, config, device,
                                timesteps=int(snips_steps), tau=1, c_param=float(snips_c),
                                seed=job_seed, progress_cb=_cb,
                            )
                            used_ckpt = ctx.diffusion_ckpt_label
                        elif mid == "mmse_1step":
                            mres_list = run_mmse_1step_batch(chunk_meas, model, config, device, seed=job_seed)
                            used_ckpt = ctx.diffusion_ckpt_label
                        elif mid == "dgp":
                            if gan_bundle is None:
                                raise RuntimeError("Chưa nạp checkpoint GAN StyleGAN2 (.pkl) cho DGP.")
                            mres_list = run_dgp_batch(
                                chunk_meas, gan_bundle, config, device,
                                total_nfes=int(dgp_steps), d_loss_weight=float(dgp_d_weight),
                                finetune_g=bool(dgp_finetune_g), seed=job_seed, progress_cb=_cb,
                            )
                            used_ckpt = os.path.basename(ctx.gan_ckpt_path)
                        else:
                            raise ValueError(f"Unsupported method_id: {mid}")

                        for loc_idx, (sm, mres, row_entry) in enumerate(zip(chunk_meas, mres_list, chunk_row_entries)):
                            g_idx = chunk_start + loc_idx
                            if run_dist:
                                _save_tensor01_png(
                                    mres.restored_01,
                                    os.path.join(job_png_dirs[job["run_key"]], f"{g_idx:06d}.png"),
                                )

                            psnr_val = compute_psnr(mres.restored_01, sm.clean_01)
                            ssim_val = compute_ssim(mres.restored_01, sm.clean_01)
                            s_per_it = round(mres.elapsed_sec / mres.nfes, 5) if mres.nfes > 0 else None

                            miss_psnr, miss_mse, miss_mae = None, None, None
                            if task_id == "inpainting":
                                mm = compute_inpainting_missing_metrics(
                                    mres.restored_01, sm.clean_01, sm.op_meta["mask_np"]
                                )
                                miss_psnr, miss_mse, miss_mae = mm["missing_psnr"], mm["missing_mse"], mm["missing_mae"]

                            records.append({
                                "image_name": sm.image_name,
                                "task_id": task_id,
                                "task_name": t_info["name"],
                                "H_config": sm.op_meta["summary"],
                                "method_id": mid,
                                "method_display": job["display_name"],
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
                                "psnr": round(psnr_val, 3),
                                "ssim": round(ssim_val, 4),
                                "missing_psnr_ext": round(miss_psnr, 3) if miss_psnr is not None else None,
                                "missing_mse_ext": round(miss_mse, 6) if miss_mse is not None else None,
                                "missing_mae_ext": round(miss_mae, 5) if miss_mae is not None else None,
                            })

                            if row_entry is not None:
                                row_entry["method_entries"].append({
                                    "method_id": mid,
                                    "run_key": job["run_key"],
                                    "name": job["display_name"],
                                    "pil": tensor01_to_pil(mres.restored_01),
                                    "psnr": psnr_val,
                                    "ssim": ssim_val,
                                    "missing_psnr_ext": miss_psnr,
                                    "nfes": mres.nfes,
                                    "runtime": mres.elapsed_sec,
                                    "sec_per_nfe": s_per_it,
                                    "seed": job_seed,
                                })

                        done_units += 1
                        pbar.progress(min(1.0, done_units / max(1, total_units)))

                    for re_dict in chunk_row_entries:
                        if re_dict is not None:
                            image_rows.append(re_dict)

                if run_dist:
                    for job in exec_plan:
                        status_box.info(
                            f"📏 Tính KID/FID (`torch-fidelity`) cho **{job['display_name']}** ({n_total_imgs:,} ảnh)..."
                        )
                        dist_metrics_by_display[job["display_name"]] = compute_distribution_metrics_from_dirs(
                            orig_dir=orig_png_dir,
                            rest_dir=job_png_dirs[job["run_key"]],
                            n_images=n_total_imgs,
                            use_cuda=(ctx.device == "cuda"),
                        )
                        done_units += 1
                        pbar.progress(min(1.0, done_units / max(1, total_units)))

            status_box.success(f"✅ Hoàn tất {len(exec_plan)} phương pháp trên **{n_total_imgs:,} ảnh**.")

            config_payload = {
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                "actual_condition": actual_cond_str,
                "dataset_label": dataset_source_label,
                "image_size": image_size,
                "n_images": n_total_imgs,
                "dataset_total_images": n_total_dataset,
                "run_limit": int(run_limit),
                "is_random_subset": bool(is_random_subset),
                "selected_image_names": [fn for fn, _ in eval_items[:100]],
                "batch_size": eff_batch,
                "center_crop_square": bool(center_crop_square),
                "device": ctx.device,
                "diffusion_checkpoint": ctx.diffusion_ckpt_path,
                "task_id": task_id,
                "task_name": t_info["name"],
                "task_params": task_params,
                "H_summary": preview_meas.op_meta["summary"],
                "ssim_protocol": "Wang et al. (2004) valid convolution (padding=0)",
                "perceptual_metrics_protocol": "torch-fidelity (TF Inception-v3)" if run_dist else "skipped",
                "distribution_metrics": dist_metrics_by_display,
                "seed": int(run_seed),
                "method_params": method_params,
                "evaluated_methods": [
                    {"method_id": j["method_id"], "display_name": j["display_name"], "seed": j["seed"]}
                    for j in exec_plan
                ],
            }

            per_image_df = build_per_image_dataframe(records)
            summary_df = build_task_summary_dataframe(records, dist_metrics_by_display=dist_metrics_by_display)
            comp_png = build_comparison_figure_png(
                image_rows=image_rows,
                title=f"{t_info['short']} | N={n_total_imgs:,} | σ_y={float(task_params.get('sigma_y', 0.0)):.3f}",
                subtitle=f"{actual_cond_str} | {preview_meas.op_meta['summary']}",
                cell_size=max(128, min(image_size * zoom_factor, 184)),
            )
            zip_bytes = build_report_zip_bytes(per_image_df, summary_df, config_payload, comp_png, image_rows)

            saved_path = ""
            if results_dir:
                ts_save = config_payload["timestamp"].replace(":", "").replace("-", "")
                out_dir = os.path.join(results_dir, f"{task_id}_{n_total_imgs}imgs_{ts_save}")
                os.makedirs(out_dir, exist_ok=True)
                per_image_df.to_csv(os.path.join(out_dir, "per_image_metrics.csv"), index=False, encoding="utf-8-sig")
                summary_df.to_csv(os.path.join(out_dir, "task_summary.csv"), index=False, encoding="utf-8-sig")
                with open(os.path.join(out_dir, "experiment_config.json"), "w", encoding="utf-8") as f_cfg:
                    json.dump(config_payload, f_cfg, ensure_ascii=False, indent=2, default=str)
                with open(os.path.join(out_dir, "comparison_figure.png"), "wb") as f_png:
                    f_png.write(comp_png)
                with open(os.path.join(out_dir, "report.zip"), "wb") as f_zip:
                    f_zip.write(zip_bytes)
                saved_path = out_dir

            st.session_state["ddrm_exp_run"] = {
                "task_id": task_id,
                "task_name": t_info["name"],
                "actual_condition": actual_cond_str,
                "n_total_imgs": n_total_imgs,
                "per_image_df": per_image_df,
                "summary_df": summary_df,
                "image_rows": image_rows,
                "config_payload": config_payload,
                "comp_png": comp_png,
                "zip_bytes": zip_bytes,
                "saved_path": saved_path,
            }
        except Exception as exc:
            status_box.error(f"❌ Lỗi khi chạy đối sánh: {exc}")
            st.exception(exc)

    # ── CARD ④: RESULTS DIRECTLY ON MAIN VIEW (NO EXTRA SUB-TABS) ────────────
    if "ddrm_exp_run" not in st.session_state:
        with st.expander("📐 Lý giải & Công thức chuẩn của các chỉ số đánh giá (PSNR, SSIM, KID, FID, NFEs, Tốc độ)", expanded=False):
            render_metrics_formula_guide()
        return

    run_data = st.session_state["ddrm_exp_run"]
    n_run_imgs = int(run_data["n_total_imgs"])

    with st.container(border=True):
        st.markdown(
            f"**④ Kết quả đối sánh — {run_data['task_name']}** "
            f"· `{run_data['actual_condition']}` · **{n_run_imgs:,} ảnh**"
        )
        if run_data.get("saved_path"):
            st.caption(f"💾 Đã tự động lưu báo cáo bền vững tại `{run_data['saved_path']}`")
        st.dataframe(run_data["summary_df"], width="stretch", hide_index=True)
        st.caption(
            r"**PSNR** ↑ · **SSIM** ↑ (càng cao càng sát ảnh gốc)  |  "
            r"**KID ($\times 10^3$)** ↓ · **FID** ↓ (càng thấp ảnh càng tự nhiên)  |  "
            r"**NFEs** ↓ · **Thời gian TB** ↓ · **Tốc độ (`s/it`)** ↓ (càng nhỏ càng nhanh)."
        )
        with st.expander("📐 Lý giải & Công thức chuẩn của các chỉ số đánh giá (PSNR, SSIM, KID, FID, NFEs, Tốc độ)", expanded=False):
            render_metrics_formula_guide()

        # Export toolbar directly under summary matrix
        ts_tag = run_data["config_payload"]["timestamp"].replace(":", "").replace("-", "")
        base_name = f"ddrm_{run_data['task_id']}_{ts_tag}"
        e1, e2, e3, e4, e5 = st.columns(5, gap="small")
        e1.download_button(
            "📄 CSV từng ảnh",
            data=run_data["per_image_df"].to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{base_name}_per_image.csv",
            mime="text/csv",
            width="stretch",
            key="exp_dl_per_img_csv",
        )
        e2.download_button(
            "📊 CSV tổng hợp",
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
            "🖼️ Hình PNG",
            data=run_data["comp_png"],
            file_name=f"{base_name}_comparison.png",
            mime="image/png",
            width="stretch",
            key="exp_dl_comp_png",
        )
        e5.download_button(
            "📦 ZIP trọn bộ",
            data=run_data["zip_bytes"],
            file_name=f"{base_name}_report.zip",
            mime="application/zip",
            width="stretch",
            key="exp_dl_zip",
        )

        # Compact trade-off charts
        _render_tradeoff_charts(run_data["summary_df"])

        # Visual preview grid (capped at preview_limit)
        if run_data["image_rows"]:
            comp_w = min(max(image_size * zoom_factor, 120), 172)
            for row in run_data["image_rows"]:
                card_items: List[Dict[str, Any]] = [
                    {"title": f"Gốc `{row['image_name']}`", "pil": row["orig_pil"], "foot": "GT"},
                    {"title": "Phép đo $y$", "pil": row["deg_pil"], "foot": "Đầu vào"},
                ]
                for me in row["method_entries"]:
                    foot = f"{me['psnr']:.2f} dB · {me['ssim']:.3f} · {me['nfes']} NFEs"
                    if me.get("missing_psnr_ext") is not None:
                        foot += f" · mất {me['missing_psnr_ext']:.2f} dB"
                    card_items.append({"title": me["name"], "pil": me["pil"], "foot": foot})

                per_line = min(len(card_items), 6)
                for st_i in range(0, len(card_items), per_line):
                    sub_items = card_items[st_i : st_i + per_line]
                    gcols = st.columns(len(sub_items), gap="small")
                    for gc, it in zip(gcols, sub_items):
                        with gc:
                            st.image(it["pil"].resize((comp_w, comp_w), Image.NEAREST), width=comp_w)
                            st.caption(f"**{it['title']}**  \n{it['foot']}")

            # Optional details tucked cleanly into collapsed expanders
            first_row = run_data["image_rows"][0]
            slider_choices: Dict[str, Image.Image] = {
                "Phép đo y": first_row["deg_pil"],
                "Ảnh gốc": first_row["orig_pil"],
            }
            for me in first_row["method_entries"]:
                slider_choices[me["name"]] = me["pil"]

            with st.expander("↔️ Thanh trượt so sánh trực tiếp 2 ảnh", expanded=False):
                keys_sl = list(slider_choices.keys())
                sc1, sc2 = st.columns(2)
                left_c = sc1.selectbox("Trái", keys_sl, index=0, key="exp_slider_left")
                right_c = sc2.selectbox("Phải", keys_sl, index=len(keys_sl) - 1, key="exp_slider_right")
                _, sl_c, _ = st.columns([1, 3, 1])
                with sl_c:
                    cw = max(min(image_size * zoom_factor, 360), 280)
                    render_compare_slider(
                        slider_choices[left_c].resize((cw, cw), Image.NEAREST),
                        slider_choices[right_c].resize((cw, cw), Image.NEAREST),
                        width=cw,
                        height=cw,
                        key=f"exp_cmp_{run_data['task_id']}_{len(keys_sl)}",
                        label_left=left_c,
                        label_right=right_c,
                    )

        with st.expander("📋 Bảng số liệu chi tiết từng ảnh", expanded=False):
            st.dataframe(run_data["per_image_df"], width="stretch", hide_index=True)
