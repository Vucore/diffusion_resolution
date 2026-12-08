"""
experiment_methods.py
---------------------
Implements all unconditional restoration methods, model loaders (Simple UNet, OpenAI
Guided-Diffusion Unconditional, and GAN priors for DGP), exact image quality metrics
(PSNR, Wang-2004 valid SSIM, torch-fidelity KID/FID, inpainting missing-region metrics).

Every method consumes the exact same SharedMeasurement (shared y_0, H_funcs, sigma_0)
to guarantee strictly fair multi-method comparisons.
"""

from __future__ import annotations

import inspect
import math
import os
import pickle
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from datasets import data_transform, inverse_data_transform
from experiment_spec import SharedMeasurement
from functions.denoising import compute_alpha, efficient_generalized_steps
from models.diffusion import Model
from runners.diffusion import get_beta_schedule


# ─────────────────────────────────────────────────────────────────────────────
# 1. EXACT METRICS (PSNR, SSIM, INPAINTING MISSING-REGION METRICS)
# ─────────────────────────────────────────────────────────────────────────────

def compute_psnr(pred_01: torch.Tensor, target_01: torch.Tensor) -> float:
    """PSNR (dB) on [0, 1] tensors of shape (1, C, H, W) or (C, H, W)."""
    p = pred_01.detach().float().clamp(0.0, 1.0)
    t = target_01.detach().float().clamp(0.0, 1.0)
    mse = torch.mean((p - t) ** 2).item()
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def _gaussian_window_2d(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    win_2d = torch.outer(g, g).unsqueeze(0).unsqueeze(0)
    return win_2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(pred_01: torch.Tensor, target_01: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> float:
    """
    Standard Wang et al. (2004) SSIM on [0, 1] images using valid convolution (padding=0).
    Avoids zero-padding border inflation (which biases 64x64 SSIM upward by +0.04..+0.10).
    """
    p = pred_01.detach().float().clamp(0.0, 1.0)
    t = target_01.detach().float().clamp(0.0, 1.0)
    if p.ndim == 3:
        p = p.unsqueeze(0)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    _, channels, h, w = p.shape
    win_sz = min(window_size, h, w)
    if win_sz % 2 == 0:
        win_sz = max(1, win_sz - 1)
    window = _gaussian_window_2d(win_sz, sigma, channels, p.device)

    mu1 = F.conv2d(p, window, padding=0, groups=channels)
    mu2 = F.conv2d(t, window, padding=0, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (F.conv2d(p * p, window, padding=0, groups=channels) - mu1_sq).clamp_min(0.0)
    sigma2_sq = (F.conv2d(t * t, window, padding=0, groups=channels) - mu2_sq).clamp_min(0.0)
    sigma12 = F.conv2d(p * t, window, padding=0, groups=channels) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / den.clamp_min(1e-12)
    return float(ssim_map.mean().item())


def compute_inpainting_missing_metrics(
    pred_01: torch.Tensor,
    target_01: torch.Tensor,
    mask_np: np.ndarray,
) -> Dict[str, float]:
    """
    Group extension metric (*) for Inpainting: error strictly over missing pixels (mask == 0).
    Returns missing_mse, missing_mae, missing_psnr.
    """
    p = pred_01.detach().float().clamp(0.0, 1.0).squeeze(0)  # (C, H, W)
    t = target_01.detach().float().clamp(0.0, 1.0).squeeze(0)
    miss = torch.from_numpy((mask_np == 0)).to(p.device).unsqueeze(0).expand_as(p)
    if not miss.any():
        return {"missing_mse": 0.0, "missing_mae": 0.0, "missing_psnr": 100.0}
    diff = p[miss] - t[miss]
    mse = float(torch.mean(diff ** 2).item())
    mae = float(torch.mean(diff.abs()).item())
    psnr = 100.0 if mse <= 1e-12 else float(10.0 * math.log10(1.0 / mse))
    return {"missing_mse": mse, "missing_mae": mae, "missing_psnr": psnr}


# Sample-size guardrails aligned with DDRM Appendix F (p. 20)
MIN_IMAGES_FOR_KID = 20
RECOMMENDED_IMAGES_FOR_KID = 100
MIN_IMAGES_FOR_FID = 50
RECOMMENDED_IMAGES_FOR_FID = 2048


def _save_tensor01_png(t01: torch.Tensor, path: str) -> None:
    arr = t01.detach().cpu().float().clamp(0.0, 1.0)
    if arr.ndim == 4:
        arr = arr[0]
    u8 = (arr.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, format="PNG")


def compute_distribution_metrics_from_dirs(
    orig_dir: str,
    rest_dir: str,
    n_images: int,
    use_cuda: bool = False,
) -> Dict[str, Any]:
    """
    Computes exact DDRM paper perceptual metrics via `torch-fidelity` directly from two PNG directories:
      - KID x 10^3 (exact unbiased MMD^2; kid_subsets=1 when N<=1000, kid_subsets=100 & subset=1000 when N>1000)
      - FID when N >= 50 (with explicit small-N covariance bias warning when N < 2048).
    """
    n = int(n_images)
    out: Dict[str, Any] = {
        "n_samples": n,
        "kid_x1e3": None,
        "kid_std_x1e3": None,
        "fid": None,
        "kid_subset_size": None,
        "note": "",
        "error": None,
    }
    if n < MIN_IMAGES_FOR_KID:
        out["note"] = (
            f"Chưa tính KID/FID (N={n} < {MIN_IMAGES_FOR_KID}; chuẩn paper: KID ở 1.000 ảnh, FID ở 50.000 ảnh)."
        )
        return out

    try:
        import torch_fidelity  # type: ignore
    except ImportError:
        out["error"] = "Thiếu thư viện `torch-fidelity` (không dùng gần đúng để tránh sai lệch)."
        out["note"] = out["error"]
        return out

    do_kid = n >= MIN_IMAGES_FOR_KID
    do_fid = n >= MIN_IMAGES_FOR_FID
    kid_subset = min(1000, n)
    kid_subsets = 100 if n > 1000 else 1
    out["kid_subset_size"] = kid_subset

    notes: List[str] = []
    if n < RECOMMENDED_IMAGES_FOR_KID:
        notes.append(f"KID đo trên N={n} ảnh (phương sai cao hơn chuẩn paper 1.000 ảnh).")
    if not do_fid:
        notes.append(f"Khóa FID vì N={n} < {MIN_IMAGES_FOR_FID} (hiệp phương sai Inception suy biến).")
    elif n < RECOMMENDED_IMAGES_FOR_FID:
        notes.append(f"FID ở N={n} < {RECOMMENDED_IMAGES_FOR_FID} có chệch dương cỡ mẫu nhỏ (paper chỉ báo cáo FID ở 50K ảnh).")

    try:
        metrics = torch_fidelity.calculate_metrics(
            input1=rest_dir,
            input2=orig_dir,
            cuda=bool(use_cuda and torch.cuda.is_available()),
            isc=False,
            fid=do_fid,
            kid=do_kid,
            kid_subsets=kid_subsets,
            kid_subset_size=kid_subset,
            save_cpu_ram=True,
            verbose=False,
        )
        if do_kid and "kernel_inception_distance_mean" in metrics:
            out["kid_x1e3"] = round(float(metrics["kernel_inception_distance_mean"]) * 1000.0, 2)
            if kid_subsets > 1:
                out["kid_std_x1e3"] = round(float(metrics.get("kernel_inception_distance_std", 0.0)) * 1000.0, 2)
        if do_fid and "frechet_inception_distance" in metrics:
            out["fid"] = round(float(metrics["frechet_inception_distance"]), 2)
        out["note"] = " ".join(notes) if notes else f"Chuẩn torch-fidelity (N={n}, subset={kid_subset})."
    except Exception as exc:
        out["error"] = f"Không tính được KID/FID qua torch-fidelity: {exc}"
        out["note"] = out["error"]

    return out


def compute_distribution_metrics_torch_fidelity(
    orig_tensors_01: List[torch.Tensor],
    restored_tensors_01: List[torch.Tensor],
    use_cuda: bool = False,
    orig_dir_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience wrapper saving tensor lists to temporary PNG dirs and calling `compute_distribution_metrics_from_dirs`."""
    n = min(len(orig_tensors_01), len(restored_tensors_01))
    if n < MIN_IMAGES_FOR_KID:
        return compute_distribution_metrics_from_dirs("", "", n, use_cuda=use_cuda)

    with tempfile.TemporaryDirectory(prefix="ddrm_fid_rest_") as rest_dir:
        for idx in range(n):
            _save_tensor01_png(restored_tensors_01[idx], os.path.join(rest_dir, f"{idx:06d}.png"))

        if orig_dir_override and os.path.isdir(orig_dir_override):
            return compute_distribution_metrics_from_dirs(orig_dir_override, rest_dir, n, use_cuda=use_cuda)

        with tempfile.TemporaryDirectory(prefix="ddrm_fid_orig_") as orig_dir:
            for idx in range(n):
                _save_tensor01_png(orig_tensors_01[idx], os.path.join(orig_dir, f"{idx:06d}.png"))
            return compute_distribution_metrics_from_dirs(orig_dir, rest_dir, n, use_cuda=use_cuda)


# ─────────────────────────────────────────────────────────────────────────────
# 2. DIFFUSION SCHEDULE HELPER & COLOR SPACE UTILS (YCbCr BT.601)
# ─────────────────────────────────────────────────────────────────────────────

def get_betas_tensor(config: Any, device: torch.device) -> torch.Tensor:
    betas = get_beta_schedule(
        beta_schedule=config.diffusion.beta_schedule,
        beta_start=config.diffusion.beta_start,
        beta_end=config.diffusion.beta_end,
        num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps,
    )
    return torch.from_numpy(betas).float().to(device)


def rgb_to_ycbcr(rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BT.601 RGB in [0, 1] -> (Y, Cb, Cr) each of shape (B, 1, H, W)."""
    r = rgb[:, 0:1]
    g = rgb[:, 1:2]
    b = rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y, cb, cr


def ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    """BT.601 (Y, Cb, Cr) -> RGB in [0, 1] of shape (B, 3, H, W)."""
    cb_shift = cb - 0.5
    cr_shift = cr - 0.5
    r = y + 1.402 * cr_shift
    g = y - 0.344136 * cb_shift - 0.714136 * cr_shift
    b = y + 1.772 * cb_shift
    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


def _strip_module_prefix(states: Any) -> Dict[str, torch.Tensor]:
    if isinstance(states, list):
        states = states[0]
    if isinstance(states, dict) and "state_dict" in states and isinstance(states["state_dict"], dict):
        states = states["state_dict"]
    if isinstance(states, dict) and any(k.startswith("module.") for k in states.keys()):
        return {k[len("module."):] if k.startswith("module.") else k: v for k, v in states.items()}
    return states


# ─────────────────────────────────────────────────────────────────────────────
# 3. MODEL LOADERS: SIMPLE UNET, OPENAI UNCONDITIONAL UNET, GAN PRIOR
# ─────────────────────────────────────────────────────────────────────────────

def load_simple_diffusion_model(config: Any, ckpt_path: str, device: torch.device) -> nn.Module:
    model = Model(config)
    states = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(_strip_module_prefix(states), strict=True)
    model.to(device)
    model.eval()
    return model


def _openai_uncond_defaults(image_size: int) -> Dict[str, Any]:
    """Official OpenAI guided-diffusion unconditional UNet defaults."""
    if image_size in (256, 512):
        return dict(
            image_size=image_size,
            class_cond=False,
            learn_sigma=True,
            num_channels=256,
            num_res_blocks=2,
            channel_mult="",
            num_heads=4,
            num_head_channels=64,
            num_heads_upsample=-1,
            attention_resolutions="32,16,8",
            dropout=0.0,
            use_checkpoint=False,
            use_scale_shift_norm=True,
            resblock_updown=True,
            use_fp16=False,
            use_new_attention_order=False,
        )
    return dict(
        image_size=image_size,
        class_cond=False,
        learn_sigma=True,
        num_channels=128,
        num_res_blocks=2,
        channel_mult="",
        num_heads=4,
        num_head_channels=64,
        num_heads_upsample=-1,
        attention_resolutions="16,8",
        dropout=0.0,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        resblock_updown=True,
        use_fp16=False,
        use_new_attention_order=False,
    )


def load_openai_uncond_diffusion(
    image_size: int,
    diffusion_ckpt_path: str,
    device: torch.device,
) -> nn.Module:
    """Loads an unconditional OpenAI guided-diffusion UNet checkpoint."""
    from guided_diffusion.script_util import create_model

    model = create_model(**_openai_uncond_defaults(image_size))
    states = torch.load(diffusion_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(_strip_module_prefix(states), strict=True)
    model.to(device)
    model.eval()
    return model


class SimpleDCGANGenerator(nn.Module):
    """
    Lightweight standard DCGAN-64 Generator architecture for face-64 GAN checkpoints
    when users supply a 64x64 face GAN state_dict for DGP.
    """

    def __init__(self, z_dim: int = 128, ngf: int = 64, channels: int = 3):
        super().__init__()
        self.z_dim = z_dim
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf, channels, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, class_label: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.net(z.view(z.size(0), self.z_dim, 1, 1))


def load_gan_generator(
    ckpt_path: str,
    arch: str,
    image_size: int,
    device: torch.device,
) -> Tuple[nn.Module, int, bool]:
    """
    Loads a GAN generator for DGP restoration.
    Supports:
      - TorchScript or pickled nn.Module (.pt/.pth)
      - pytorch-pretrained-biggan BigGAN-256 / BigGAN-128 (if package installed)
      - Standard DCGAN-64 face state_dict
    Returns (generator_module, z_dim, requires_class_label).
    """
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError("Cần checkpoint GAN tương thích")

    # 1. Try TorchScript first
    try:
        scripted = torch.jit.load(ckpt_path, map_location=device)
        scripted.eval()
        z_dim = int(getattr(scripted, "z_dim", 128))
        req_cls = bool(getattr(scripted, "requires_class", arch.startswith("biggan")))
        return scripted, z_dim, req_cls
    except Exception:
        pass

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(payload, nn.Module):
        payload.to(device)
        payload.eval()
        z_dim = int(getattr(payload, "z_dim", 128))
        req_cls = bool(getattr(payload, "requires_class", arch.startswith("biggan")))
        return payload, z_dim, req_cls

    # 2. BigGAN via pytorch_pretrained_biggan if installed
    if arch in ("biggan256", "biggan128"):
        try:
            from pytorch_pretrained_biggan import BigGAN, BigGANConfig  # type: ignore

            cfg = BigGANConfig(output_dim=256 if arch == "biggan256" else 128)
            gen = BigGAN(cfg)
            states = _strip_module_prefix(payload)
            gen.load_state_dict(states, strict=False)
            gen.to(device)
            gen.eval()
            return gen, 128, True
        except ImportError as exc:
            raise RuntimeError(
                "Checkpoint BigGAN yêu cầu gói `pytorch-pretrained-biggan` hoặc xuất dạng TorchScript module."
            ) from exc

    # 3. DCGAN-64 face state_dict
    if arch == "dcgan64" and image_size == 64:
        states = _strip_module_prefix(payload)
        w0 = states.get("net.0.weight")
        z_dim = int(w0.shape[0]) if w0 is not None else 128
        ngf = int(w0.shape[1] // 8) if w0 is not None else 64
        gen = SimpleDCGANGenerator(z_dim=z_dim, ngf=ngf)
        gen.load_state_dict(states, strict=True)
        gen.to(device)
        gen.eval()
        return gen, z_dim, False

    raise RuntimeError(
        f"Không thể khớp kiến trúc GAN `{arch}` ({image_size}×{image_size}) với checkpoint `{os.path.basename(ckpt_path)}`. "
        "Cần checkpoint GAN tương thích."
    )


@dataclass
class StyleGAN2Bundle:
    """Loaded StyleGAN2 / Diffusion-StyleGAN2 (G_ema + D) bundle with instant weight-reset snapshot."""

    G_ema: nn.Module
    D: Optional[nn.Module]
    z_dim: int
    c_dim: int
    img_resolution: int
    ckpt_path: str
    orig_g_state: Dict[str, torch.Tensor]
    d_extra_arg: Optional[str] = None  # e.g. "t" if timestep-conditioned discriminator
    d_call_spec: Optional[Dict[str, Any]] = None  # auto-probed verified (c, t) calling spec for D
    is_stylegan2: bool = True


def _ensure_stylegan2_import_paths() -> None:
    """Adds Diffusion-StyleGAN2 / StyleGAN2-ADA repo dirs to sys.path so .pkl unpickling finds torch_utils & dnnlib."""
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    proj_root = os.path.abspath(os.path.join(cur_dir, ".."))
    candidates = [
        os.environ.get("STYLEGAN2_REPO_DIR", ""),
        "/opt/diffusion-gan/diffusion-stylegan2",
        os.path.join(proj_root, "vendor", "diffusion-stylegan2"),
        os.path.join(proj_root, "diffusion-stylegan2"),
    ]
    for p in candidates:
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _disable_stylegan2_custom_ops_if_needed(device: torch.device) -> None:
    """Disables StyleGAN2 CUDA JIT plugins on CPU/MPS or when nvcc is unavailable."""
    use_cuda_ops = device.type == "cuda"
    if use_cuda_ops:
        try:
            import shutil

            if shutil.which("nvcc") is None:
                use_cuda_ops = False
        except Exception:
            use_cuda_ops = False

    if not use_cuda_ops:
        for mod_name, attr in (
            ("torch_utils.ops.conv2d_gradfix", "enabled"),
            ("torch_utils.ops.grid_sample_gradfix", "enabled"),
        ):
            try:
                mod = __import__(mod_name, fromlist=[attr])
                setattr(mod, attr, False)
            except Exception:
                pass
        for mod_name in ("torch_utils.ops.bias_act", "torch_utils.ops.upfirdn2d"):
            try:
                mod = __import__(mod_name, fromlist=["_init"])
                if hasattr(mod, "_plugin"):
                    mod._plugin = None
                if hasattr(mod, "_init"):
                    mod._init = lambda: False
            except Exception:
                pass


def load_stylegan2_bundle(ckpt_path: str, device: torch.device) -> StyleGAN2Bundle:
    """
    Loads a pretrained StyleGAN2 / Diffusion-StyleGAN2 .pkl checkpoint containing BOTH G_ema and D
    (e.g. diffusion-stylegan2-celeba.pkl at 64x64 or NVIDIA stylegan2-ffhq-256x256.pkl).
    Also supports PyTorch dict checkpoints {"G_ema": ..., "D": ...} for local/custom models.
    """
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint GAN tại `{ckpt_path}`.")

    _ensure_stylegan2_import_paths()
    _disable_stylegan2_custom_ops_if_needed(device)

    data: Any = None
    if ckpt_path.lower().endswith(".pkl"):
        try:
            import legacy  # type: ignore

            with open(ckpt_path, "rb") as f:
                data = legacy.load_network_pkl(f)
        except Exception:
            with open(ckpt_path, "rb") as f:
                data = pickle.load(f)
    else:
        data = torch.load(ckpt_path, map_location=device, weights_only=False)

    if not isinstance(data, dict):
        raise RuntimeError(
            "Checkpoint GAN không ở định dạng dict chứa `G_ema` (hoặc `G`) và `D`. "
            "Vui lòng dùng file `.pkl` chuẩn StyleGAN2 / Diffusion-StyleGAN2."
        )

    G_ema = data.get("G_ema") or data.get("G")
    D = data.get("D")
    if not isinstance(G_ema, nn.Module):
        raise RuntimeError("Không tìm thấy Generator (`G_ema` / `G`) hợp lệ trong checkpoint GAN.")

    G_ema = G_ema.to(device).eval()
    if isinstance(D, nn.Module):
        D = D.to(device).eval()
        for p in D.parameters():
            p.requires_grad_(False)
    else:
        D = None

    is_sg2 = hasattr(G_ema, "mapping") and hasattr(G_ema, "synthesis")
    z_dim = int(getattr(G_ema, "z_dim", 512))
    c_dim = int(getattr(G_ema, "c_dim", 0))
    img_res = int(getattr(G_ema, "img_resolution", 64))

    d_extra_arg: Optional[str] = None
    d_call_spec: Optional[Dict[str, Any]] = None
    if D is not None:
        try:
            params = list(inspect.signature(D.forward).parameters.keys())
            for cand in ("t", "timestep", "sigma", "t_emb"):
                if cand in params:
                    d_extra_arg = cand
                    break
        except Exception:
            d_extra_arg = None
        d_call_spec = _probe_discriminator_call_spec(
            D=D,
            img_res=img_res,
            c_dim=c_dim,
            d_extra_arg=d_extra_arg,
            device=device,
            force_fp32=(device.type != "cuda"),
        )

    orig_g_state = {k: v.detach().clone() for k, v in G_ema.state_dict().items()}
    return StyleGAN2Bundle(
        G_ema=G_ema,
        D=D,
        z_dim=z_dim,
        c_dim=c_dim,
        img_resolution=img_res,
        ckpt_path=ckpt_path,
        orig_g_state=orig_g_state,
        d_extra_arg=d_extra_arg,
        d_call_spec=d_call_spec,
        is_stylegan2=is_sg2,
    )


def _infer_d_t_candidate_widths(D: nn.Module) -> List[int]:
    """Collects plausible 2D feature widths for Discriminator timestep input `t` across all submodules of D."""
    widths: List[int] = []
    # Check D and all its submodules (catches D.mapping, D.t_mapping, D.mapping_t, D.b4.*, etc.)
    for obj in D.modules():
        for attr in ("t_dim", "c_dim", "num_t", "t_channels"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and 0 < val <= 4096 and val not in widths:
                widths.append(val)
        embed = getattr(obj, "embed", None)
        if embed is not None:
            inf = getattr(embed, "in_features", None)
            if isinstance(inf, int) and 0 < inf <= 4096 and inf not in widths:
                widths.append(inf)
    for fallback in (1, 1000, 128, 256, 512):
        if fallback not in widths:
            widths.append(fallback)
    return widths


def _probe_discriminator_call_spec(
    D: nn.Module,
    img_res: int,
    c_dim: int,
    d_extra_arg: Optional[str],
    device: torch.device,
    force_fp32: bool,
) -> Optional[Dict[str, Any]]:
    """
    Runs a fast 1-image dummy forward probe on Discriminator D at load time to discover and verify
    the exact (c, t) tensor shapes (e.g. 2D (B, t_dim) one-hot/scalar for Diffusion-StyleGAN2 vs 1D (B,) vs None).
    """
    dummy = torch.zeros(1, 3, img_res, img_res, device=device, dtype=torch.float32)
    c_modes = ["zeros", "none"] if c_dim > 0 else ["none", "zeros"]
    candidates: List[Dict[str, Any]] = []

    if d_extra_arg is not None:
        widths = _infer_d_t_candidate_widths(D)
        for c_mode in c_modes:
            for w in widths:
                candidates.append({
                    "c_mode": c_mode,
                    "t_arg": d_extra_arg,
                    "t_ndim": 2,
                    "t_width": w,
                    "t_onehot": (w > 1),
                    "pass_fp32": force_fp32,
                })
            candidates.append({
                "c_mode": c_mode,
                "t_arg": d_extra_arg,
                "t_ndim": 1,
                "t_width": 0,
                "t_onehot": False,
                "pass_fp32": force_fp32,
            })
            candidates.append({
                "c_mode": c_mode,
                "t_arg": None,
                "t_ndim": 0,
                "t_width": 0,
                "t_onehot": False,
                "pass_fp32": force_fp32,
            })
    else:
        for c_mode in c_modes:
            candidates.append({
                "c_mode": c_mode,
                "t_arg": None,
                "t_ndim": 0,
                "t_width": 0,
                "t_onehot": False,
                "pass_fp32": force_fp32,
            })

    with torch.no_grad():
        for spec in candidates:
            for pass_fp32 in ([True, False] if force_fp32 else [False]):
                test_spec = dict(spec)
                test_spec["pass_fp32"] = pass_fp32
                try:
                    feats = _extract_d_features(D, dummy, c_dim, d_extra_arg, force_fp32, d_call_spec=test_spec)
                    if feats:
                        test_spec["n_feats"] = len(feats)
                        return test_spec
                except Exception:
                    continue
    return None


def _y_vec_to_img_m11(y_vec: torch.Tensor, meas: SharedMeasurement, config: Any) -> torch.Tensor:
    """Projects a measurement vector y in [-1, 1] into a differentiable (B, 3, H, W) image for Discriminator loss."""
    b_sz = y_vec.shape[0]
    c = config.data.channels
    sz = config.data.image_size
    tid = meas.task_id
    if tid in ("sr_block", "sr_bicubic"):
        y_dim = int(meas.op_meta["y_dim"])
        lr = y_vec.view(b_sz, c, y_dim, y_dim)
        return F.interpolate(lr, size=(sz, sz), mode="bicubic", align_corners=False)
    if tid in ("deblur_uni", "deblur_aniso", "deblur_gauss", "deno"):
        return y_vec.view(b_sz, c, sz, sz)
    if tid == "color":
        return y_vec.view(b_sz, 1, sz, sz).repeat(1, 3, 1, 1)
    # inpainting / cs
    return meas.H_funcs.H_pinv(y_vec).view(b_sz, c, sz, sz)


def _extract_d_features(
    D: nn.Module,
    img_m11: torch.Tensor,
    c_dim: int,
    d_extra_arg: Optional[str],
    force_fp32: bool,
    d_call_spec: Optional[Dict[str, Any]] = None,
) -> List[torch.Tensor]:
    """Extracts multi-scale intermediate feature maps from Discriminator D via lightweight forward hooks."""
    feats: List[torch.Tensor] = []
    handles = []

    def _hook(_mod: nn.Module, _inp: Any, out: Any):
        feat = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(feat, torch.Tensor) and feat.ndim >= 2:
            feats.append(feat)

    # Prefer StyleGAN2 resolution blocks (b64, b32, b16, b8, b4); fallback to top-level conv/block children
    block_res = getattr(D, "block_resolutions", None)
    if block_res is not None:
        for res in block_res:
            blk = getattr(D, f"b{res}", None)
            if blk is not None:
                handles.append(blk.register_forward_hook(_hook))
    else:
        for m in D.modules():
            if isinstance(m, nn.Conv2d):
                handles.append(m.register_forward_hook(_hook))
        if len(handles) > 5:
            for h in handles[5:]:
                h.remove()
            handles = handles[:5]

    b_sz = img_m11.shape[0]
    spec = d_call_spec or {
        "c_mode": "zeros" if c_dim > 0 else "none",
        "t_arg": d_extra_arg,
        "t_ndim": 2 if d_extra_arg else 0,
        "t_width": 1,
        "t_onehot": False,
        "pass_fp32": force_fp32,
    }

    c_in = (
        torch.zeros(b_sz, max(0, int(c_dim)), device=img_m11.device, dtype=img_m11.dtype)
        if spec.get("c_mode") == "zeros"
        else None
    )
    kwargs: Dict[str, Any] = {}
    t_arg = spec.get("t_arg")
    if t_arg is not None:
        if int(spec.get("t_ndim", 2)) == 2:
            t_w = max(1, int(spec.get("t_width", 1)))
            t_tensor = torch.zeros(b_sz, t_w, device=img_m11.device, dtype=img_m11.dtype)
            if spec.get("t_onehot") and t_w > 1:
                t_tensor[:, 0] = 1.0  # t = 0 clean image timestep in one-hot encoding
            kwargs[t_arg] = t_tensor
        else:
            kwargs[t_arg] = torch.zeros(b_sz, device=img_m11.device, dtype=img_m11.dtype)

    try:
        if spec.get("pass_fp32"):
            D(img_m11, c_in, force_fp32=True, **kwargs)
        else:
            try:
                D(img_m11, c_in, **kwargs)
            except TypeError:
                D(img_m11)
    finally:
        for h in handles:
            h.remove()

    return feats


def _get_progressive_g_modules(G: nn.Module, is_stylegan2: bool) -> List[nn.Module]:
    """Returns ordered coarse-to-fine modules of Generator G for DGP progressive unfreezing."""
    if is_stylegan2 and hasattr(G, "synthesis"):
        syn = G.synthesis
        res_list = getattr(syn, "block_resolutions", None)
        if res_list is not None:
            mods = [getattr(syn, f"b{r}") for r in res_list if hasattr(syn, f"b{r}")]
            if mods:
                return mods
        return [syn]
    children = [m for m in G.children() if any(p.requires_grad or True for p in m.parameters())]
    return children if children else [G]


def run_dgp_stylegan2(
    meas: SharedMeasurement,
    bundle: StyleGAN2Bundle,
    config: Any,
    device: torch.device,
    total_nfes: int = 600,
    d_loss_weight: float = 0.5,
    finetune_g: bool = True,
    n_restarts: int = 32,
    seed: int = 1234,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> MethodResult:
    """
    Faithful DGP (Pan et al., ECCV 2020) using a pretrained StyleGAN2 / Diffusion-StyleGAN2 (G_ema + D):
      - Step 0: Fast batched random restart search over `n_restarts` latent z samples.
      - Stage 1 (30% steps): Optimize latent code w in W-space with G frozen.
      - Stage 2-4 (70% steps, if `finetune_g=True`): Progressively unfreeze coarse-to-fine blocks of G
        while jointly optimizing w and G weights using:
          L = ||H(G(w)) - y_0||_2^2 + lambda_D * L_D_feat(deg(G(w)), deg(y_0)) + lambda_reg * ||w - w_avg||_2^2.
      - Restores `G_ema` to its exact original pretrained weights before returning.
    """
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    G = bundle.G_ema
    D = bundle.D
    sz = int(config.data.image_size)
    force_fp32 = device.type != "cuda"
    y_target = meas.y_0.detach().clone().to(device)
    use_d_loss = (D is not None) and (bundle.d_call_spec is not None) and (float(d_loss_weight) > 0.0)

    # Restore clean pretrained Generator weights before optimizing this image
    G.load_state_dict(bundle.orig_g_state, strict=True)
    G.eval()
    for p in G.parameters():
        p.requires_grad_(False)

    c_zero_1 = torch.zeros(1, bundle.c_dim, device=device) if bundle.c_dim > 0 else None

    def _synth_from_latent(lat: torch.Tensor) -> torch.Tensor:
        if bundle.is_stylegan2:
            out = G.synthesis(lat, noise_mode="const", force_fp32=force_fp32)
        else:
            out = G(lat)
        if out.shape[-1] != sz or out.shape[-2] != sz:
            out = F.avg_pool2d(out, kernel_size=out.shape[-1] // sz) if (out.shape[-1] % sz == 0 and out.shape[-1] > sz) else F.interpolate(
                out, size=(sz, sz), mode="bilinear", align_corners=False
            )
        return out

    # Pre-compute detached Discriminator features of the degraded observation y_0
    d_feats_obs: List[torch.Tensor] = []
    if use_d_loss and D is not None:
        with torch.no_grad():
            deg_obs = _y_vec_to_img_m11(y_target, meas, config)
            if deg_obs.shape[-1] != bundle.img_resolution:
                deg_obs_d = F.interpolate(
                    deg_obs, size=(bundle.img_resolution, bundle.img_resolution), mode="bilinear", align_corners=False
                )
            else:
                deg_obs_d = deg_obs
            d_feats_obs = [
                f.detach()
                for f in _extract_d_features(
                    D, deg_obs_d, bundle.c_dim, bundle.d_extra_arg, force_fp32, d_call_spec=bundle.d_call_spec
                )
            ]

    # Step 0: Fast batched random restart initialization
    n_init = max(1, int(n_restarts))
    with torch.no_grad():
        z_cand = torch.randn(n_init, bundle.z_dim, device=device)
        if bundle.is_stylegan2:
            c_cand = torch.zeros(n_init, bundle.c_dim, device=device) if bundle.c_dim > 0 else None
            w_cand = G.mapping(z_cand, c_cand, truncation_psi=0.7)
            x_cand = _synth_from_latent(w_cand)
        else:
            w_cand = z_cand
            x_cand = _synth_from_latent(z_cand)
        y_cand = meas.H_funcs.H(x_cand)
        errs = ((y_cand - y_target.expand_as(y_cand)) ** 2).mean(dim=1)
        best_idx = int(torch.argmin(errs).item())
        lat_init = w_cand[best_idx : best_idx + 1].detach().clone()

        if bundle.is_stylegan2 and hasattr(G.mapping, "w_avg"):
            w_avg = G.mapping.w_avg.detach().clone().to(device).view(1, 1, -1).expand_as(lat_init)
        else:
            w_avg = torch.zeros_like(lat_init)

    lat = lat_init.requires_grad_(True)
    n_total = max(20, int(total_nfes))
    noise_scale = 0.5 if float(meas.sigma_y_01) > 0.0 else 1.0
    g_blocks = _get_progressive_g_modules(G, bundle.is_stylegan2)
    n_blk = len(g_blocks)

    if finetune_g:
        s1 = max(5, int(round(0.30 * n_total)))
        s2 = max(5, int(round(0.20 * n_total)))
        s3 = max(5, int(round(0.25 * n_total)))
        s4 = max(5, n_total - s1 - s2 - s3)
        stages = [
            {"iters": s1, "lat_lr": 2e-2, "g_lr": 0.0, "n_unfreeze": 0},
            {"iters": s2, "lat_lr": 5e-3, "g_lr": 2e-4 * noise_scale, "n_unfreeze": max(1, int(math.ceil(0.4 * n_blk)))},
            {"iters": s3, "lat_lr": 2e-3, "g_lr": 1e-4 * noise_scale, "n_unfreeze": max(1, int(math.ceil(0.75 * n_blk)))},
            {"iters": s4, "lat_lr": 1e-3, "g_lr": 5e-5 * noise_scale, "n_unfreeze": n_blk},
        ]
    else:
        stages = [{"iters": n_total, "lat_lr": 2e-2, "g_lr": 0.0, "n_unfreeze": 0}]

    nfe_done = 0
    report_stride = max(1, n_total // 25)
    lam_d = float(d_loss_weight)

    try:
        with torch.enable_grad():
            for stg in stages:
                for p in G.parameters():
                    p.requires_grad_(False)

                param_groups: List[Dict[str, Any]] = [{"params": [lat], "lr": stg["lat_lr"]}]
                if stg["g_lr"] > 0.0 and stg["n_unfreeze"] > 0:
                    g_params: List[nn.Parameter] = []
                    seen_ids = set()
                    for blk in g_blocks[: stg["n_unfreeze"]]:
                        for p in blk.parameters():
                            if id(p) not in seen_ids:
                                p.requires_grad_(True)
                                g_params.append(p)
                                seen_ids.add(id(p))
                    if g_params:
                        param_groups.append({"params": g_params, "lr": stg["g_lr"]})

                opt = torch.optim.Adam(param_groups)
                for _ in range(stg["iters"]):
                    opt.zero_grad(set_to_none=True)
                    x_gen = _synth_from_latent(lat)
                    y_pred = meas.H_funcs.H(x_gen)
                    loss_meas = F.mse_loss(y_pred, y_target)
                    loss_reg = 1e-3 * F.mse_loss(lat, w_avg)
                    loss = loss_meas + loss_reg

                    if use_d_loss and D is not None and d_feats_obs:
                        deg_gen = _y_vec_to_img_m11(y_pred, meas, config)
                        if deg_gen.shape[-1] != bundle.img_resolution:
                            deg_gen_d = F.interpolate(
                                deg_gen,
                                size=(bundle.img_resolution, bundle.img_resolution),
                                mode="bilinear",
                                align_corners=False,
                            )
                        else:
                            deg_gen_d = deg_gen
                        d_feats_gen = _extract_d_features(
                            D, deg_gen_d, bundle.c_dim, bundle.d_extra_arg, force_fp32, d_call_spec=bundle.d_call_spec
                        )
                        if len(d_feats_gen) == len(d_feats_obs) and d_feats_gen:
                            loss_d = sum(F.l1_loss(fg, fo) for fg, fo in zip(d_feats_gen, d_feats_obs)) / float(len(d_feats_gen))
                            loss = loss + lam_d * loss_d

                    loss.backward()
                    opt.step()
                    nfe_done += 1
                    if progress_cb is not None and (nfe_done % report_stride == 0 or nfe_done == n_total):
                        progress_cb(nfe_done, n_total)

        with torch.no_grad():
            final_m11 = _synth_from_latent(lat).detach()
    finally:
        # Always restore clean pretrained weights so subsequent images start identically
        G.load_state_dict(bundle.orig_g_state, strict=True)
        for p in G.parameters():
            p.requires_grad_(False)

    restored_01 = inverse_data_transform(config, final_m11).clamp(0.0, 1.0)
    return MethodResult(
        method_id="dgp",
        restored_01=restored_01,
        nfes=nfe_done,
        elapsed_sec=time.perf_counter() - t0,
        seed=seed,
        details={
            "gan_ckpt": os.path.basename(bundle.ckpt_path),
            "gan_resolution": bundle.img_resolution,
            "has_discriminator_loss": bool(use_d_loss and len(d_feats_obs) > 0),
            "d_loss_weight": lam_d,
            "finetune_g": bool(finetune_g),
            "n_restarts": n_init,
        },
    )


def run_dgp_batch(
    meas_list: List[SharedMeasurement],
    bundle: StyleGAN2Bundle,
    config: Any,
    device: torch.device,
    total_nfes: int = 600,
    d_loss_weight: float = 0.5,
    finetune_g: bool = True,
    n_restarts: int = 32,
    seed: int = 1234,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[MethodResult]:
    """Runs faithful per-image StyleGAN2 DGP sequentially over a chunk, reusing loaded GPU weights."""
    results: List[MethodResult] = []
    n_imgs = len(meas_list)
    total_steps = n_imgs * max(20, int(total_nfes))
    for i, m_i in enumerate(meas_list):
        def _img_cb(step_i: int, step_n: int, _idx=i, _tot=total_steps):
            if progress_cb is not None:
                progress_cb(_idx * step_n + step_i, _tot)

        res = run_dgp_stylegan2(
            meas=m_i,
            bundle=bundle,
            config=config,
            device=device,
            total_nfes=total_nfes,
            d_loss_weight=d_loss_weight,
            finetune_g=finetune_g,
            n_restarts=n_restarts,
            seed=int(seed) + i,
            progress_cb=_img_cb,
        )
        results.append(res)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 4. METHOD RESULT CONTAINER
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MethodResult:
    method_id: str
    restored_01: torch.Tensor  # (1, 3, H, W) in [0, 1]
    nfes: int
    elapsed_sec: float
    seed: int
    details: Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# 5. BASELINE METHODS (0 NFEs)
# ─────────────────────────────────────────────────────────────────────────────

def _harmonic_inpaint_01(obs_01: torch.Tensor, mask_np: np.ndarray, iters: int = 120) -> torch.Tensor:
    """
    Pure PyTorch iterative harmonic (Laplacian) interpolation baseline (*) for inpainting.
    Fills missing pixels smoothly from known boundary pixels with 0 NFEs.
    """
    device = obs_01.device
    mask = torch.from_numpy((mask_np > 0).astype(np.float32)).to(device).view(1, 1, *mask_np.shape)
    # Initialize missing pixels with mean of observed pixels per channel
    denom = mask.sum().clamp_min(1.0)
    mean_val = (obs_01 * mask).sum(dim=(2, 3), keepdim=True) / denom
    x = obs_01 * mask + mean_val * (1.0 - mask)

    kernel = torch.tensor(
        [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
        dtype=torch.float32,
        device=device,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    for _ in range(iters):
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        avg = F.conv2d(padded, kernel, groups=3)
        x = obs_01 * mask + avg * (1.0 - mask)
    return x.clamp(0.0, 1.0)


def run_baseline(
    meas: SharedMeasurement,
    config: Any,
    task_params: Dict[str, Any],
    seed: int = 1234,
) -> MethodResult:
    """Task-appropriate 0-NFE baseline using the exact shared measurement y_0."""
    t0 = time.perf_counter()
    c = config.data.channels
    sz = config.data.image_size
    task_id = meas.task_id
    details: Dict[str, Any] = {}

    if task_id in ("sr_block", "sr_bicubic"):
        y_dim = meas.op_meta["y_dim"]
        lr_m11 = meas.y_0.view(1, c, y_dim, y_dim)
        lr_01 = inverse_data_transform(config, lr_m11).clamp(0.0, 1.0)
        up_01 = F.interpolate(lr_01, size=(sz, sz), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        details["baseline_type"] = "Bicubic upsampling (phóng ảnh đối chứng)"
    elif task_id in ("deblur_uni", "deblur_aniso", "deblur_gauss"):
        up_01 = inverse_data_transform(config, meas.y_0.view(1, c, sz, sz)).clamp(0.0, 1.0)
        details["baseline_type"] = "Ảnh mờ đầu vào (Blurry)"
    elif task_id == "deno":
        up_01 = inverse_data_transform(config, meas.y_0.view(1, c, sz, sz)).clamp(0.0, 1.0)
        details["baseline_type"] = "Ảnh nhiễu đầu vào (Noisy)"
    elif task_id == "inpainting":
        pinv_m11 = meas.H_funcs.H_pinv(meas.y_0).view(1, c, sz, sz)
        mask_np = meas.op_meta["mask_np"]
        mask_t = torch.from_numpy(mask_np.astype(np.float32)).to(meas.y_0.device).view(1, 1, sz, sz)
        obs_01 = inverse_data_transform(config, pinv_m11).clamp(0.0, 1.0) * mask_t
        if task_params.get("baseline_inpaint_interp", True):
            up_01 = _harmonic_inpaint_01(obs_01, mask_np, iters=120)
            details["baseline_type"] = "Nội suy điều hòa vùng mất (*)"
        else:
            up_01 = obs_01
            details["baseline_type"] = "Ảnh bị che khuyết gốc (*)"
    elif task_id == "color":
        gray_m11 = meas.y_0.view(1, 1, sz, sz).repeat(1, 3, 1, 1)
        up_01 = inverse_data_transform(config, gray_m11).clamp(0.0, 1.0)
        details["baseline_type"] = "Ảnh xám đầu vào lặp 3 kênh (*)"
    elif task_id == "cs":
        pinv_m11 = meas.H_funcs.H_pinv(meas.y_0).view(1, c, sz, sz)
        up_01 = inverse_data_transform(config, pinv_m11).clamp(0.0, 1.0)
        details["baseline_type"] = "Nghịch đảo giả H†y (*)"
    else:
        up_01 = meas.display_degraded_01.clone()

    return MethodResult(
        method_id="baseline",
        restored_01=up_01,
        nfes=0,
        elapsed_sec=time.perf_counter() - t0,
        seed=seed,
        details=details,
    )


def run_h_pinv(
    meas: SharedMeasurement,
    config: Any,
    seed: int = 1234,
) -> MethodResult:
    """
    Appendix D.5 (p. 18): Direct Moore-Penrose pseudo-inverse H†y (0 NFEs).
    On noiseless uniform 9x9 deblurring achieves 32.41 dB on ImageNet-1K (below DDRM 35.64 dB);
    on noisy deblurring amplifies noise and collapses as documented in Appendix D.5.
    """
    t0 = time.perf_counter()
    c = config.data.channels
    sz = config.data.image_size
    pinv_m11 = meas.H_funcs.H_pinv(meas.y_0).view(1, c, sz, sz)
    restored_01 = inverse_data_transform(config, pinv_m11).clamp(0.0, 1.0)
    return MethodResult(
        method_id="h_pinv",
        restored_01=restored_01,
        nfes=0,
        elapsed_sec=time.perf_counter() - t0,
        seed=seed,
        details={"note": "Phụ lục D.5: Nghịch đảo giả H†y (0 NFEs)"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. DDRM (UNCONDITIONAL — REUSES EXISTING SAMPLER)
# ─────────────────────────────────────────────────────────────────────────────

def _make_uniform_seq(num_timesteps: int, steps: int) -> List[int]:
    steps = max(1, min(int(steps), int(num_timesteps)))
    skip = max(1, num_timesteps // steps)
    seq = list(range(0, num_timesteps, skip))
    if len(seq) > steps:
        seq = seq[:steps]
    return seq


def run_ddrm(
    meas: SharedMeasurement,
    model: nn.Module,
    config: Any,
    device: torch.device,
    timesteps: int = 20,
    eta: float = 0.85,
    etaB: float = 1.0,
    seed: int = 1234,
    method_id: str = "ddrm",
    progress_cb: Optional[Callable[[int, int], None]] = None,
    theorem32_schedule: bool = False,
) -> MethodResult:
    """Runs unconditional DDRM on shared measurement y_0."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    betas = get_betas_tensor(config, device)
    seq = _make_uniform_seq(betas.shape[0], timesteps)
    x_init = torch.randn(
        1,
        config.data.channels,
        config.data.image_size,
        config.data.image_size,
        device=device,
    )

    with torch.inference_mode():
        xs, _ = efficient_generalized_steps(
            x=x_init,
            seq=seq,
            model=model,
            b=betas,
            H_funcs=meas.H_funcs,
            y_0=meas.y_0,
            sigma_0=meas.sigma_0_m11,
            etaB=float(etaB),
            etaA=float(eta),
            etaC=float(eta),
            cls_fn=None,
            classes=None,
            progress_cb=progress_cb,
            use_tqdm=False,
            theorem32_schedule=bool(theorem32_schedule),
        )
        restored_m11 = xs[-1]

    restored_01 = inverse_data_transform(config, restored_m11).clamp(0.0, 1.0)
    return MethodResult(
        method_id=method_id,
        restored_01=restored_01,
        nfes=len(seq),
        elapsed_sec=time.perf_counter() - t0,
        seed=seed,
        details={
            "timesteps": len(seq),
            "eta": 1.0 if theorem32_schedule else float(eta),
            "etaB": "Theorem 3.2 adaptive" if theorem32_schedule else float(etaB),
            "theorem32_schedule": bool(theorem32_schedule),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 7. ONE-STEP MMSE DENOISER (FIGURE 15)
# ─────────────────────────────────────────────────────────────────────────────

def run_mmse_1step(
    meas: SharedMeasurement,
    model: nn.Module,
    config: Any,
    device: torch.device,
    seed: int = 1234,
) -> MethodResult:
    """
    Figure 15 one-step MMSE denoiser:
    1. Compute VE noise levels sigma_t = sqrt((1 - alpha_bar_t) / alpha_bar_t) for t in 0..T-1.
    2. Select t* = argmin_t |sigma_t - sigma_0| where sigma_0 = 2 * sigma_y (model domain [-1, 1]).
    3. Map VE noisy observation y to VP input via Appendix B: x_t^VP = sqrt(alpha_bar_{t*}) * y.
    4. Evaluate diffusion network ONCE (1 NFE) to obtain epsilon_hat and clean estimate x0_hat.
    """
    t0 = time.perf_counter()
    c = config.data.channels
    sz = config.data.image_size
    betas = get_betas_tensor(config, device)
    alphas_cumprod = (1.0 - betas).cumprod(dim=0)
    sigmas = ((1.0 - alphas_cumprod) / alphas_cumprod.clamp_min(1e-12)).sqrt()

    target_sigma = float(meas.sigma_0_m11)
    t_idx = int(torch.argmin((sigmas - target_sigma).abs()).item())
    at = alphas_cumprod[t_idx].view(1, 1, 1, 1)
    sigma_matched = float(sigmas[t_idx].item())

    y_img_m11 = meas.y_0.view(1, c, sz, sz)
    x_vp = at.sqrt() * y_img_m11
    t_tensor = torch.tensor([t_idx], device=device, dtype=torch.float32)

    with torch.inference_mode():
        et = model(x_vp, t_tensor)
        if et.size(1) == 6:
            et = et[:, :3]
        x0_hat_m11 = (x_vp - (1.0 - at).sqrt() * et) / at.sqrt()

    restored_01 = inverse_data_transform(config, x0_hat_m11).clamp(0.0, 1.0)
    return MethodResult(
        method_id="mmse_1step",
        restored_01=restored_01,
        nfes=1,
        elapsed_sec=time.perf_counter() - t0,
        seed=seed,
        details={
            "matched_t": t_idx,
            "sigma_t_m11": sigma_matched,
            "sigma_t_01": sigma_matched / 2.0,
            "target_sigma_m11": target_sigma,
            "target_sigma_01": meas.sigma_y_01,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 8. RED-SD (APPENDIX F — YCbCr LUMINANCE STEEPEST DESCENT)
# ─────────────────────────────────────────────────────────────────────────────

def _extract_y_from_rgb_measurement(
    meas: SharedMeasurement,
    config: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Converts the shared measurement y_0 (in [-1, 1]) into exact [0, 1] linear measurement y_01
    respecting zero-padded boundaries:
        y_0 = H(2*x_01 - 1) + 2*z_01  =>  y_01 = 0.5 * (y_0 + H(1)) = H(x_01) + z_01.
    Returns (y_Y_vec, init_Y, fixed_Cb, fixed_Cr) all in [0, 1].
    """
    device = meas.y_0.device
    c = config.data.channels
    sz = config.data.image_size

    ones_img = torch.ones(1, c, sz, sz, device=device)
    H_ones = meas.H_funcs.H(ones_img)
    y_01_vec = 0.5 * (meas.y_0 + H_ones)

    if meas.task_id in ("sr_block", "sr_bicubic"):
        y_dim = meas.op_meta["y_dim"]
        y_01_img = y_01_vec.view(1, c, y_dim, y_dim)
        # Measurement luminance y_Y (1, 1, y_dim, y_dim)
        y_Y_img, _, _ = rgb_to_ycbcr(y_01_img)
        y_Y_vec = y_Y_img.repeat(1, 3, 1, 1).reshape(1, -1)
        # Initialization: bicubic upsampled low-res image (Appendix F)
        init_rgb = F.interpolate(y_01_img.clamp(0.0, 1.0), size=(sz, sz), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        init_Y, fixed_Cb, fixed_Cr = rgb_to_ycbcr(init_rgb)
    else:
        # Deblurring: y_01 is (1, 3, H, W)
        y_01_img = y_01_vec.view(1, c, sz, sz)
        y_Y_img, _, _ = rgb_to_ycbcr(y_01_img)
        y_Y_vec = y_Y_img.repeat(1, 3, 1, 1).reshape(1, -1)
        # Initialization: blurry image itself (Appendix F)
        init_rgb = y_01_img.clamp(0.0, 1.0)
        init_Y, fixed_Cb, fixed_Cr = rgb_to_ycbcr(init_rgb)

    return y_Y_vec, init_Y, fixed_Cb, fixed_Cr


def run_red_sd(
    meas: SharedMeasurement,
    model: nn.Module,
    config: Any,
    device: torch.device,
    num_iters: int = 100,
    lam: float = 500.0,
    seed: int = 1234,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> MethodResult:
    """
    RED-SD (Regularization by Denoising - Steepest Descent) following DDRM Appendix F:
      - Operates iteratively on the luminance channel Y in YCbCr space.
      - Chroma channels (Cb, Cr) are computed from the initialization (bicubic upsampled SR
        or blurry input for deblurring) and held fixed throughout the iterations.
      - Denoising engine D(x): evaluates the pre-trained diffusion UNet at the final step t = 0
        (alpha_bar_0 = 1 - beta_0 = 0.9999 => VE sigma = 0.01 in [-1, 1] <=> sigma = 0.005 in [0, 1]),
        converting epsilon_theta(x_in, 0) into x0_hat = (x_in - sqrt(1 - alpha_bar_0) * eps) / sqrt(alpha_bar_0).
      - Uses sigma_eff = max(sigma_y, 0.01) so noiseless problems do not divide by 0.
      - Steepest descent step size: mu = 2 / (1 / sigma_eff^2 + lambda).
    """
    t0 = time.perf_counter()
    c = config.data.channels
    sz = config.data.image_size
    betas = get_betas_tensor(config, device)
    alpha_bar_0 = (1.0 - betas[0]).view(1, 1, 1, 1)
    sqrt_a0 = alpha_bar_0.sqrt()
    sqrt_1m_a0 = (1.0 - alpha_bar_0).sqrt()
    sigma_denoiser_01 = float((sqrt_1m_a0 / sqrt_a0).item()) / 2.0
    t_zero = torch.zeros(1, device=device, dtype=torch.float32)

    y_Y_vec, Y_curr, fixed_Cb, fixed_Cr = _extract_y_from_rgb_measurement(meas, config)

    # Appendix F: set sigma_0 = 0.01 when measurements are noiseless (in [0, 1] domain)
    sigma_eff = max(float(meas.sigma_y_01), 0.01)
    inv_sig2 = 1.0 / (sigma_eff ** 2)
    mu = 2.0 / (inv_sig2 + float(lam))

    n_iters = max(1, int(num_iters))
    with torch.inference_mode():
        for k in range(n_iters):
            # 1. Build current RGB from (Y_curr, fixed_Cb, fixed_Cr) and apply diffusion denoiser at t=0
            rgb_curr = ycbcr_to_rgb(Y_curr, fixed_Cb, fixed_Cr)
            x_m11 = data_transform(config, rgb_curr)
            x_vp = sqrt_a0 * x_m11
            et = model(x_vp, t_zero)
            if et.size(1) == 6:
                et = et[:, :3]
            x0_hat_m11 = (x_vp - sqrt_1m_a0 * et) / sqrt_a0
            rgb_denoised = inverse_data_transform(config, x0_hat_m11).clamp(0.0, 1.0)
            Y_denoised, _, _ = rgb_to_ycbcr(rgb_denoised)

            # 2. Data-fidelity gradient H_Y^T (H_Y Y - y_Y) using exact linear operator H_funcs
            Y_3ch = Y_curr.repeat(1, 3, 1, 1)
            resid_vec = meas.H_funcs.H(Y_3ch) - y_Y_vec
            ht_resid_3ch = meas.H_funcs.Ht(resid_vec).view(1, c, sz, sz)
            ht_resid_Y = ht_resid_3ch[:, 0:1]

            # 3. Steepest descent update on Y
            grad_Y = inv_sig2 * ht_resid_Y + float(lam) * (Y_curr - Y_denoised)
            Y_curr = (Y_curr - mu * grad_Y).clamp(0.0, 1.0)

            if progress_cb is not None and ((k + 1) % max(1, n_iters // 25) == 0 or (k + 1) == n_iters):
                progress_cb(k + 1, n_iters)

    restored_01 = ycbcr_to_rgb(Y_curr, fixed_Cb, fixed_Cr).clamp(0.0, 1.0)
    return MethodResult(
        method_id="red_sd",
        restored_01=restored_01,
        nfes=n_iters,
        elapsed_sec=time.perf_counter() - t0,
        seed=seed,
        details={
            "num_iters": n_iters,
            "lambda": float(lam),
            "sigma_eff_01": sigma_eff,
            "step_size_mu": mu,
            "denoiser_t": 0,
            "denoiser_sigma_01": round(sigma_denoiser_01, 5),
            "color_handling": "Lặp trên kênh độ sáng Y (YCbCr); giữ cố định hai kênh màu Cb, Cr từ ảnh khởi tạo.",
            "denoiser_conversion": "x0_hat = (sqrt(ᾱ_0)*x - sqrt(1-ᾱ_0)*ε_θ(sqrt(ᾱ_0)*x, t=0)) / sqrt(ᾱ_0)",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 9. SNIPS (KAWAR ET AL., NEURIPS 2021 — SPECTRAL ANNEALED LANGEVIN)
# ─────────────────────────────────────────────────────────────────────────────

def run_snips(
    meas: SharedMeasurement,
    model: nn.Module,
    config: Any,
    device: torch.device,
    timesteps: int = 1000,
    tau: int = 1,
    c_param: float = 0.67,
    seed: int = 1234,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> MethodResult:
    """
    SNIPS (Solving Noisy Inverse Problems Stochastically, Kawar et al. NeurIPS 2021)
    adapted to the pre-trained VP diffusion network via Appendix B VE equivalence and
    sharing the exact same SVD operator H_funcs as DDRM.
    Paper DDRM comparison preset (Appendix F): 1000 timesteps, tau = 1, c = 0.67.
    """
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    ch = config.data.channels
    sz = config.data.image_size
    n_dim = ch * sz * sz

    betas = get_betas_tensor(config, device)
    seq = _make_uniform_seq(betas.shape[0], timesteps)
    seq_desc = list(reversed(seq))  # high noise (t=999) -> low noise (t=0)

    alphas_cumprod = (1.0 - betas).cumprod(dim=0)
    sigmas_all = ((1.0 - alphas_cumprod) / alphas_cumprod.clamp_min(1e-12)).sqrt()

    H_funcs = meas.H_funcs
    singulars = H_funcs.singulars()
    m_dim = singulars.shape[0]
    Sigma_full = torch.zeros(n_dim, device=device)
    Sigma_full[:m_dim] = singulars

    U_t_y = H_funcs.Ut(meas.y_0)  # (1, m_dim)
    sigma_0 = float(meas.sigma_0_m11)
    sigma_0_sq = sigma_0 ** 2

    # Pad U_t_y and s_inv_y to full n_dim for clean vectorized indexing
    y_T_full = torch.zeros(1, n_dim, device=device)
    y_T_full[:, :m_dim] = U_t_y
    y_bar_full = torch.zeros(1, n_dim, device=device)
    pos_mask_m = singulars > 0
    if pos_mask_m.any():
        y_bar_full[:, :m_dim][:, pos_mask_m] = U_t_y[:, pos_mask_m] / singulars[pos_mask_m].view(1, -1)

    is_zero_s = Sigma_full <= 0
    is_pos_s = ~is_zero_s

    # Initialize in VE spectral space at the highest noise level sigma_max
    sigma_init = float(sigmas_all[seq_desc[0]].item())
    x_T = sigma_init * torch.randn(1, n_dim, device=device)
    # Anchor observed spectral coordinates where s_j * sigma_init > sigma_0
    init_obs = is_pos_s & ((Sigma_full * sigma_init) > sigma_0)
    if init_obs.any():
        var_rem = (sigma_init ** 2 - sigma_0_sq / (Sigma_full[init_obs] ** 2)).clamp_min(0.0)
        x_T[:, init_obs] = y_bar_full[:, init_obs] + var_rem.sqrt().view(1, -1) * torch.randn_like(x_T[:, init_obs])

    tau_int = max(1, int(tau))
    total_nfes = len(seq_desc) * tau_int
    nfe_done = 0
    report_stride = max(1, total_nfes // 30)

    with torch.inference_mode():
        for idx, t_val in enumerate(seq_desc):
            at = alphas_cumprod[t_val]
            sqrt_at = at.sqrt()
            sigma_i = float(sigmas_all[t_val].item())
            sigma_i_sq = sigma_i ** 2

            # SNIPS variance-preserving step scaling c in (0, 1] (Kawar et al., NeurIPS 2021):
            #   x_T <- x_T + c * A_i * grad + sqrt(2*c - c^2) * sqrt(A_i) * z
            # Leaves Gaussian target N(mu, A_i) strictly invariant per step!
            c_step = min(1.0, max(1e-4, float(c_param)))
            noise_coeff = math.sqrt(max(0.0, 2.0 * c_step - c_step * c_step))

            # Partition coordinates into 3 spectral regimes (SNIPS Theorem 1 & Eq. 12)
            cond_gt = is_pos_s & ((Sigma_full * sigma_i) > sigma_0)
            cond_le = is_pos_s & ((Sigma_full * sigma_i) <= sigma_0)

            # Diagonal preconditioning A_i (Eq. 12 of Kawar et al., NeurIPS 2021)
            a_diag = torch.full((n_dim,), sigma_i_sq, device=device)
            if cond_gt.any():
                a_diag[cond_gt] = (sigma_i_sq - sigma_0_sq / (Sigma_full[cond_gt] ** 2)).clamp_min(0.0)
            if cond_le.any() and sigma_0_sq > 0:
                a_diag[cond_le] = (sigma_i_sq * (1.0 - (Sigma_full[cond_le] ** 2) * sigma_i_sq / sigma_0_sq)).clamp_min(0.0)

            t_tensor = torch.tensor([t_val], device=device, dtype=torch.float32)

            for inner_idx in range(tau_int):
                # Map VE spectral state -> pixel space -> VP model input
                x_ve = H_funcs.V(x_T).view(1, ch, sz, sz)
                x_vp = sqrt_at * x_ve
                et = model(x_vp, t_tensor)
                if et.size(1) == 6:
                    et = et[:, :3]

                # Prior score in VE space: s_theta(x_ve, sigma_i) = -et / sigma_i
                # So sigma_i^2 * V^T s_theta = -sigma_i * V^T et
                Vt_et = H_funcs.Vt(et)
                prior_step = -sigma_i * Vt_et  # equals sigma_i^2 * (V^T s_theta)

                # Compute A_i * grad_log_p(x_T | y_T) analytically without singular denominators
                a_grad = prior_step.clone()

                # Case 2: s_j * sigma_i > sigma_0 => A_i * grad = y_bar - x_T
                if cond_gt.any():
                    a_grad[:, cond_gt] = y_bar_full[:, cond_gt] - x_T[:, cond_gt]

                # Case 3: 0 < s_j * sigma_i <= sigma_0 =>
                #   A_i * grad = (1 - s^2 sigma_i^2 / sigma_0^2) * prior_step
                #                + (s * sigma_i^2 / sigma_0^2) * (y_T - s * x_T)
                if cond_le.any() and sigma_0_sq > 0:
                    s_le = Sigma_full[cond_le].view(1, -1)
                    ratio_le = (s_le ** 2) * sigma_i_sq / sigma_0_sq
                    lik_term = (s_le * sigma_i_sq / sigma_0_sq) * (y_T_full[:, cond_le] - s_le * x_T[:, cond_le])
                    a_grad[:, cond_le] = (1.0 - ratio_le) * prior_step[:, cond_le] + lik_term

                # Langevin update in spectral space (SNIPS Eq. 11)
                is_very_last = (idx == len(seq_desc) - 1) and (inner_idx == tau_int - 1)
                if is_very_last:
                    x_T = x_T + a_grad
                else:
                    noise_std = (noise_coeff * a_diag.clamp_min(0.0).sqrt()).view(1, -1)
                    x_T = x_T + c_step * a_grad + noise_std * torch.randn_like(x_T)

                nfe_done += 1
                if progress_cb is not None and (nfe_done % report_stride == 0 or nfe_done == total_nfes):
                    progress_cb(nfe_done, total_nfes)

        # Final clean projection back to pixel space
        x_final_m11 = H_funcs.V(x_T).view(1, ch, sz, sz)

    restored_01 = inverse_data_transform(config, x_final_m11).clamp(0.0, 1.0)
    return MethodResult(
        method_id="snips",
        restored_01=restored_01,
        nfes=nfe_done,
        elapsed_sec=time.perf_counter() - t0,
        seed=seed,
        details={
            "timesteps": len(seq_desc),
            "tau": tau_int,
            "c": float(c_param),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 10. ILVR (APPENDIX H — OPTIONAL GROUP EXTENSION (*))
# ─────────────────────────────────────────────────────────────────────────────

def run_ilvr(
    meas: SharedMeasurement,
    model: nn.Module,
    config: Any,
    device: torch.device,
    timesteps: int = 20,
    seed: int = 1234,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> MethodResult:
    """
    ILVR (Choi et al., 2021) as analyzed in DDRM Appendix H:
    Equivalent to DDRM with eta = 1, eta_b = 1, sigma_y = 0 and N(0, I) initialization:
        x'_t = x0_hat(x_{t+1}, t+1) + sigma_t * eps_t
        y_t  = H_pinv(y) + sigma_t * eps'_t
        x_t  = x'_t - H_pinv(H(x'_t)) + H_pinv(H(y_t))
    Always labeled (*) Mở rộng của nhóm.
    """
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    ch = config.data.channels
    sz = config.data.image_size
    betas = get_betas_tensor(config, device)
    seq = _make_uniform_seq(betas.shape[0], timesteps)
    seq_next = [-1] + list(seq[:-1])

    H_funcs = meas.H_funcs
    y_pinv = H_funcs.H_pinv(meas.y_0).view(1, ch, sz, sz)
    x = torch.randn(1, ch, sz, sz, device=device)

    pairs = list(zip(reversed(seq), reversed(seq_next)))
    with torch.inference_mode():
        for step_idx, (i, j) in enumerate(pairs):
            t = torch.tensor([i], device=device, dtype=torch.long)
            next_t = torch.tensor([j], device=device, dtype=torch.long)
            at = compute_alpha(betas, t)
            at_next = compute_alpha(betas, next_t)
            sigma_next = ((1.0 - at_next) / at_next.clamp_min(1e-12)).sqrt()

            et = model(x, t.float())
            if et.size(1) == 6:
                et = et[:, :3]
            x0_t = (x - et * (1.0 - at).sqrt()) / at.sqrt()

            # VE update per Appendix H
            x_prime = x0_t + sigma_next * torch.randn_like(x0_t)
            y_t = y_pinv + sigma_next * torch.randn_like(y_pinv)
            proj_x = H_funcs.H_pinv(H_funcs.H(x_prime)).view(1, ch, sz, sz)
            proj_y = H_funcs.H_pinv(H_funcs.H(y_t)).view(1, ch, sz, sz)
            x_ve_next = x_prime - proj_x + proj_y
            x = at_next.sqrt() * x_ve_next

            if progress_cb is not None:
                progress_cb(step_idx + 1, len(pairs))

    restored_01 = inverse_data_transform(config, x).clamp(0.0, 1.0)
    return MethodResult(
        method_id="ilvr",
        restored_01=restored_01,
        nfes=len(pairs),
        elapsed_sec=time.perf_counter() - t0,
        seed=seed,
        details={"timesteps": len(pairs), "note": "Phụ lục H (tương đương DDRM với η=1, η_b=1, σ_y=0)"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 11. DGP — DEEP GENERATIVE PRIOR (PAN ET AL., ECCV 2020)
# ─────────────────────────────────────────────────────────────────────────────

def run_dgp(
    meas: SharedMeasurement,
    gan_ckpt_path: str,
    gan_arch: str,
    gan_image_size: int,
    config: Any,
    device: torch.device,
    total_nfes: int = 1500,
    class_label: Optional[int] = None,
    seed: int = 1234,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> MethodResult:
    """
    Deep Generative Prior (Pan et al., ECCV 2020) progressive latent + generator fine-tuning:
      - Stage 1 (20% NFEs): optimize latent z only (frozen G) with z_lr = 2e-3.
      - Stage 2 (30% NFEs): jointly optimize z (1e-3) + upper/full G weights (5e-5).
      - Stage 3 (50% NFEs): fine-tune z (5e-5) + G weights (2e-5) with MSE data-fidelity
        loss ||H(G(z, c)) - y_0||_2^2 + mild z Gaussian prior regularization.
    Default total_nfes = 1500 matching DDRM Tables 1, 2, 7, 8.
    """
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    gen, z_dim, requires_cls = load_gan_generator(gan_ckpt_path, gan_arch, gan_image_size, device)
    gen.train(False)

    if requires_cls and class_label is None:
        raise ValueError("Cấu hình GAN này yêu cầu nhãn lớp ImageNet hợp lệ (0–999).")

    y_cls = None
    if requires_cls and class_label is not None:
        # One-hot class vector for BigGAN (1, 1000)
        y_cls = torch.zeros(1, 1000, device=device)
        y_cls[0, int(class_label)] = 1.0

    # Progressive schedule matching DGP multi-stage design summing to total_nfes
    n_total = max(10, int(total_nfes))
    s1 = max(2, int(round(0.20 * n_total)))
    s2 = max(3, int(round(0.30 * n_total)))
    s3 = max(5, n_total - s1 - s2)
    stages = [
        {"iters": s1, "z_lr": 2e-3, "g_lr": 0.0},
        {"iters": s2, "z_lr": 1e-3, "g_lr": 5e-5},
        {"iters": s3, "z_lr": 5e-5, "g_lr": 2e-5},
    ]

    z = torch.randn(1, z_dim, device=device, requires_grad=True)
    y_target = meas.y_0.detach()
    nfe_done = 0
    report_stride = max(1, n_total // 30)

    def _call_gen(z_vec: torch.Tensor) -> torch.Tensor:
        if requires_cls:
            try:
                out = gen(z_vec, y_cls, 0.5)
            except TypeError:
                out = gen(z_vec, y_cls)
        else:
            out = gen(z_vec)
        if out.shape[-1] != config.data.image_size:
            out = F.interpolate(out, size=(config.data.image_size, config.data.image_size), mode="bilinear", align_corners=False)
        return out

    with torch.enable_grad():
        for stg in stages:
            if stg["g_lr"] > 0:
                for p in gen.parameters():
                    p.requires_grad_(True)
                opt = torch.optim.Adam([
                    {"params": [z], "lr": stg["z_lr"]},
                    {"params": list(gen.parameters()), "lr": stg["g_lr"]},
                ])
            else:
                for p in gen.parameters():
                    p.requires_grad_(False)
                opt = torch.optim.Adam([{"params": [z], "lr": stg["z_lr"]}])

            for _ in range(stg["iters"]):
                opt.zero_grad()
                x_gen = _call_gen(z)
                y_pred = meas.H_funcs.H(x_gen)
                loss_mse = F.mse_loss(y_pred, y_target)
                loss_z = 1e-4 * (z ** 2).mean()
                loss = loss_mse + loss_z
                loss.backward()
                opt.step()
                nfe_done += 1
                if progress_cb is not None and (nfe_done % report_stride == 0 or nfe_done == n_total):
                    progress_cb(nfe_done, n_total)

        with torch.no_grad():
            final_m11 = _call_gen(z).detach()

    restored_01 = inverse_data_transform(config, final_m11).clamp(0.0, 1.0)
    return MethodResult(
        method_id="dgp",
        restored_01=restored_01,
        nfes=nfe_done,
        elapsed_sec=time.perf_counter() - t0,
        seed=seed,
        details={
            "gan_arch": gan_arch,
            "gan_ckpt": os.path.basename(gan_ckpt_path),
            "class_label": class_label,
            "stages": stages,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 12. BATCHED RUNNERS FOR LARGE-SCALE 64x64 FACE EVALUATION (100 - 3,000 IMGS)
# ─────────────────────────────────────────────────────────────────────────────

def _extract_y_from_rgb_measurement_batch(
    meas_list: List[SharedMeasurement],
    config: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched exact [0, 1] YCbCr extraction sharing H_funcs across meas_list."""
    first = meas_list[0]
    device = first.y_0.device
    b_sz = len(meas_list)
    c = config.data.channels
    sz = config.data.image_size

    y_0_batch = torch.cat([m.y_0 for m in meas_list], dim=0)
    ones_img = torch.ones(b_sz, c, sz, sz, device=device)
    H_ones = first.H_funcs.H(ones_img)
    y_01_vec = 0.5 * (y_0_batch + H_ones)

    if first.task_id in ("sr_block", "sr_bicubic"):
        y_dim = first.op_meta["y_dim"]
        y_01_img = y_01_vec.view(b_sz, c, y_dim, y_dim)
        y_Y_img, _, _ = rgb_to_ycbcr(y_01_img)
        y_Y_vec = y_Y_img.repeat(1, 3, 1, 1).reshape(b_sz, -1)
        init_rgb = F.interpolate(
            y_01_img.clamp(0.0, 1.0), size=(sz, sz), mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
        init_Y, fixed_Cb, fixed_Cr = rgb_to_ycbcr(init_rgb)
    else:
        y_01_img = y_01_vec.view(b_sz, c, sz, sz)
        y_Y_img, _, _ = rgb_to_ycbcr(y_01_img)
        y_Y_vec = y_Y_img.repeat(1, 3, 1, 1).reshape(b_sz, -1)
        init_rgb = y_01_img.clamp(0.0, 1.0)
        init_Y, fixed_Cb, fixed_Cr = rgb_to_ycbcr(init_rgb)

    return y_Y_vec, init_Y, fixed_Cb, fixed_Cr


def run_ddrm_batch(
    meas_list: List[SharedMeasurement],
    model: nn.Module,
    config: Any,
    device: torch.device,
    timesteps: int = 20,
    eta: float = 0.85,
    etaB: float = 1.0,
    seed: int = 1234,
    method_id: str = "ddrm",
    progress_cb: Optional[Callable[[int, int], None]] = None,
    theorem32_schedule: bool = False,
) -> List[MethodResult]:
    """Batched unconditional DDRM sharing identical H_funcs and sigma_0 across a chunk of images."""
    if len(meas_list) == 1:
        return [
            run_ddrm(
                meas_list[0], model, config, device, timesteps=timesteps, eta=eta, etaB=etaB,
                seed=seed, method_id=method_id,
                progress_cb=progress_cb, theorem32_schedule=theorem32_schedule,
            )
        ]
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    b_sz = len(meas_list)
    first = meas_list[0]
    betas = get_betas_tensor(config, device)
    seq = _make_uniform_seq(betas.shape[0], timesteps)
    x_init = torch.randn(
        b_sz, config.data.channels, config.data.image_size, config.data.image_size, device=device
    )
    y_0_batch = torch.cat([m.y_0 for m in meas_list], dim=0)

    with torch.inference_mode():
        xs, _ = efficient_generalized_steps(
            x=x_init,
            seq=seq,
            model=model,
            b=betas,
            H_funcs=first.H_funcs,
            y_0=y_0_batch,
            sigma_0=first.sigma_0_m11,
            etaB=float(etaB),
            etaA=float(eta),
            etaC=float(eta),
            cls_fn=None,
            classes=None,
            progress_cb=progress_cb,
            use_tqdm=False,
            theorem32_schedule=bool(theorem32_schedule),
        )
        restored_m11 = xs[-1]

    restored_01 = inverse_data_transform(config, restored_m11).clamp(0.0, 1.0)
    per_sec = (time.perf_counter() - t0) / float(b_sz)
    det = {
        "timesteps": len(seq),
        "eta": 1.0 if theorem32_schedule else float(eta),
        "etaB": "Theorem 3.2 adaptive" if theorem32_schedule else float(etaB),
        "theorem32_schedule": bool(theorem32_schedule),
        "batch_size": b_sz,
    }
    return [
        MethodResult(
            method_id=method_id,
            restored_01=restored_01[i : i + 1],
            nfes=len(seq),
            elapsed_sec=per_sec,
            seed=seed,
            details=dict(det),
        )
        for i in range(b_sz)
    ]


def run_red_sd_batch(
    meas_list: List[SharedMeasurement],
    model: nn.Module,
    config: Any,
    device: torch.device,
    num_iters: int = 100,
    lam: float = 500.0,
    seed: int = 1234,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[MethodResult]:
    """Batched RED-SD (Appendix F) sharing identical H_funcs across a chunk of images."""
    if len(meas_list) == 1:
        return [
            run_red_sd(
                meas_list[0], model, config, device, num_iters=num_iters, lam=lam,
                seed=seed, progress_cb=progress_cb,
            )
        ]
    t0 = time.perf_counter()
    b_sz = len(meas_list)
    first = meas_list[0]
    c = config.data.channels
    sz = config.data.image_size

    betas = get_betas_tensor(config, device)
    alpha_bar_0 = (1.0 - betas[0]).view(1, 1, 1, 1)
    sqrt_a0 = alpha_bar_0.sqrt()
    sqrt_1m_a0 = (1.0 - alpha_bar_0).sqrt()
    sigma_denoiser_01 = float((sqrt_1m_a0 / sqrt_a0).item()) / 2.0
    t_zero = torch.zeros(b_sz, device=device, dtype=torch.float32)

    y_Y_vec, Y_curr, fixed_Cb, fixed_Cr = _extract_y_from_rgb_measurement_batch(meas_list, config)
    sigma_eff = max(float(first.sigma_y_01), 0.01)
    inv_sig2 = 1.0 / (sigma_eff ** 2)
    mu = 2.0 / (inv_sig2 + float(lam))

    n_iters = max(1, int(num_iters))
    with torch.inference_mode():
        for k in range(n_iters):
            rgb_curr = ycbcr_to_rgb(Y_curr, fixed_Cb, fixed_Cr)
            x_m11 = data_transform(config, rgb_curr)
            x_vp = sqrt_a0 * x_m11
            et = model(x_vp, t_zero)
            if et.size(1) == 6:
                et = et[:, :3]
            x0_hat_m11 = (x_vp - sqrt_1m_a0 * et) / sqrt_a0
            rgb_denoised = inverse_data_transform(config, x0_hat_m11).clamp(0.0, 1.0)
            Y_denoised, _, _ = rgb_to_ycbcr(rgb_denoised)

            Y_3ch = Y_curr.repeat(1, 3, 1, 1)
            resid_vec = first.H_funcs.H(Y_3ch) - y_Y_vec
            ht_resid_3ch = first.H_funcs.Ht(resid_vec).view(b_sz, c, sz, sz)
            ht_resid_Y = ht_resid_3ch[:, 0:1]

            grad_Y = inv_sig2 * ht_resid_Y + float(lam) * (Y_curr - Y_denoised)
            Y_curr = (Y_curr - mu * grad_Y).clamp(0.0, 1.0)

            if progress_cb is not None and ((k + 1) % max(1, n_iters // 25) == 0 or (k + 1) == n_iters):
                progress_cb(k + 1, n_iters)

    restored_01 = ycbcr_to_rgb(Y_curr, fixed_Cb, fixed_Cr).clamp(0.0, 1.0)
    per_sec = (time.perf_counter() - t0) / float(b_sz)
    det = {
        "num_iters": n_iters,
        "lambda": float(lam),
        "sigma_eff_01": sigma_eff,
        "step_size_mu": mu,
        "denoiser_t": 0,
        "denoiser_sigma_01": round(sigma_denoiser_01, 5),
        "batch_size": b_sz,
    }
    return [
        MethodResult(
            method_id="red_sd",
            restored_01=restored_01[i : i + 1],
            nfes=n_iters,
            elapsed_sec=per_sec,
            seed=seed,
            details=dict(det),
        )
        for i in range(b_sz)
    ]


def run_snips_batch(
    meas_list: List[SharedMeasurement],
    model: nn.Module,
    config: Any,
    device: torch.device,
    timesteps: int = 1000,
    tau: int = 1,
    c_param: float = 0.67,
    seed: int = 1234,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[MethodResult]:
    """Batched SNIPS sharing identical H_funcs and sigma_0 across a chunk of images."""
    if len(meas_list) == 1:
        return [
            run_snips(
                meas_list[0], model, config, device, timesteps=timesteps, tau=tau,
                c_param=c_param, seed=seed, progress_cb=progress_cb,
            )
        ]
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    b_sz = len(meas_list)
    first = meas_list[0]
    ch = config.data.channels
    sz = config.data.image_size
    n_dim = ch * sz * sz

    betas = get_betas_tensor(config, device)
    seq = _make_uniform_seq(betas.shape[0], timesteps)
    seq_desc = list(reversed(seq))
    alphas_cumprod = (1.0 - betas).cumprod(dim=0)
    sigmas_all = ((1.0 - alphas_cumprod) / alphas_cumprod.clamp_min(1e-12)).sqrt()

    H_funcs = first.H_funcs
    singulars = H_funcs.singulars()
    m_dim = singulars.shape[0]
    Sigma_full = torch.zeros(n_dim, device=device)
    Sigma_full[:m_dim] = singulars

    y_0_batch = torch.cat([m.y_0 for m in meas_list], dim=0)
    U_t_y = H_funcs.Ut(y_0_batch)  # (B, m_dim)
    sigma_0 = float(first.sigma_0_m11)
    sigma_0_sq = sigma_0 ** 2

    y_T_full = torch.zeros(b_sz, n_dim, device=device)
    y_T_full[:, :m_dim] = U_t_y
    y_bar_full = torch.zeros(b_sz, n_dim, device=device)
    pos_mask_m = singulars > 0
    if pos_mask_m.any():
        y_bar_full[:, :m_dim][:, pos_mask_m] = U_t_y[:, pos_mask_m] / singulars[pos_mask_m].view(1, -1)

    is_pos_s = Sigma_full > 0
    sigma_init = float(sigmas_all[seq_desc[0]].item())
    x_T = sigma_init * torch.randn(b_sz, n_dim, device=device)
    init_obs = is_pos_s & ((Sigma_full * sigma_init) > sigma_0)
    if init_obs.any():
        var_rem = (sigma_init ** 2 - sigma_0_sq / (Sigma_full[init_obs] ** 2)).clamp_min(0.0)
        x_T[:, init_obs] = y_bar_full[:, init_obs] + var_rem.sqrt().view(1, -1) * torch.randn_like(x_T[:, init_obs])

    tau_int = max(1, int(tau))
    total_nfes = len(seq_desc) * tau_int
    nfe_done = 0
    report_stride = max(1, total_nfes // 30)

    c_step = min(1.0, max(1e-4, float(c_param)))
    noise_coeff = math.sqrt(max(0.0, 2.0 * c_step - c_step * c_step))

    with torch.inference_mode():
        for idx, t_val in enumerate(seq_desc):
            at = alphas_cumprod[t_val]
            sqrt_at = at.sqrt()
            sigma_i = float(sigmas_all[t_val].item())
            sigma_i_sq = sigma_i ** 2

            cond_gt = is_pos_s & ((Sigma_full * sigma_i) > sigma_0)
            cond_le = is_pos_s & ((Sigma_full * sigma_i) <= sigma_0)

            a_diag = torch.full((n_dim,), sigma_i_sq, device=device)
            if cond_gt.any():
                a_diag[cond_gt] = (sigma_i_sq - sigma_0_sq / (Sigma_full[cond_gt] ** 2)).clamp_min(0.0)
            if cond_le.any() and sigma_0_sq > 0:
                a_diag[cond_le] = (sigma_i_sq * (1.0 - (Sigma_full[cond_le] ** 2) * sigma_i_sq / sigma_0_sq)).clamp_min(0.0)

            t_tensor = torch.full((b_sz,), t_val, device=device, dtype=torch.float32)

            for inner_idx in range(tau_int):
                x_ve = H_funcs.V(x_T).view(b_sz, ch, sz, sz)
                x_vp = sqrt_at * x_ve
                et = model(x_vp, t_tensor)
                if et.size(1) == 6:
                    et = et[:, :3]
                Vt_et = H_funcs.Vt(et)
                prior_step = -sigma_i * Vt_et

                a_grad = prior_step.clone()
                if cond_gt.any():
                    a_grad[:, cond_gt] = y_bar_full[:, cond_gt] - x_T[:, cond_gt]
                if cond_le.any() and sigma_0_sq > 0:
                    s_le = Sigma_full[cond_le].view(1, -1)
                    ratio_le = (s_le ** 2) * sigma_i_sq / sigma_0_sq
                    lik_term = (s_le * sigma_i_sq / sigma_0_sq) * (y_T_full[:, cond_le] - s_le * x_T[:, cond_le])
                    a_grad[:, cond_le] = (1.0 - ratio_le) * prior_step[:, cond_le] + lik_term

                is_very_last = (idx == len(seq_desc) - 1) and (inner_idx == tau_int - 1)
                if is_very_last:
                    x_T = x_T + a_grad
                else:
                    noise_std = (noise_coeff * a_diag.clamp_min(0.0).sqrt()).view(1, -1)
                    x_T = x_T + c_step * a_grad + noise_std * torch.randn_like(x_T)

                nfe_done += 1
                if progress_cb is not None and (nfe_done % report_stride == 0 or nfe_done == total_nfes):
                    progress_cb(nfe_done, total_nfes)

        x_final_m11 = H_funcs.V(x_T).view(b_sz, ch, sz, sz)

    restored_01 = inverse_data_transform(config, x_final_m11).clamp(0.0, 1.0)
    per_sec = (time.perf_counter() - t0) / float(b_sz)
    det = {"timesteps": len(seq_desc), "tau": tau_int, "c": float(c_param), "batch_size": b_sz}
    return [
        MethodResult(
            method_id="snips",
            restored_01=restored_01[i : i + 1],
            nfes=nfe_done,
            elapsed_sec=per_sec,
            seed=seed,
            details=dict(det),
        )
        for i in range(b_sz)
    ]


def run_ilvr_batch(
    meas_list: List[SharedMeasurement],
    model: nn.Module,
    config: Any,
    device: torch.device,
    timesteps: int = 20,
    seed: int = 1234,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[MethodResult]:
    """Batched ILVR (Appendix H) sharing identical H_funcs across a chunk of images."""
    if len(meas_list) == 1:
        return [
            run_ilvr(
                meas_list[0], model, config, device, timesteps=timesteps, seed=seed, progress_cb=progress_cb
            )
        ]
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    b_sz = len(meas_list)
    first = meas_list[0]
    ch = config.data.channels
    sz = config.data.image_size
    betas = get_betas_tensor(config, device)
    seq = _make_uniform_seq(betas.shape[0], timesteps)
    seq_next = [-1] + list(seq[:-1])

    H_funcs = first.H_funcs
    y_0_batch = torch.cat([m.y_0 for m in meas_list], dim=0)
    y_pinv = H_funcs.H_pinv(y_0_batch).view(b_sz, ch, sz, sz)
    x = torch.randn(b_sz, ch, sz, sz, device=device)

    pairs = list(zip(reversed(seq), reversed(seq_next)))
    with torch.inference_mode():
        for step_idx, (i, j) in enumerate(pairs):
            t = torch.full((b_sz,), i, device=device, dtype=torch.long)
            next_t = torch.full((b_sz,), j, device=device, dtype=torch.long)
            at = compute_alpha(betas, t)
            at_next = compute_alpha(betas, next_t)
            sigma_next = ((1.0 - at_next) / at_next.clamp_min(1e-12)).sqrt()

            et = model(x, t.float())
            if et.size(1) == 6:
                et = et[:, :3]
            x0_t = (x - et * (1.0 - at).sqrt()) / at.sqrt()

            x_prime = x0_t + sigma_next * torch.randn_like(x0_t)
            y_t = y_pinv + sigma_next * torch.randn_like(y_pinv)
            proj_x = H_funcs.H_pinv(H_funcs.H(x_prime)).view(b_sz, ch, sz, sz)
            proj_y = H_funcs.H_pinv(H_funcs.H(y_t)).view(b_sz, ch, sz, sz)
            x_ve_next = x_prime - proj_x + proj_y
            x = at_next.sqrt() * x_ve_next

            if progress_cb is not None:
                progress_cb(step_idx + 1, len(pairs))

    restored_01 = inverse_data_transform(config, x).clamp(0.0, 1.0)
    per_sec = (time.perf_counter() - t0) / float(b_sz)
    det = {
        "timesteps": len(pairs),
        "batch_size": b_sz,
        "note": "Phụ lục H (tương đương DDRM với η=1, η_b=1, σ_y=0)",
    }
    return [
        MethodResult(
            method_id="ilvr",
            restored_01=restored_01[i : i + 1],
            nfes=len(pairs),
            elapsed_sec=per_sec,
            seed=seed,
            details=dict(det),
        )
        for i in range(b_sz)
    ]


def run_mmse_1step_batch(
    meas_list: List[SharedMeasurement],
    model: nn.Module,
    config: Any,
    device: torch.device,
    seed: int = 1234,
) -> List[MethodResult]:
    """Batched 1-step MMSE denoiser (Figure 15)."""
    if len(meas_list) == 1:
        return [run_mmse_1step(meas_list[0], model, config, device, seed=seed)]
    t0 = time.perf_counter()
    b_sz = len(meas_list)
    first = meas_list[0]
    c = config.data.channels
    sz = config.data.image_size

    betas = get_betas_tensor(config, device)
    alphas_cumprod = (1.0 - betas).cumprod(dim=0)
    sigmas = ((1.0 - alphas_cumprod) / alphas_cumprod.clamp_min(1e-12)).sqrt()

    target_sigma = float(first.sigma_0_m11)
    t_idx = int(torch.argmin((sigmas - target_sigma).abs()).item())
    at = alphas_cumprod[t_idx].view(1, 1, 1, 1)
    sigma_matched = float(sigmas[t_idx].item())

    y_img_m11 = torch.cat([m.y_0 for m in meas_list], dim=0).view(b_sz, c, sz, sz)
    x_vp = at.sqrt() * y_img_m11
    t_tensor = torch.full((b_sz,), t_idx, device=device, dtype=torch.float32)

    with torch.inference_mode():
        et = model(x_vp, t_tensor)
        if et.size(1) == 6:
            et = et[:, :3]
        x0_hat_m11 = (x_vp - (1.0 - at).sqrt() * et) / at.sqrt()

    restored_01 = inverse_data_transform(config, x0_hat_m11).clamp(0.0, 1.0)
    per_sec = (time.perf_counter() - t0) / float(b_sz)
    det = {
        "matched_t": t_idx,
        "sigma_t_m11": sigma_matched,
        "sigma_t_01": sigma_matched / 2.0,
        "target_sigma_m11": target_sigma,
        "target_sigma_01": first.sigma_y_01,
        "batch_size": b_sz,
    }
    return [
        MethodResult(
            method_id="mmse_1step",
            restored_01=restored_01[i : i + 1],
            nfes=1,
            elapsed_sec=per_sec,
            seed=seed,
            details=dict(det),
        )
        for i in range(b_sz)
    ]
