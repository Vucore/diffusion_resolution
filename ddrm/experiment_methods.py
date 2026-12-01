"""
experiment_methods.py
---------------------
Implements all restoration methods, model loaders (Simple UNet, OpenAI Guided-Diffusion
Unconditional & Class-Conditional + Classifier Guidance, and GAN priors for DGP),
and exact image quality metrics (PSNR, Wang-2004 SSIM, inpainting missing-region metrics).

Every method consumes the exact same SharedMeasurement (shared y_0, H_funcs, sigma_0)
to guarantee strictly fair multi-method comparisons.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    """Standard Wang et al. (2004) SSIM on [0, 1] images, pure PyTorch."""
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
    pad = win_sz // 2

    mu1 = F.conv2d(p, window, padding=pad, groups=channels)
    mu2 = F.conv2d(t, window, padding=pad, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(p * p, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(t * t, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(p * t, window, padding=pad, groups=channels) - mu1_mu2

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
# 3. MODEL LOADERS: SIMPLE UNET, OPENAI GUIDED-DIFFUSION (UNCOND & CC), GAN (DGP)
# ─────────────────────────────────────────────────────────────────────────────

def load_simple_diffusion_model(config: Any, ckpt_path: str, device: torch.device) -> nn.Module:
    model = Model(config)
    states = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(_strip_module_prefix(states), strict=True)
    model.to(device)
    model.eval()
    return model


def _openai_model_defaults(image_size: int, class_cond: bool) -> Dict[str, Any]:
    """Official OpenAI guided-diffusion / DDRM ImageNet 256 & 512 defaults."""
    if image_size == 512:
        return dict(
            image_size=512,
            class_cond=class_cond,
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
    if image_size == 256:
        return dict(
            image_size=256,
            class_cond=class_cond,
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
    # 64 or 128 guided-diffusion
    return dict(
        image_size=image_size,
        class_cond=class_cond,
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


def load_openai_diffusion_and_classifier(
    image_size: int,
    diffusion_ckpt_path: str,
    device: torch.device,
    class_cond: bool = True,
    classifier_ckpt_path: Optional[str] = None,
    classifier_scale: float = 1.0,
) -> Tuple[nn.Module, Optional[Callable]]:
    """
    Loads OpenAI guided-diffusion UNet (unconditional or class-conditional) and
    optional time-dependent classifier for DDRM-CC (official ImageNet configuration).
    """
    from guided_diffusion.script_util import create_classifier, create_model

    model_kwargs = _openai_model_defaults(image_size, class_cond=class_cond)
    model = create_model(**model_kwargs)
    states = torch.load(diffusion_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(_strip_module_prefix(states), strict=True)
    model.to(device)
    model.eval()

    cls_fn = None
    if class_cond and classifier_ckpt_path and os.path.isfile(classifier_ckpt_path):
        classifier = create_classifier(
            image_size=image_size,
            classifier_use_fp16=False,
            classifier_width=128,
            classifier_depth=2,
            classifier_attention_resolutions="32,16,8",
            classifier_use_scale_shift_norm=True,
            classifier_resblock_updown=True,
            classifier_pool="attention",
        )
        cls_states = torch.load(classifier_ckpt_path, map_location=device, weights_only=False)
        classifier.load_state_dict(_strip_module_prefix(cls_states), strict=True)
        classifier.to(device)
        classifier.eval()

        def cond_fn(x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            with torch.enable_grad():
                x_in = x.detach().requires_grad_(True)
                logits = classifier(x_in, t)
                log_probs = F.log_softmax(logits, dim=-1)
                selected = log_probs[range(len(logits)), y.view(-1)]
                return torch.autograd.grad(selected.sum(), x_in)[0] * float(classifier_scale)

        cls_fn = cond_fn

    return model, cls_fn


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


# ─────────────────────────────────────────────────────────────────────────────
# 6. DDRM & DDRM-CC (REUSES EXISTING SAMPLER)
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
    cls_fn: Optional[Callable] = None,
    class_label: Optional[int] = None,
    method_id: str = "ddrm",
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> MethodResult:
    """Runs DDRM (unconditional) or DDRM-CC (class-conditional) on shared measurement y_0."""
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

    classes = None
    if class_label is not None:
        classes = torch.tensor([int(class_label)], device=device, dtype=torch.long)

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
            cls_fn=cls_fn,
            classes=classes,
            progress_cb=progress_cb,
            use_tqdm=False,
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
            "eta": float(eta),
            "etaB": float(etaB),
            "class_label": class_label,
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
