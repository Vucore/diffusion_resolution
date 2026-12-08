"""
modal_app.py
------------
Serverless GPU deployment on Modal (https://modal.com) for AI Diffusion Studio:
  - Persistent Modal Volume (`ddrm-face64-vol` mounted at `/vol`) holding:
      /vol/ckpt_708000.pth                         (uploaded once from local machine)
      /vol/Test/                                   (uploaded once: 3,000 FFHQ 64x64 images)
      /vol/models/diffusion-stylegan2-celeba.pkl   (auto-downloaded by `setup_assets`)
      /vol/celeba_hq_64/                           (auto-downloaded by `setup_assets`: 1,000 CelebA-HQ 64x64 images)
      /vol/cache/torch/                            (cached torch-fidelity TF Inception-v3 weights)
      /vol/results/                                (auto-saved CSV / JSON / PNG / ZIP reports)

Quickstart:
  1) uv pip install modal && modal setup
  2) Upload your diffusion checkpoint & 3,000 FFHQ test images once:
       modal volume create ddrm-face64-vol
       modal volume put ddrm-face64-vol ckpt_708000.pth /ckpt_708000.pth
       modal volume put ddrm-face64-vol Test /Test
  3) Auto-download StyleGAN2 CelebA 64x64 GAN (.pkl), 1,000 CelebA-HQ 64x64 faces & Inception cache:
       modal run modal_app.py::setup_assets --n-celeba 1000
  4) Launch interactive GPU Streamlit UI:
       modal serve modal_app.py      # dev live link
       modal deploy modal_app.py     # permanent HTTPS link (auto-scales to 0 when idle)
  5) Or run heavy headless GPU batch evaluation (saves directly to /vol/results/):
       modal run modal_app.py::run_batch --task sr_block --dataset ffhq --methods baseline,ddrm,red_sd,snips,dgp --n-images 1000
       modal volume get ddrm-face64-vol /results ./modal_results
"""

from __future__ import annotations

import datetime
import json
import os
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import modal

APP_NAME = "ddrm-face64-studio"
VOLUME_NAME = "ddrm-face64-vol"
GPU_TYPE = os.environ.get("MODAL_GPU", "L4")  # L4 (24GB) recommended; T4 / A10G / A100 also supported

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install(
        "git",
        "ninja-build",
        "build-essential",
        "fonts-dejavu-core",
        "libgl1",
        "libglib2.0-0",
    )
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "streamlit>=1.40.0",
        "pyyaml",
        "pillow",
        "numpy",
        "pandas",
        "altair",
        "scipy",
        "torch-fidelity>=0.4.0",
        "tqdm",
        "huggingface-hub>=0.25.0",
        "datasets>=3.0.0",
        "psutil",
        "click",
        "ninja",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/Zhendong-Wang/Diffusion-GAN.git /opt/diffusion-gan"
    )
    .env(
        {
            "STYLEGAN2_REPO_DIR": "/opt/diffusion-gan/diffusion-stylegan2",
            "TORCH_CUDA_ARCH_LIST": "8.9;8.6;7.5",
            "TORCH_HOME": "/vol/cache/torch",
            "HF_HOME": "/vol/cache/hf",
            "DDRM_CKPT_PATH": "/vol/ckpt_708000.pth",
            "DDRM_CONFIG_PATH": "/app/ddrm/configs/custom.yml",
            "DDRM_TEST_DIR": "/vol/Test",
            "DDRM_CELEBA_DIR": "/vol/celeba_hq_64",
            "DDRM_GAN_CKPT_PATH": "/vol/models/diffusion-stylegan2-celeba.pkl",
            "DDRM_RESULTS_DIR": "/vol/results",
            "MODAL_VOLUME_NAME": VOLUME_NAME,
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir("ddrm", remote_path="/app/ddrm")
)

app = modal.App(name=APP_NAME, image=image)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CLOUD ASSET SETUP: DOWNLOAD STYLEGAN2 CELEBA-64 (.PKL) + CELEBA-HQ 64x64
# ─────────────────────────────────────────────────────────────────────────────

@app.function(
    gpu=GPU_TYPE,
    volumes={"/vol": vol},
    timeout=1800,
)
def setup_assets(n_celeba: int = 1000, hf_token: str = "", force_redownload: bool = False):
    """
    Downloads directly inside Modal cloud into `/vol`:
      1) `diffusion-stylegan2-celeba.pkl` (StyleGAN2 64x64 G_ema + D) from `zhendongw/diffusion-gan`
      2) `n_celeba` cross-domain CelebA-HQ faces cleanly resized to 64x64 PNGs in `/vol/celeba_hq_64/`
      3) Official TF Inception-v3 weights for `torch-fidelity` KID/FID into `/vol/cache/torch/`
    Pass `--hf-token hf_...` (free Hugging Face read token) if Modal's shared cloud IP hits HTTP 429.
    """
    import shutil
    import torch
    from huggingface_hub import hf_hub_download, list_repo_files
    from PIL import Image

    token = hf_token.strip() or os.environ.get("HF_TOKEN", "").strip() or None
    if token:
        os.environ["HF_TOKEN"] = token

    os.makedirs("/vol/models", exist_ok=True)
    os.makedirs("/vol/celeba_hq_64", exist_ok=True)
    os.makedirs("/vol/cache/torch", exist_ok=True)
    os.makedirs("/vol/results", exist_ok=True)

    # 1) Download Diffusion-StyleGAN2 CelebA 64x64 (.pkl)
    gan_dst = "/vol/models/diffusion-stylegan2-celeba.pkl"
    if force_redownload or not os.path.isfile(gan_dst):
        print("1/3) Scanning Hugging Face repo `zhendongw/diffusion-gan` for StyleGAN2 CelebA 64x64 checkpoint...")
        repo_id = "zhendongw/diffusion-gan"
        files = list_repo_files(repo_id, token=token)
        candidates = [
            f for f in files
            if f.lower().endswith(".pkl") and "stylegan2" in f.lower() and "celeba" in f.lower()
        ]
        if not candidates:
            raise RuntimeError(f"Could not find CelebA StyleGAN2 .pkl in {repo_id}. Available files: {files}")
        target_file = sorted(candidates)[0]
        print(f"    Downloading `{target_file}` from `{repo_id}`...")
        cached_path = hf_hub_download(repo_id=repo_id, filename=target_file, token=token)
        shutil.copy2(cached_path, gan_dst)
        vol.commit()
        print(f"    Saved GAN checkpoint -> {gan_dst} ({os.path.getsize(gan_dst) / 1e6:.1f} MB)")
    else:
        print(f"1/3) GAN checkpoint already exists -> {gan_dst} ({os.path.getsize(gan_dst) / 1e6:.1f} MB)")

    # 2) Download & resize cross-domain CelebA-HQ BEFORE adding /app/ddrm to sys.path
    #    (avoids name collision between Hugging Face `datasets` and local `/app/ddrm/datasets`)
    existing_celeba = [f for f in os.listdir("/vol/celeba_hq_64") if f.lower().endswith(".png")]
    if force_redownload and existing_celeba:
        for old_fn in existing_celeba:
            try:
                os.remove(os.path.join("/vol/celeba_hq_64", old_fn))
            except OSError:
                pass
        existing_celeba = []

    if force_redownload or len(existing_celeba) < int(n_celeba):
        print(f"2/3) Streaming {int(n_celeba):,} cross-domain CelebA-HQ images (256x256 Parquet -> 64x64 PNG)...")
        from datasets import load_dataset

        # Prioritize official held-out CelebA-HQ evaluation split (`validation` = 2,000 held-out images)
        sources = [
            ("mattymchen/celeba-hq", "validation"),
            ("korexyz/celeba-hq-256x256", "train"),
            ("eurecom-ds/celeba-hq-256", "train"),
        ]
        ds_iter = None
        used_src = ""
        for repo_ds, split_name in sources:
            try:
                ds_iter = load_dataset(repo_ds, split=split_name, streaming=True, token=token)
                used_src = f"{repo_ds} ({split_name})"
                break
            except Exception as exc:
                print(f"    Source `{repo_ds}` unavailable ({exc}), trying next...")

        if ds_iter is None:
            raise RuntimeError("Could not load any CelebA/CelebA-HQ source from Hugging Face.")

        print(f"    Streaming from `{used_src}`...")
        count = 0
        for item in ds_iter:
            im = item.get("image") or item.get("img")
            if im is None:
                for v in item.values():
                    if isinstance(v, Image.Image):
                        im = v
                        break
            if im is None:
                continue
            if not isinstance(im, Image.Image):
                im = Image.fromarray(im)
            im = im.convert("RGB")
            if im.width != im.height:
                side = min(im.width, im.height)
                left = (im.width - side) // 2
                top = (im.height - side) // 2
                im = im.crop((left, top, left + side, top + side))
            if im.size != (64, 64):
                im = im.resize((64, 64), Image.BICUBIC)
            im.save(f"/vol/celeba_hq_64/celeba_hq_{count:05d}.png", format="PNG")
            count += 1
            if count >= int(n_celeba):
                break
        vol.commit()
        print(f"    Saved {count:,} CelebA-HQ 64x64 PNGs -> /vol/celeba_hq_64/")
    else:
        print(f"2/3) CelebA-HQ 64x64 already ready: {len(existing_celeba):,} images in /vol/celeba_hq_64/")

    # Clear HF `datasets` from sys.modules so `/app/ddrm/datasets` imports cleanly next
    for mod_k in [k for k in list(sys.modules.keys()) if k == "datasets" or k.startswith("datasets.")]:
        del sys.modules[mod_k]

    # 3) Verify StyleGAN2 G_ema + D bundle and warm torch-fidelity Inception-v3 cache
    sys.path.insert(0, "/app/ddrm")
    from experiment_methods import compute_distribution_metrics_from_dirs, load_stylegan2_bundle

    bundle = load_stylegan2_bundle(gan_dst, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    print(
        f"    Verified GAN bundle: res={bundle.img_resolution}x{bundle.img_resolution}, "
        f"z_dim={bundle.z_dim}, has_D={bundle.D is not None}, d_call_spec={bundle.d_call_spec}"
    )

    print("3/3) Caching official torch-fidelity Inception-v3 weights in /vol/cache/torch...")

    celeba_files = sorted([f for f in os.listdir("/vol/celeba_hq_64") if f.endswith(".png")])[:20]
    if len(celeba_files) >= 20:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            for fn in celeba_files:
                shutil.copy2(f"/vol/celeba_hq_64/{fn}", f"{tmp_a}/{fn}")
                shutil.copy2(f"/vol/celeba_hq_64/{fn}", f"{tmp_b}/{fn}")
            dm = compute_distribution_metrics_from_dirs(tmp_a, tmp_b, n_images=20, use_cuda=torch.cuda.is_available())
            print(f"    Inception-v3 cache verified (smoke KID={dm.get('kid_x1e3')}).")

    vol.commit()

    # Final readiness summary
    has_diff = os.path.isfile("/vol/ckpt_708000.pth")
    n_ffhq = len([f for f in os.listdir("/vol/Test") if f.lower().endswith((".png", ".jpg", ".jpeg"))]) if os.path.isdir("/vol/Test") else 0
    n_cel = len([f for f in os.listdir("/vol/celeba_hq_64") if f.lower().endswith(".png")])
    print("\n=== MODAL VOLUME READINESS SUMMARY ===")
    print(f"  Diffusion checkpoint (/vol/ckpt_708000.pth): {'OK' if has_diff else 'MISSING (run: modal volume put ddrm-face64-vol ckpt_708000.pth /ckpt_708000.pth)'}")
    print(f"  FFHQ Test set (/vol/Test):                   {n_ffhq:,} images {'OK' if n_ffhq > 0 else 'MISSING (run: modal volume put ddrm-face64-vol Test /Test)'}")
    print(f"  CelebA-HQ 64x64 (/vol/celeba_hq_64):         {n_cel:,} images OK")
    print(f"  StyleGAN2 GAN (/vol/models/...celeba.pkl):   OK ({bundle.img_resolution}x{bundle.img_resolution}, G_ema + D={bundle.D is not None})")


# ─────────────────────────────────────────────────────────────────────────────
# 2. INTERACTIVE GPU STREAMLIT WEB SERVER
# ─────────────────────────────────────────────────────────────────────────────

@app.function(
    gpu=GPU_TYPE,
    volumes={"/vol": vol},
    scaledown_window=300,
    timeout=3600,
)
@modal.concurrent(max_inputs=100)
@modal.web_server(8000, startup_timeout=120)
def web_ui():
    """Serves the full Streamlit UI backed by Modal GPU CUDA + persistent /vol storage."""
    vol.reload()
    target = "/app/ddrm/streamlit_app.py"
    cmd = (
        f"streamlit run {shlex.quote(target)} "
        "--server.port 8000 "
        "--server.address 0.0.0.0 "
        "--server.headless true "
        "--server.enableCORS false "
        "--server.enableXsrfProtection false"
    )
    subprocess.Popen(cmd, shell=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. HEADLESS GPU BATCH RUNNER (IDEAL FOR 1,000–3,000 IMAGES × DGP / SNIPS)
# ─────────────────────────────────────────────────────────────────────────────

@app.function(
    gpu=GPU_TYPE,
    cpu=4.0,  # 4 vCPUs prevent Python dispatch / autograd bottleneck during multi-stream DGP
    volumes={"/vol": vol},
    timeout=28800,  # up to 8 hours for heavy 1,000-3,000 image GPU runs
)
def run_batch(
    task: str = "sr_block",
    dataset: str = "ffhq",
    methods: str = "nodgp",
    n_images: int = 0,
    batch_size: int = 128,
    sigma_y: float = -1.0,
    factor: int = 4,
    ddrm_steps: int = 20,
    ddrm_eta: float = 0.85,
    ddrm_eta_b: float = 1.0,
    red_steps: int = 0,
    red_lambda: float = 500.0,
    snips_steps: int = 1000,
    snips_c: float = 0.67,
    dgp_steps: int = 600,
    dgp_d_weight: float = 0.5,
    dgp_finetune_g: bool = True,
    dgp_workers: int = 0,
    allow_dgp_celeba: bool = False,
    seed: int = 1234,
    preview_limit: int = 8,
):
    """
    Runs a full reproducible evaluation on GPU and commits CSV/JSON/PNG/ZIP directly to `/vol/results/`.
      - task: sr_block | sr_bicubic | deblur_uni | deblur_aniso | deblur_gauss | inpainting | color | deno | cs
      - dataset: ffhq (/vol/Test) | celeba (/vol/celeba_hq_64) | or custom directory path inside /vol
      - methods: 'nodgp' (default: all valid methods except DGP) | 'all' (includes DGP; auto-skips on celeba) | 'fast' (no SNIPS/DGP) | comma list
      - red_steps: 0 = auto (100 for SR, 500 for Deblurring)
      - n_images: 0 = ALL images in the dataset; or specify e.g. 1000
    """
    import torch
    import torchvision.transforms as transforms
    import yaml
    from PIL import Image

    vol.reload()
    sys.path.insert(0, "/app/ddrm")
    from ddrm_tab import DEFAULT_TASK_CONFIGS, _load_pil_face
    from experiment_methods import (
        MIN_IMAGES_FOR_KID,
        _save_tensor01_png,
        compute_distribution_metrics_from_dirs,
        compute_inpainting_missing_metrics,
        compute_psnr,
        compute_ssim,
        load_simple_diffusion_model,
        load_stylegan2_bundle,
        run_baseline_batch,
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

    if task not in TASK_CATALOG:
        raise ValueError(f"Unknown task `{task}`. Choose from: {list(TASK_CATALOG.keys())}")

    def _dict2ns(d):
        ns = type("Namespace", (), {})()
        for k, v in d.items():
            setattr(ns, k, _dict2ns(v) if isinstance(v, dict) else v)
        return ns

    with open("/app/ddrm/configs/custom.yml", "r", encoding="utf-8") as f:
        config = _dict2ns(yaml.safe_load(f))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    image_size = int(config.data.image_size)

    # Resolve dataset directory
    if dataset.lower() == "ffhq":
        ds_dir = "/vol/Test"
        ds_label = "FFHQ Test/"
    elif dataset.lower() == "celeba":
        ds_dir = "/vol/celeba_hq_64"
        ds_label = "CelebA-HQ 64x64"
    else:
        ds_dir = dataset
        ds_label = os.path.basename(ds_dir.rstrip("/")) or dataset

    if not os.path.isdir(ds_dir):
        raise FileNotFoundError(f"Dataset directory not found: {ds_dir}")

    valid_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    all_imgs = sorted([f for f in os.listdir(ds_dir) if f.lower().endswith(valid_exts)])
    if int(n_images) > 0:
        all_imgs = all_imgs[: int(n_images)]
    n_total = len(all_imgs)
    if n_total == 0:
        raise RuntimeError(f"No images found in {ds_dir}")

    # Build task parameters
    task_params = dict(DEFAULT_TASK_CONFIGS[task])
    if task in ("sr_block", "sr_bicubic"):
        task_params["factor"] = int(factor)
    if float(sigma_y) >= 0.0:
        task_params["sigma_y"] = float(sigma_y)

    # Resolve auto RED-SD steps (100 for SR, 500 for Deblurring)
    eff_red_steps = int(red_steps) if int(red_steps) > 0 else (100 if task.startswith("sr") else 500)

    # Parse requested methods: "nodgp" (default) | "all" (with DGP) | "fast" (no SNIPS/DGP) | comma list
    m_mode = methods.strip().lower()
    if m_mode == "nodgp":
        req_methods = [m for m in get_ordered_methods_for_task(task, include_extensions=True) if m != "dgp"]
    elif m_mode == "all":
        req_methods = get_ordered_methods_for_task(task, include_extensions=True)
        if dataset.lower() == "celeba" and not allow_dgp_celeba and "dgp" in req_methods:
            req_methods = [m for m in req_methods if m != "dgp"]
            print("  [Auto] Skipping `dgp` on `celeba` to prevent CelebA train-data overlap (pass --allow-dgp-celeba to force).")
    elif m_mode == "fast":
        req_methods = [m for m in get_ordered_methods_for_task(task, include_extensions=True) if m not in ("snips", "dgp")]
    else:
        req_methods = [m.strip() for m in methods.split(",") if m.strip()]

    valid_methods = [m for m in req_methods if m in METHOD_CATALOG and task in METHOD_CATALOG[m]["supported_tasks"]]
    if not valid_methods:
        raise ValueError(f"No valid methods for task `{task}` from `{req_methods}`.")
    if dataset.lower() == "celeba" and "dgp" in valid_methods and not allow_dgp_celeba:
        print(
            "  [Cảnh báo] Đang chạy `dgp` trên `celeba` trong khi `diffusion-stylegan2-celeba.pkl` "
            "được huấn luyện trên CelebA (nguy cơ lộ dữ liệu huấn luyện). Khuyến nghị chỉ đánh giá DGP trên `ffhq`.",
            flush=True,
        )

    # Load required checkpoints once onto GPU
    needs_diff = any(METHOD_CATALOG[m]["needs_diffusion"] for m in valid_methods)
    needs_gan = any(METHOD_CATALOG[m]["needs_gan"] for m in valid_methods)
    diff_model = load_simple_diffusion_model(config, "/vol/ckpt_708000.pth", device) if needs_diff else None
    if diff_model is not None and device.type == "cuda" and any(m in ("snips", "red_sd") for m in valid_methods):
        try:
            diff_model = torch.compile(diff_model, mode="default", dynamic=False)
            print("  ⚡ Đã bật torch.compile (static) + BF16 + channels_last + SDPA cho UNet khuếch tán!", flush=True)
        except Exception as _ce:
            print(f"  [Info] Dùng chế độ eager BF16 + channels_last + SDPA cho UNet ({_ce})", flush=True)
    gan_bundle = load_stylegan2_bundle("/vol/models/diffusion-stylegan2-celeba.pkl", device) if needs_gan else None

    print(f"Running `{task}` on {ds_label} ({n_total:,} images, batch={batch_size}, device={device})")
    print(f"  task_params = {task_params}")
    print(f"  methods     = {valid_methods}")

    shared_op = build_task_operator(task, task_params, config.data.channels, image_size, device)
    eff_batch = max(1, min(int(batch_size), n_total))
    run_dist = n_total >= MIN_IMAGES_FOR_KID

    display_map = {
        "baseline": _baseline_display_name(task, task_params),
        "h_pinv": "Nghịch đảo giả H†y",
        "mmse_1step": "MMSE 1 bước",
        "ddrm": f"DDRM ({ddrm_steps}b)",
        "red_sd": f"RED-SD ({eff_red_steps}v)",
        "snips": f"SNIPS ({snips_steps}m)",
        "dgp": f"DGP ({dgp_steps}b)",
    }

    records: List[Dict[str, Any]] = []
    image_rows: List[Dict[str, Any]] = []
    dist_metrics_by_display: Dict[str, Dict[str, Any]] = {}
    actual_cond = f"{ds_label} ({n_total:,} ảnh) · ckpt_708000.pth · {str(device).upper()}"

    with tempfile.TemporaryDirectory(prefix="modal_eval_") as stream_root:
        import time as _time

        def _fmt_dur(sec: float) -> str:
            sec_i = int(round(max(0.0, sec)))
            h, rem = divmod(sec_i, 3600)
            m, s = divmod(rem, 60)
            if h > 0:
                return f"{h}h{m:02d}m{s:02d}s"
            if m > 0:
                return f"{m}m{s:02d}s"
            return f"{sec:.1f}s"

        orig_dir = os.path.join(stream_root, "orig")
        job_dirs = {m: os.path.join(stream_root, f"m_{m}") for m in valid_methods}
        if run_dist:
            os.makedirs(orig_dir, exist_ok=True)
            for d in job_dirs.values():
                os.makedirs(d, exist_ok=True)

        total_chunks = (n_total + eff_batch - 1) // eff_batch
        t_task_start = _time.perf_counter()

        for chunk_idx, chunk_start in enumerate(range(0, n_total, eff_batch), start=1):
            t_chunk0 = _time.perf_counter()
            chunk_files = all_imgs[chunk_start : chunk_start + eff_batch]
            chunk_meas = []
            chunk_rows = []
            for loc_i, fn in enumerate(chunk_files):
                g_idx = chunk_start + loc_i
                pil_i = _load_pil_face(os.path.join(ds_dir, fn), image_size, center_crop_square=True)
                t01_i = transforms.ToTensor()(pil_i).unsqueeze(0).to(device)
                sm = create_shared_measurement(
                    clean_01=t01_i,
                    image_name=fn,
                    task_id=task,
                    task_params=task_params,
                    config=config,
                    device=device,
                    measurement_seed=int(seed) + g_idx,
                    simulate=True,
                    precomputed_operator=shared_op,
                )
                chunk_meas.append(sm)
                if run_dist:
                    _save_tensor01_png(sm.clean_01, os.path.join(orig_dir, f"{g_idx:06d}.png"))
                if g_idx < int(preview_limit):
                    chunk_rows.append({
                        "image_name": fn,
                        "orig_pil": pil_i,
                        "deg_pil": tensor01_to_pil(sm.display_degraded_01),
                        "method_entries": [],
                    })
                else:
                    chunk_rows.append(None)

            elapsed_so_far = _time.perf_counter() - t_task_start
            pct_start = 100.0 * chunk_start / float(n_total)
            pct_end = 100.0 * (chunk_start + len(chunk_files)) / float(n_total)
            eta_txt = ""
            if chunk_start > 0:
                rem_sec = elapsed_so_far * (n_total - chunk_start) / float(chunk_start)
                eta_txt = f" | Đã chạy: {_fmt_dur(elapsed_so_far)} | Dự kiến còn: ~{_fmt_dur(rem_sec)}"
            print(
                f"\n[{task} | {ds_label}] Chunk {chunk_idx}/{total_chunks} "
                f"(ảnh {chunk_start + 1}–{chunk_start + len(chunk_files)}/{n_total:,} · {pct_start:.0f}%→{pct_end:.0f}%){eta_txt}",
                flush=True,
            )

            n_methods = len(valid_methods)
            for m_i_idx, mid in enumerate(valid_methods, start=1):
                _t_m0 = _time.perf_counter()
                job_seed = int(seed) + chunk_start
                m_lbl = display_map[mid]
                print(f"  ▶ [{m_i_idx}/{n_methods}] Đang chạy {m_lbl} trên {len(chunk_meas)} ảnh...", flush=True)

                last_pct_logged = [-1]

                def _step_log_cb(step_i: int, step_n: int, _lbl=m_lbl, _t0=_t_m0, _last=last_pct_logged):
                    pct = int((100 * step_i) // max(1, step_n))
                    bucket = (pct // 25) * 25
                    if bucket >= 25 and bucket > _last[0] and step_i < step_n:
                        _last[0] = bucket
                        dt = _time.perf_counter() - _t0
                        eta_m = dt * (step_n - step_i) / max(1, step_i)
                        print(f"      ↳ {_lbl}: bước {step_i}/{step_n} ({pct}%) · {_fmt_dur(dt)} · còn ~{_fmt_dur(eta_m)}", flush=True)

                def _dgp_img_log_cb(done_i: int, tot_i: int, dt: float, _lbl=m_lbl):
                    stride = max(1, min(16, tot_i // 4 if tot_i >= 4 else 1))
                    if done_i % stride == 0 or done_i == tot_i:
                        sec_per_img = dt / max(1, done_i)
                        rem = sec_per_img * (tot_i - done_i)
                        pct = 100.0 * done_i / float(tot_i)
                        print(
                            f"      ↳ {_lbl}: ảnh {done_i}/{tot_i} ({pct:.0f}%) · {sec_per_img:.2f}s/ảnh · "
                            f"đã chạy {_fmt_dur(dt)} · còn ~{_fmt_dur(rem)} trong chunk",
                            flush=True,
                        )

                if mid == "baseline":
                    mres_list = run_baseline_batch(chunk_meas, config, task_params, seed=job_seed)
                    used_ckpt = "Không dùng"
                elif mid == "h_pinv":
                    mres_list = [run_h_pinv(m_i, config, seed=job_seed) for m_i in chunk_meas]
                    used_ckpt = "Không dùng"
                elif mid == "mmse_1step":
                    mres_list = run_mmse_1step_batch(chunk_meas, diff_model, config, device, seed=job_seed)
                    used_ckpt = "ckpt_708000.pth"
                elif mid == "ddrm":
                    mres_list = run_ddrm_batch(
                        chunk_meas, diff_model, config, device,
                        timesteps=int(ddrm_steps), eta=float(ddrm_eta), etaB=float(ddrm_eta_b), seed=job_seed,
                    )
                    used_ckpt = "ckpt_708000.pth"
                elif mid == "red_sd":
                    mres_list = run_red_sd_batch(
                        chunk_meas, diff_model, config, device,
                        num_iters=eff_red_steps, lam=float(red_lambda), seed=job_seed, progress_cb=_step_log_cb,
                    )
                    used_ckpt = "ckpt_708000.pth"
                elif mid == "snips":
                    mres_list = run_snips_batch(
                        chunk_meas, diff_model, config, device,
                        timesteps=int(snips_steps), tau=1, c_param=float(snips_c), seed=job_seed, progress_cb=_step_log_cb,
                    )
                    used_ckpt = "ckpt_708000.pth"
                elif mid == "dgp":
                    mres_list = run_dgp_batch(
                        chunk_meas, gan_bundle, config, device,
                        total_nfes=int(dgp_steps), d_loss_weight=float(dgp_d_weight),
                        finetune_g=bool(dgp_finetune_g), seed=job_seed,
                        image_cb=_dgp_img_log_cb, num_workers=int(dgp_workers),
                    )
                    used_ckpt = "diffusion-stylegan2-celeba.pkl"
                else:
                    raise ValueError(mid)

                chunk_psnrs: List[float] = []
                chunk_ssims: List[float] = []
                for loc_i, (sm, mres, re_dict) in enumerate(zip(chunk_meas, mres_list, chunk_rows)):
                    g_idx = chunk_start + loc_i
                    if run_dist:
                        _save_tensor01_png(mres.restored_01, os.path.join(job_dirs[mid], f"{g_idx:06d}.png"))

                    psnr_v = compute_psnr(mres.restored_01, sm.clean_01)
                    ssim_v = compute_ssim(mres.restored_01, sm.clean_01)
                    chunk_psnrs.append(psnr_v)
                    chunk_ssims.append(ssim_v)
                    s_per_it = round(mres.elapsed_sec / mres.nfes, 5) if mres.nfes > 0 else None
                    miss_psnr, miss_mse, miss_mae = None, None, None
                    if task == "inpainting":
                        mm = compute_inpainting_missing_metrics(mres.restored_01, sm.clean_01, sm.op_meta["mask_np"])
                        miss_psnr, miss_mse, miss_mae = mm["missing_psnr"], mm["missing_mse"], mm["missing_mae"]

                    records.append({
                        "image_name": sm.image_name,
                        "task_id": task,
                        "task_name": TASK_CATALOG[task]["name"],
                        "H_config": sm.op_meta["summary"],
                        "method_id": mid,
                        "method_display": m_lbl,
                        "actual_condition": actual_cond,
                        "sigma_y_01": sm.sigma_y_01,
                        "sigma_0_m11": sm.sigma_0_m11,
                        "empirical_noise_std_01": round(sm.empirical_noise_std_01, 5),
                        "measurement_seed": sm.measurement_seed,
                        "sampler_seed": job_seed,
                        "checkpoint": used_ckpt,
                        "device": str(device),
                        "nfes": mres.nfes,
                        "runtime_sec": round(mres.elapsed_sec, 4),
                        "sec_per_nfe": s_per_it,
                        "psnr": round(psnr_v, 3),
                        "ssim": round(ssim_v, 4),
                        "missing_psnr_ext": round(miss_psnr, 3) if miss_psnr is not None else None,
                        "missing_mse_ext": round(miss_mse, 6) if miss_mse is not None else None,
                        "missing_mae_ext": round(miss_mae, 5) if miss_mae is not None else None,
                    })
                    if re_dict is not None:
                        re_dict["method_entries"].append({
                            "method_id": mid,
                            "name": m_lbl,
                            "pil": tensor01_to_pil(mres.restored_01),
                            "psnr": psnr_v,
                            "ssim": ssim_v,
                            "nfes": mres.nfes,
                            "runtime": mres.elapsed_sec,
                            "seed": job_seed,
                        })

                dt_m = _time.perf_counter() - _t_m0
                avg_p = sum(chunk_psnrs) / max(1, len(chunk_psnrs))
                avg_s = sum(chunk_ssims) / max(1, len(chunk_ssims))
                print(
                    f"  ✓ Xong {m_lbl}: {_fmt_dur(dt_m)} ({dt_m / max(1, len(chunk_meas)):.3f}s/ảnh) | "
                    f"PSNR TB chunk = {avg_p:.2f} dB · SSIM = {avg_s:.4f}",
                    flush=True,
                )

            print(
                f"  ==> Hoàn tất Chunk {chunk_idx}/{total_chunks} trong {_fmt_dur(_time.perf_counter() - t_chunk0)} "
                f"(tổng tiến độ {task}: {chunk_start + len(chunk_files):,}/{n_total:,} ảnh · {pct_end:.0f}%)",
                flush=True,
            )

            for re_dict in chunk_rows:
                if re_dict is not None:
                    image_rows.append(re_dict)

        if run_dist:
            print(f"\n[{task}] 📏 Đang tính KID & FID (`torch-fidelity` trên {n_total:,} ảnh)...", flush=True)
            for mid in valid_methods:
                _t_d0 = _time.perf_counter()
                dm = compute_distribution_metrics_from_dirs(
                    orig_dir=orig_dir,
                    rest_dir=job_dirs[mid],
                    n_images=n_total,
                    use_cuda=torch.cuda.is_available(),
                )
                dist_metrics_by_display[display_map[mid]] = dm
                print(
                    f"  ✓ KID/FID [{display_map[mid]}]: KID={dm.get('kid_x1e3')} · FID={dm.get('fid')} "
                    f"({_fmt_dur(_time.perf_counter() - _t_d0)})",
                    flush=True,
                )

    per_image_df = build_per_image_dataframe(records)
    summary_df = build_task_summary_dataframe(records, dist_metrics_by_display=dist_metrics_by_display)
    ts_tag = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    config_payload: Dict[str, Any] = {
        "timestamp": ts_tag,
        "dataset": ds_label,
        "n_images": n_total,
        "task_id": task,
        "task_params": task_params,
        "methods": valid_methods,
        "gpu": GPU_TYPE,
        "distribution_metrics": dist_metrics_by_display,
    }
    comp_png = build_comparison_figure_png(
        image_rows=image_rows,
        title=f"{TASK_CATALOG[task]['short']} | {ds_label} | N={n_total:,}",
        subtitle=actual_cond,
        cell_size=192,
    )
    zip_bytes = build_report_zip_bytes(per_image_df, summary_df, config_payload, comp_png, image_rows)

    sig_tag = "0" if abs(float(task_params.get("sigma_y", 0.0))) < 1e-9 else f"{float(task_params.get('sigma_y', 0.0)):g}"
    if valid_methods == ["dgp"]:
        m_tag = "dgp"
    elif valid_methods == ["snips"]:
        m_tag = "snips"
    elif "dgp" not in valid_methods and "snips" not in valid_methods:
        m_tag = "fast"
    elif "dgp" not in valid_methods:
        m_tag = "nodgp"
    else:
        m_tag = "all"
    out_dir = f"/vol/results/{task}_sig{sig_tag}_{dataset}_{n_total}imgs_{m_tag}_{ts_tag}"
    os.makedirs(out_dir, exist_ok=True)
    per_image_df.to_csv(os.path.join(out_dir, "per_image_metrics.csv"), index=False, encoding="utf-8-sig")
    summary_df.to_csv(os.path.join(out_dir, "task_summary.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_dir, "experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(config_payload, f, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(out_dir, "comparison_figure.png"), "wb") as f:
        f.write(comp_png)
    with open(os.path.join(out_dir, "report.zip"), "wb") as f:
        f.write(zip_bytes)
    vol.commit()

    print(f"\n=== BẢNG TỔNG HỢP [{task} | {ds_label} | N={n_total:,}] ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"\n💾 Đã lưu báo cáo -> {out_dir}", flush=True)
    return out_dir


# ─────────────────────────────────────────────────────────────────────────────
# 4. CPU HELPER: MERGE ALL RUNS (INCLUDING SEPARATE NON-DGP + DGP RUNS!)
# ─────────────────────────────────────────────────────────────────────────────

def _merge_results_dir_local(res_root: str) -> Tuple[str, str]:
    """
    Pure helper (also unit-testable locally) that merges all `*/task_summary.csv` into:
      1) ALL_TASKS_SUMMARY.csv         (full history of every run)
      2) COMBINED_BY_TASK_SUMMARY.csv  (deduplicated unified table per (dataset, task, sigma_y, N)
                                        combining non-DGP runs + separate DGP runs into one table!)
    """
    import pandas as pd

    frames = []
    for entry in sorted(os.listdir(res_root)):
        sub_dir = os.path.join(res_root, entry)
        csv_path = os.path.join(sub_dir, "task_summary.csv")
        cfg_path = os.path.join(sub_dir, "experiment_config.json")
        if not os.path.isfile(csv_path):
            continue
        df = pd.read_csv(csv_path)
        meta: Dict[str, Any] = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        tp = meta.get("task_params", {})
        ts_val = str(meta.get("timestamp", entry)).replace("-", "").replace(":", "")
        raw_sig = tp.get("sigma_y", None)
        if raw_sig is None or raw_sig == "":
            sig_norm: Any = ""
        else:
            try:
                sig_norm = round(float(raw_sig), 6)
            except (TypeError, ValueError):
                sig_norm = str(raw_sig)
        df.insert(0, "Thời điểm", ts_val)
        df.insert(1, "Thư mục chạy", entry)
        df.insert(2, "Bộ dữ liệu", meta.get("dataset") or meta.get("dataset_label", ""))
        df.insert(3, "Tác vụ", meta.get("task_id", ""))
        df.insert(4, "Nhiễu σ_y", sig_norm)
        frames.append(df)

    if not frames:
        return "", ""

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(by=["Bộ dữ liệu", "Tác vụ", "Nhiễu σ_y", "Số ảnh", "Thời điểm"], kind="stable")
    all_csv = os.path.join(res_root, "ALL_TASKS_SUMMARY.csv")
    merged.to_csv(all_csv, index=False, encoding="utf-8-sig")

    # Deduplicate by (Bộ dữ liệu, Tác vụ, Nhiễu σ_y, Số ảnh, Phương pháp), keeping the LATEST run
    dedup_keys = ["Bộ dữ liệu", "Tác vụ", "Nhiễu σ_y", "Số ảnh", "Phương pháp"]
    combined = merged.drop_duplicates(subset=dedup_keys, keep="last").copy()
    task_rank = {
        "sr_block": 0, "sr_bicubic": 1, "deblur_uni": 2, "deblur_aniso": 3,
        "deblur_gauss": 4, "inpainting": 5, "color": 6, "deno": 7, "cs": 8,
    }
    combined["_tr"] = combined["Tác vụ"].map(lambda x: task_rank.get(str(x), 99))
    combined["_nf"] = pd.to_numeric(combined["NFEs"], errors="coerce").fillna(-1)
    combined = combined.sort_values(by=["Bộ dữ liệu", "_tr", "Nhiễu σ_y", "Số ảnh", "_nf"], kind="stable")
    combined = combined.drop(columns=["_tr", "_nf", "Thời điểm"])
    comb_csv = os.path.join(res_root, "COMBINED_BY_TASK_SUMMARY.csv")
    combined.to_csv(comb_csv, index=False, encoding="utf-8-sig")
    return all_csv, comb_csv


def _merge_combined_figures_local(
    res_root: str,
    cell_size: int = 192,
    max_rows: int = 8,
) -> Tuple[List[str], str]:
    """
    Pure CPU helper (works identically on Modal Volume and locally on `./modal_results/results`):
    Stitches preview images from ALL separate runs (`fast` + `snips` + `dgp` + `nodgp` + `all`)
    sharing the same `(dataset, task_id, sigma_y, n_images)` into ONE publication-ready PNG per task
    inside `<res_root>/COMBINED_FIGURES/`, plus an offline browsable gallery `COMBINED_FIGURES/index.html`.
    """
    import html as _html
    import io
    import re
    import zipfile

    import pandas as pd
    from PIL import Image

    for cand_ddrm in ("/app/ddrm", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ddrm")):
        if os.path.isdir(cand_ddrm) and cand_ddrm not in sys.path:
            sys.path.insert(0, cand_ddrm)
    from experiment_spec import TASK_CATALOG
    from h_visualizer import build_comparison_figure_png

    task_rank = {
        "sr_block": 0, "sr_bicubic": 1, "deblur_uni": 2, "deblur_aniso": 3,
        "deblur_gauss": 4, "inpainting": 5, "color": 6, "deno": 7, "cs": 8,
    }
    method_rank = {
        "baseline": 0, "h_pinv": 1, "mmse_1step": 2,
        "ddrm": 3, "red_sd": 4, "dgp": 5, "snips": 6,
    }

    # 1. Discover valid run directories and group by (ds_label, task_id, sig_norm, n_images)
    groups: Dict[Tuple[str, str, Any, int], List[Dict[str, Any]]] = {}
    for entry in sorted(os.listdir(res_root)):
        sub_dir = os.path.join(res_root, entry)
        if not os.path.isdir(sub_dir):
            continue
        zip_path = os.path.join(sub_dir, "report.zip")
        per_csv = os.path.join(sub_dir, "per_image_metrics.csv")
        cfg_path = os.path.join(sub_dir, "experiment_config.json")
        if not (os.path.isfile(zip_path) and os.path.isfile(per_csv) and os.path.isfile(cfg_path)):
            continue
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue
        ds_label = str(meta.get("dataset") or meta.get("dataset_label") or "Unknown")
        task_id = str(meta.get("task_id") or "")
        if not task_id:
            continue
        tp = meta.get("task_params", {})
        raw_sig = tp.get("sigma_y", None)
        if raw_sig is None or raw_sig == "":
            sig_norm: Any = ""
        else:
            try:
                sig_norm = round(float(raw_sig), 6)
            except (TypeError, ValueError):
                sig_norm = str(raw_sig)
        try:
            n_imgs = int(meta.get("n_images") or 0)
        except (TypeError, ValueError):
            n_imgs = 0
        ts_val = str(meta.get("timestamp", entry)).replace("-", "").replace(":", "")
        gkey = (ds_label, task_id, sig_norm, n_imgs)
        groups.setdefault(gkey, []).append({
            "entry": entry,
            "ts": ts_val,
            "zip_path": zip_path,
            "per_csv": per_csv,
            "meta": meta,
        })

    if not groups:
        return [], ""

    # Load unified summary CSV (if present) so index.html shows the full metrics table right above each figure
    comb_csv_path = os.path.join(res_root, "COMBINED_BY_TASK_SUMMARY.csv")
    comb_summary_df = pd.read_csv(comb_csv_path) if os.path.isfile(comb_csv_path) else pd.DataFrame()

    out_fig_dir = os.path.join(res_root, "COMBINED_FIGURES")
    os.makedirs(out_fig_dir, exist_ok=True)

    def _slug(s: str) -> str:
        low = s.lower()
        if "ffhq" in low:
            return "ffhq"
        if "celeba" in low:
            return "celeba"
        return re.sub(r"[^a-z0-9]+", "_", low).strip("_") or "ds"

    def _find_method_img(zf: zipfile.ZipFile, name_set: List[str], stem: str, mid: str, seed_val: Any) -> Optional[Image.Image]:
        safe_m = str(mid).replace("/", "_")
        candidates: List[str] = []
        if seed_val is not None and not pd.isna(seed_val):
            try:
                candidates.append(f"images/{stem}_{safe_m}_s{int(round(float(seed_val)))}.png")
            except (TypeError, ValueError):
                pass
        candidates.append(f"images/{stem}_{safe_m}.png")
        for c_name in candidates:
            if c_name in name_set:
                with zf.open(c_name) as fp:
                    return Image.open(io.BytesIO(fp.read())).convert("RGB")
        prefix = f"images/{stem}_{safe_m}_s"
        for zn in name_set:
            if zn.startswith(prefix) and zn.endswith(".png"):
                with zf.open(zn) as fp:
                    return Image.open(io.BytesIO(fp.read())).convert("RGB")
        return None

    sorted_gkeys = sorted(
        groups.keys(),
        key=lambda k: (k[0], task_rank.get(k[1], 99), float(k[2]) if isinstance(k[2], (int, float)) else -1.0, k[3]),
    )

    saved_pngs: List[str] = []
    gallery_cards: List[Dict[str, Any]] = []

    for gkey in sorted_gkeys:
        ds_label, task_id, sig_norm, n_imgs = gkey
        runs = sorted(groups[gkey], key=lambda r: (r["ts"], r["entry"]))

        # Per preview image: {image_name -> {"orig_pil", "deg_pil", "methods": {method_display -> entry_dict}}}
        row_order: List[str] = []
        row_store: Dict[str, Dict[str, Any]] = {}
        method_catalog_meta: Dict[str, Tuple[int, int, str]] = {}  # display -> (method_rank, nfes, display)

        for run in runs:
            try:
                per_df = pd.read_csv(run["per_csv"])
            except Exception:
                continue
            if per_df.empty or "image_name" not in per_df.columns:
                continue

            # Index metrics rows for quick lookup: (image_name, method_display) -> row dict
            img_names_in_run = list(dict.fromkeys(per_df["image_name"].astype(str).tolist()))[: int(max_rows)]
            sub_df = per_df[per_df["image_name"].astype(str).isin(img_names_in_run)]

            with zipfile.ZipFile(run["zip_path"], "r") as zf:
                z_names = zf.namelist()
                z_set = set(z_names)
                for img_name in img_names_in_run:
                    stem = img_name.rsplit(".", 1)[0]
                    orig_z = f"images/{stem}_orig.png"
                    deg_z = f"images/{stem}_degraded_y0.png"
                    if deg_z not in z_set:
                        continue

                    if img_name not in row_store:
                        row_order.append(img_name)
                        row_store[img_name] = {"orig_pil": None, "deg_pil": None, "methods": {}}

                    if orig_z in z_set:
                        with zf.open(orig_z) as fp:
                            row_store[img_name]["orig_pil"] = Image.open(io.BytesIO(fp.read())).convert("RGB")
                    with zf.open(deg_z) as fp:
                        row_store[img_name]["deg_pil"] = Image.open(io.BytesIO(fp.read())).convert("RGB")

                    img_sub = sub_df[sub_df["image_name"].astype(str) == img_name]
                    for _, mrow in img_sub.iterrows():
                        m_disp = str(mrow.get("method_display", ""))
                        m_id = str(mrow.get("method_id", ""))
                        if not m_disp or not m_id:
                            continue
                        pil_m = _find_method_img(zf, z_names, stem, m_id, mrow.get("sampler_seed"))
                        if pil_m is None:
                            continue
                        nfes_v = int(round(float(mrow["nfes"]))) if pd.notna(mrow.get("nfes")) else 0
                        psnr_v = float(mrow["psnr"]) if pd.notna(mrow.get("psnr")) else None
                        ssim_v = float(mrow["ssim"]) if pd.notna(mrow.get("ssim")) else None
                        rt_v = float(mrow["runtime_sec"]) if pd.notna(mrow.get("runtime_sec")) else 0.0
                        row_store[img_name]["methods"][m_disp] = {
                            "method_id": m_id,
                            "name": m_disp,
                            "pil": pil_m,
                            "psnr": psnr_v,
                            "ssim": ssim_v,
                            "nfes": nfes_v,
                            "runtime": rt_v,
                        }
                        method_catalog_meta[m_disp] = (method_rank.get(m_id, 50), nfes_v, m_disp)

        if not row_order or not method_catalog_meta:
            continue

        ordered_displays = sorted(method_catalog_meta.keys(), key=lambda d: method_catalog_meta[d])
        placeholder_pil = Image.new("RGB", (64, 64), (226, 232, 240))

        image_rows: List[Dict[str, Any]] = []
        for img_name in row_order[: int(max_rows)]:
            rinfo = row_store[img_name]
            if rinfo["deg_pil"] is None:
                continue
            entries_row = []
            for m_disp in ordered_displays:
                me = rinfo["methods"].get(m_disp)
                if me is None:
                    me = {
                        "method_id": "missing",
                        "name": m_disp,
                        "pil": placeholder_pil,
                        "psnr": None,
                        "ssim": None,
                        "nfes": method_catalog_meta[m_disp][1],
                        "runtime": None,
                    }
                entries_row.append(me)
            image_rows.append({
                "image_name": img_name,
                "orig_pil": rinfo["orig_pil"],
                "deg_pil": rinfo["deg_pil"],
                "method_entries": entries_row,
            })

        if not image_rows:
            continue

        sig_tag = "0" if (isinstance(sig_norm, (int, float)) and abs(float(sig_norm)) < 1e-9) else (f"{sig_norm:g}" if isinstance(sig_norm, (int, float)) else "na")
        t_meta = TASK_CATALOG.get(task_id, {})
        t_short = t_meta.get("short", task_id)
        t_name = t_meta.get("name", task_id)
        png_filename = f"{_slug(ds_label)}_{task_id}_sig{sig_tag}_{n_imgs}imgs.png"
        png_path = os.path.join(out_fig_dir, png_filename)

        subtitle = f"σ_y = {sig_tag} · Gộp {len(ordered_displays)} phương pháp: " + " | ".join(ordered_displays)
        png_bytes = build_comparison_figure_png(
            image_rows=image_rows,
            title=f"{t_short} ({task_id}) | {ds_label} | N={n_imgs:,} ảnh",
            subtitle=subtitle,
            cell_size=int(cell_size),
        )
        with open(png_path, "wb") as f:
            f.write(png_bytes)
        saved_pngs.append(png_path)

        # Slice summary rows for this group to embed cleanly into index.html
        tbl_html = ""
        if not comb_summary_df.empty:
            sub_s = comb_summary_df[
                (comb_summary_df["Bộ dữ liệu"].astype(str) == str(ds_label))
                & (comb_summary_df["Tác vụ"].astype(str) == str(task_id))
                & (comb_summary_df["Số ảnh"].astype(str) == str(n_imgs))
            ].copy()
            if isinstance(sig_norm, (int, float)) and "Nhiễu σ_y" in sub_s.columns:
                sig_col = pd.to_numeric(sub_s["Nhiễu σ_y"], errors="coerce")
                sub_s = sub_s[(sig_col - float(sig_norm)).abs() < 1e-5]
            if not sub_s.empty:
                keep_cols = [
                    c for c in (
                        "Phương pháp", "PSNR TB (dB)", "PSNR ±", "SSIM TB", "SSIM ±",
                        "KID (×10³)", "FID", "NFEs", "Thời gian TB (s)", "PSNR vùng mất (dB)",
                    ) if c in sub_s.columns
                ]
                if keep_cols:
                    tbl_html = sub_s[keep_cols].to_html(index=False, border=0, classes="metrics-tbl", na_rep="—")

        gallery_cards.append({
            "ds_label": ds_label,
            "ds_slug": _slug(ds_label),
            "task_id": task_id,
            "task_name": t_name,
            "sig_tag": sig_tag,
            "n_imgs": n_imgs,
            "methods": ordered_displays,
            "png_filename": png_filename,
            "tbl_html": tbl_html,
        })

    # Build clean offline HTML viewer (`COMBINED_FIGURES/index.html`)
    html_path = os.path.join(out_fig_dir, "index.html")
    ds_options = sorted(set(c["ds_label"] for c in gallery_cards))
    n_options = sorted(set(c["n_imgs"] for c in gallery_cards))

    cards_markup = []
    for c in gallery_cards:
        pills = "".join(f'<span class="pill">{_html.escape(m)}</span>' for m in c["methods"])
        cards_markup.append(
            f'<section class="card" data-ds="{_html.escape(c["ds_label"])}" data-n="{c["n_imgs"]}">'
            f'  <div class="card-head">'
            f'    <div>'
            f'      <h2>{_html.escape(c["task_name"])} <code>{_html.escape(c["task_id"])}</code></h2>'
            f'      <div class="meta">{_html.escape(c["ds_label"])} · σ<sub>y</sub> = {_html.escape(c["sig_tag"])} · N = {c["n_imgs"]:,} ảnh · {len(c["methods"])} phương pháp</div>'
            f'    </div>'
            f'    <a class="dl-btn" href="{_html.escape(c["png_filename"])}" download>⬇ Tải PNG gốc</a>'
            f'  </div>'
            f'  <div class="pills">{pills}</div>'
            f'  <div class="tbl-wrap">{c["tbl_html"]}</div>'
            f'  <a href="{_html.escape(c["png_filename"])}" target="_blank" title="Bấm để mở ảnh toàn màn hình">'
            f'    <img class="fig-img" src="{_html.escape(c["png_filename"])}" loading="lazy" alt="{_html.escape(c["png_filename"])}" />'
            f'  </a>'
            f'</section>'
        )

    ds_btns = '<button class="flt active" data-fds="ALL">Tất cả bộ dữ liệu</button>' + "".join(
        f'<button class="flt" data-fds="{_html.escape(d)}">{_html.escape(d)}</button>' for d in ds_options
    )
    n_btns = '<button class="flt-n active" data-fn="ALL">Mọi N</button>' + "".join(
        f'<button class="flt-n" data-fn="{nv}">N = {nv:,}</button>' for nv in n_options
    )

    index_html = f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>AI Diffusion Studio — Bộ Ảnh Đối Sánh Hợp Nhất ({len(gallery_cards)} tác vụ)</title>
  <style>
    :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#475569; --line:#e2e8f0; --accent:#2563eb; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }}
    header {{ background:#0f172a; color:#fff; padding:20px 28px; position:sticky; top:0; z-index:10; box-shadow:0 2px 10px rgba(0,0,0,.12); }}
    header h1 {{ margin:0 0 6px; font-size:20px; }}
    header p {{ margin:0; color:#cbd5e1; font-size:13px; }}
    .toolbar {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }}
    .flt, .flt-n {{ border:1px solid #334155; background:#1e293b; color:#e2e8f0; padding:5px 11px; border-radius:999px; cursor:pointer; font-size:12px; }}
    .flt.active, .flt-n.active {{ background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }}
    main {{ max-width:1680px; margin:20px auto; padding:0 20px 48px; display:flex; flex-direction:column; gap:22px; }}
    .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 20px; box-shadow:0 1px 3px rgba(15,23,42,.05); }}
    .card-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; }}
    .card-head h2 {{ margin:0; font-size:18px; }}
    .card-head code {{ font-size:12px; background:#f1f5f9; padding:2px 6px; border-radius:6px; color:#334155; }}
    .meta {{ color:var(--muted); font-size:13px; margin-top:4px; }}
    .dl-btn {{ text-decoration:none; background:#eff6ff; color:var(--accent); border:1px solid #bfdbfe; padding:6px 12px; border-radius:8px; font-size:13px; font-weight:600; }}
    .dl-btn:hover {{ background:#dbeafe; }}
    .pills {{ display:flex; flex-wrap:wrap; gap:6px; margin:10px 0 12px; }}
    .pill {{ font-size:11.5px; background:#f1f5f9; color:#334155; padding:3px 9px; border-radius:999px; border:1px solid var(--line); }}
    .tbl-wrap {{ overflow-x:auto; margin-bottom:14px; }}
    .metrics-tbl {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
    .metrics-tbl th, .metrics-tbl td {{ text-align:right; padding:6px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }}
    .metrics-tbl th:first-child, .metrics-tbl td:first-child {{ text-align:left; font-weight:600; }}
    .metrics-tbl thead th {{ background:#f8fafc; color:#334155; font-weight:600; }}
    .fig-img {{ width:100%; height:auto; border-radius:8px; border:1px solid var(--line); display:block; image-rendering:pixelated; }}
    .hidden {{ display:none; }}
  </style>
</head>
<body>
  <header>
    <h1>🖼️ AI Diffusion Studio — Bộ Ảnh Đối Sánh Hợp Nhất ({len(gallery_cards)} nhóm tác vụ)</h1>
    <p>Tự động ghép chung mọi lượt chạy (Chuẩn + SNIPS + DGP) lên cùng 1 hàng · Bấm vào ảnh để phóng to toàn màn hình · Bảng CSV gốc: <code>../COMBINED_BY_TASK_SUMMARY.csv</code></p>
    <div class="toolbar">{ds_btns} <span style="color:#64748b">|</span> {n_btns}</div>
  </header>
  <main>
    {''.join(cards_markup)}
  </main>
  <script>
    let curDs = 'ALL', curN = 'ALL';
    function applyFilter() {{
      document.querySelectorAll('.card').forEach(el => {{
        const okDs = curDs === 'ALL' || el.dataset.ds === curDs;
        const okN = curN === 'ALL' || el.dataset.n === curN;
        el.classList.toggle('hidden', !(okDs && okN));
      }});
    }}
    document.querySelectorAll('.flt').forEach(b => b.addEventListener('click', () => {{
      document.querySelectorAll('.flt').forEach(x => x.classList.remove('active'));
      b.classList.add('active'); curDs = b.dataset.fds; applyFilter();
    }}));
    document.querySelectorAll('.flt-n').forEach(b => b.addEventListener('click', () => {{
      document.querySelectorAll('.flt-n').forEach(x => x.classList.remove('active'));
      b.classList.add('active'); curN = b.dataset.fn; applyFilter();
    }}));
  </script>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(index_html)

    return saved_pngs, html_path


@app.function(
    volumes={"/vol": vol},
    timeout=600,
)
def merge_results(max_rows: int = 8):
    """
    Combines all `/vol/results/*` runs (including separate `fast`, `snips`, and `dgp` runs) into:
      1) `ALL_TASKS_SUMMARY.csv` & `COMBINED_BY_TASK_SUMMARY.csv` (unified metrics tables)
      2) `COMBINED_FIGURES/*.png` + `COMBINED_FIGURES/index.html` (stitched side-by-side comparison grids)
    """
    import pandas as pd

    vol.reload()
    res_root = "/vol/results"
    if not os.path.isdir(res_root):
        print("Chưa có thư mục /vol/results.")
        return

    all_csv, comb_csv = _merge_results_dir_local(res_root)
    if not all_csv:
        print("Chưa tìm thấy file task_summary.csv nào trong /vol/results.")
        return

    saved_pngs, gallery_html = _merge_combined_figures_local(res_root, max_rows=max(1, int(max_rows)))
    vol.commit()

    comb_df = pd.read_csv(comb_csv)
    print(f"✅ Đã gộp toàn bộ bảng metrics -> {all_csv}")
    print(f"✅ Bảng đối sánh hợp nhất (ghép chuẩn + SNIPS + DGP) -> {comb_csv}")
    if saved_pngs:
        print(f"✅ Đã tự động ghép {len(saved_pngs)} ảnh lưới đối sánh đầy đủ -> {os.path.dirname(saved_pngs[0])}/")
        for p in saved_pngs:
            print(f"   🖼️  {os.path.basename(p)}")
        print(f"✅ Trang xem tổng hợp toàn bộ ảnh + bảng -> {gallery_html}")
    print("\n" + comb_df.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# 5. CLOUD ORCHESTRATOR: RUN 9-TASK / DGP-7 / FULL-13 SUITES (SURVIVES --detach)
# ─────────────────────────────────────────────────────────────────────────────

SUITE_9TASKS = [
    ("sr_block", 0.05),
    ("sr_bicubic", 0.0),
    ("deblur_uni", 0.05),
    ("deblur_aniso", 0.0),
    ("deblur_gauss", 0.0),
    ("inpainting", 0.0),
    ("color", 0.0),
    ("deno", 0.75),
    ("cs", 0.0),
]

SUITE_DGP7 = [
    ("sr_block", 0.05),
    ("sr_bicubic", 0.0),
    ("deblur_uni", 0.05),
    ("deblur_aniso", 0.0),
    ("deblur_gauss", 0.0),
    ("inpainting", 0.0),
    ("color", 0.0),
]

SUITE_FULL13 = [
    ("sr_block", 0.0),
    ("sr_block", 0.05),
    ("sr_bicubic", 0.0),
    ("sr_bicubic", 0.05),
    ("deblur_uni", 0.0),
    ("deblur_uni", 0.05),
    ("deblur_aniso", 0.0),
    ("deblur_aniso", 0.05),
    ("deblur_gauss", 0.0),
    ("inpainting", 0.0),
    ("color", 0.0),
    ("deno", 0.75),
    ("cs", 0.0),
]

SUITE_DGP11 = [
    ("sr_block", 0.0),
    ("sr_block", 0.05),
    ("sr_bicubic", 0.0),
    ("sr_bicubic", 0.05),
    ("deblur_uni", 0.0),
    ("deblur_uni", 0.05),
    ("deblur_aniso", 0.0),
    ("deblur_aniso", 0.05),
    ("deblur_gauss", 0.0),
    ("inpainting", 0.0),
    ("color", 0.0),
]


@app.function(
    volumes={"/vol": vol},
    timeout=43200,  # CPU orchestrator up to 12 hours; GPU containers only bill while active
)
def run_suite(
    suite: str = "9tasks",
    dataset: str = "ffhq",
    methods: str = "fast",
    n_images: int = 1000,
    batch_size: int = 256,
    ddrm_steps: int = 20,
    snips_steps: int = 1000,
    dgp_steps: int = 300,
    dgp_d_weight: float = 0.5,
    dgp_workers: int = 0,
    max_parallel: int = 3,
    seed: int = 1234,
):
    """
    Spawns all tasks in `suite` ('9tasks', 'dgp7', 'full13', 'dgp11') across GPU containers on Modal cloud
    (capped at `max_parallel` concurrent GPUs), then merges all results into unified CSVs.
    Safe to launch with `modal run --detach modal_app.py::run_suite ...` and close your laptop!
    """
    import time as _time

    suite_map = {
        "9tasks": SUITE_9TASKS,
        "dgp7": SUITE_DGP7,
        "full13": SUITE_FULL13,
        "dgp11": SUITE_DGP11,
    }
    tasks = suite_map.get(suite.lower(), SUITE_9TASKS)
    cap = max(1, int(max_parallel))
    n_waves = (len(tasks) + cap - 1) // cap
    t_all0 = _time.perf_counter()

    print(
        f"========================================================================\n"
        f"🚀 BẮT ĐẦU SUITE `{suite}`: {len(tasks)} tác vụ · {n_waves} đợt (tối đa {cap} GPU song song)\n"
        f"   Dataset={dataset} | N={n_images} (0=toàn bộ) | Methods={methods} | Batch={batch_size}\n"
        f"   DDRM={ddrm_steps}b | SNIPS={snips_steps}m | DGP={dgp_steps}b (λ_D={dgp_d_weight})\n"
        f"========================================================================",
        flush=True,
    )

    completed: List[str] = []
    failed: List[str] = []
    done_cnt = 0

    for w_idx, start in enumerate(range(0, len(tasks), cap), start=1):
        wave = tasks[start : start + cap]
        wave_names = ", ".join([f"{t}(σ={s:g})" for t, s in wave])
        print(f"\n=== ĐỢT {w_idx}/{n_waves} ({len(wave)} GPU L4 song song): {wave_names} ===", flush=True)
        handles = []
        t_wave0 = _time.perf_counter()
        for t_id, sig in wave:
            h = run_batch.spawn(
                task=t_id,
                dataset=dataset,
                methods=methods,
                n_images=int(n_images),
                batch_size=int(batch_size),
                sigma_y=float(sig),
                ddrm_steps=int(ddrm_steps),
                snips_steps=int(snips_steps),
                dgp_steps=int(dgp_steps),
                dgp_d_weight=float(dgp_d_weight),
                dgp_workers=int(dgp_workers),
                seed=int(seed),
            )
            handles.append((t_id, sig, h))

        for t_id, sig, h in handles:
            done_cnt += 1
            try:
                out_dir = h.get()
                completed.append(out_dir)
                dt_w = _time.perf_counter() - t_wave0
                print(
                    f"  ✅ [{done_cnt}/{len(tasks)}] Hoàn tất {t_id} (σ={sig:g}) sau {dt_w / 60:.1f} phút -> {out_dir}",
                    flush=True,
                )
            except Exception as exc:
                failed.append(f"{t_id}(σ={sig:g}): {exc}")
                print(f"  ❌ [{done_cnt}/{len(tasks)}] Lỗi {t_id} (σ={sig:g}): {exc}", flush=True)

        # Merge intermediate results right after EVERY wave so partial progress is always viewable!
        merge_results.remote()

    total_min = (_time.perf_counter() - t_all0) / 60.0
    print(
        f"\n========================================================================\n"
        f"🏁 KẾT THÚC SUITE `{suite}` trong {total_min:.1f} phút | Thành công: {len(completed)}/{len(tasks)} | Lỗi: {len(failed)}\n"
        f"   Kéo toàn bộ kết quả & bảng hợp nhất COMBINED_BY_TASK_SUMMARY.csv về máy:\n"
        f"   .venv/bin/modal volume get {VOLUME_NAME} /results ./modal_results\n"
        f"========================================================================",
        flush=True,
    )
    if failed:
        print("Các tác vụ lỗi:", failed, flush=True)
    return completed
