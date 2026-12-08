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
from typing import Any, Dict, List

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
    volumes={"/vol": vol},
    timeout=14400,  # up to 4 hours for full multi-method 3,000-image sweeps
)
def run_batch(
    task: str = "sr_block",
    dataset: str = "ffhq",
    methods: str = "all",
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
    allow_dgp_celeba: bool = False,
    seed: int = 1234,
    preview_limit: int = 8,
):
    """
    Runs a full reproducible evaluation on GPU and commits CSV/JSON/PNG/ZIP directly to `/vol/results/`.
      - task: sr_block | sr_bicubic | deblur_uni | deblur_aniso | deblur_gauss | inpainting | color | deno | cs
      - dataset: ffhq (/vol/Test) | celeba (/vol/celeba_hq_64) | or custom directory path inside /vol
      - methods: 'all' (all valid methods for task; auto-skips DGP on celeba) | 'fast' (no SNIPS/DGP) | comma list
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

    # Parse requested methods: "all" | "fast" | explicit comma-separated list
    m_mode = methods.strip().lower()
    if m_mode == "all":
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

    # Load required checkpoints once onto GPU
    needs_diff = any(METHOD_CATALOG[m]["needs_diffusion"] for m in valid_methods)
    needs_gan = any(METHOD_CATALOG[m]["needs_gan"] for m in valid_methods)
    diff_model = load_simple_diffusion_model(config, "/vol/ckpt_708000.pth", device) if needs_diff else None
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
        orig_dir = os.path.join(stream_root, "orig")
        job_dirs = {m: os.path.join(stream_root, f"m_{m}") for m in valid_methods}
        if run_dist:
            os.makedirs(orig_dir, exist_ok=True)
            for d in job_dirs.values():
                os.makedirs(d, exist_ok=True)

        for chunk_start in range(0, n_total, eff_batch):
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

            print(f"  Chunk {chunk_start + 1}-{chunk_start + len(chunk_files)}/{n_total:,}...")
            for mid in valid_methods:
                job_seed = int(seed) + chunk_start
                if mid == "baseline":
                    mres_list = [run_baseline(m_i, config, task_params, seed=job_seed) for m_i in chunk_meas]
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
                        num_iters=eff_red_steps, lam=float(red_lambda), seed=job_seed,
                    )
                    used_ckpt = "ckpt_708000.pth"
                elif mid == "snips":
                    mres_list = run_snips_batch(
                        chunk_meas, diff_model, config, device,
                        timesteps=int(snips_steps), tau=1, c_param=float(snips_c), seed=job_seed,
                    )
                    used_ckpt = "ckpt_708000.pth"
                elif mid == "dgp":
                    mres_list = run_dgp_batch(
                        chunk_meas, gan_bundle, config, device,
                        total_nfes=int(dgp_steps), d_loss_weight=float(dgp_d_weight),
                        finetune_g=bool(dgp_finetune_g), seed=job_seed,
                    )
                    used_ckpt = "diffusion-stylegan2-celeba.pkl"
                else:
                    raise ValueError(mid)

                for loc_i, (sm, mres, re_dict) in enumerate(zip(chunk_meas, mres_list, chunk_rows)):
                    g_idx = chunk_start + loc_i
                    if run_dist:
                        _save_tensor01_png(mres.restored_01, os.path.join(job_dirs[mid], f"{g_idx:06d}.png"))

                    psnr_v = compute_psnr(mres.restored_01, sm.clean_01)
                    ssim_v = compute_ssim(mres.restored_01, sm.clean_01)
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
                        "method_display": display_map[mid],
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
                            "name": display_map[mid],
                            "pil": tensor01_to_pil(mres.restored_01),
                            "psnr": psnr_v,
                            "ssim": ssim_v,
                            "nfes": mres.nfes,
                            "runtime": mres.elapsed_sec,
                            "seed": job_seed,
                        })

            for re_dict in chunk_rows:
                if re_dict is not None:
                    image_rows.append(re_dict)

        if run_dist:
            for mid in valid_methods:
                print(f"  Computing torch-fidelity KID/FID for {display_map[mid]}...")
                dist_metrics_by_display[display_map[mid]] = compute_distribution_metrics_from_dirs(
                    orig_dir=orig_dir,
                    rest_dir=job_dirs[mid],
                    n_images=n_total,
                    use_cuda=torch.cuda.is_available(),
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
        cell_size=160,
    )
    zip_bytes = build_report_zip_bytes(per_image_df, summary_df, config_payload, comp_png, image_rows)

    sig_tag = "0" if abs(float(task_params.get("sigma_y", 0.0))) < 1e-9 else f"{float(task_params.get('sigma_y', 0.0)):g}"
    out_dir = f"/vol/results/{task}_sig{sig_tag}_{dataset}_{n_total}imgs_{ts_tag}"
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

    print("\n=== SUMMARY TABLE (Rows = Methods × Columns = Metrics) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved full report -> {out_dir} (pull locally with: modal volume get {VOLUME_NAME} /results ./modal_results)")
    return out_dir


# ─────────────────────────────────────────────────────────────────────────────
# 4. CPU HELPER: MERGE ALL COMPLETED TASK SUMMARIES INTO ONE MASTER CSV
# ─────────────────────────────────────────────────────────────────────────────

@app.function(
    volumes={"/vol": vol},
    timeout=300,
)
def merge_results():
    """Combines all `/vol/results/*/task_summary.csv` into `/vol/results/ALL_TASKS_SUMMARY.csv`."""
    import pandas as pd

    vol.reload()
    res_root = "/vol/results"
    if not os.path.isdir(res_root):
        print("No /vol/results directory found yet.")
        return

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
        df.insert(0, "Thư mục chạy", entry)
        df.insert(1, "Bộ dữ liệu", meta.get("dataset") or meta.get("dataset_label", ""))
        df.insert(2, "Tác vụ", meta.get("task_id", ""))
        df.insert(3, "Nhiễu σ_y", tp.get("sigma_y", ""))
        frames.append(df)

    if not frames:
        print("No task_summary.csv files found in /vol/results.")
        return

    merged = pd.concat(frames, ignore_index=True)
    out_csv = os.path.join(res_root, "ALL_TASKS_SUMMARY.csv")
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")
    vol.commit()
    print(f"Merged {len(frames)} runs ({len(merged)} rows) -> {out_csv}")
    print(merged.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# 5. CLOUD ORCHESTRATOR: RUN ALL 9 (OR 13) TASKS ON MODAL (SURVIVES --detach)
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


@app.function(
    volumes={"/vol": vol},
    timeout=28800,  # CPU orchestrator up to 8 hours; GPU containers only run during active tasks
)
def run_suite(
    suite: str = "9tasks",
    dataset: str = "ffhq",
    methods: str = "all",
    n_images: int = 1000,
    batch_size: int = 128,
    ddrm_steps: int = 20,
    snips_steps: int = 1000,
    dgp_steps: int = 600,
    dgp_d_weight: float = 0.5,
    max_parallel: int = 3,
    seed: int = 1234,
):
    """
    Spawns all tasks in `suite` ('9tasks' or 'full13') across GPU containers on Modal cloud
    (capped at `max_parallel` concurrent GPUs), then merges all results into ALL_TASKS_SUMMARY.csv.
    Safe to launch with `modal run --detach modal_app.py::run_suite ...` and close your laptop!
    """
    tasks = SUITE_FULL13 if suite.lower() == "full13" else SUITE_9TASKS
    cap = max(1, int(max_parallel))
    print(f"Launching cloud suite `{suite}` ({len(tasks)} runs, max_parallel={cap}, dataset={dataset}, N={n_images}, methods={methods})")

    completed: List[str] = []
    for start in range(0, len(tasks), cap):
        wave = tasks[start : start + cap]
        handles = []
        for t_id, sig in wave:
            print(f"  -> Spawning GPU job: task={t_id}, sigma_y={sig}")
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
                seed=int(seed),
            )
            handles.append((t_id, sig, h))

        for t_id, sig, h in handles:
            try:
                out_dir = h.get()
                completed.append(out_dir)
                print(f"  ✓ Finished {t_id} (sigma_y={sig}) -> {out_dir}")
            except Exception as exc:
                print(f"  ✗ Failed {t_id} (sigma_y={sig}): {exc}")

    print("\nAll GPU tasks completed! Merging into /vol/results/ALL_TASKS_SUMMARY.csv...")
    merge_results.remote()
    print(f"Done ({len(completed)} runs). Pull locally with: modal volume get {VOLUME_NAME} /results ./modal_results")
    return completed
