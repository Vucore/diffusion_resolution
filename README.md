# ✨ AI Diffusion Studio — Khôi phục ảnh (DDRM) & Sinh ảnh (DDIM / DDPM)

## Thông tin học phần & Nhóm thực hiện

- **Tên học phần:** Hệ thống thông minh
- **Lớp học phần:** `22Nh15`
- **Tên đề tài:** Phục hồi ảnh suy giảm không cần huấn luyện lại mô hình dựa trên mô hình khuếch tán khử nhiễu
- **Bài báo gốc:** *Denoising Diffusion Restoration Models (DDRM)* — Bahjat Kawar, Michael Elad, Stefano Ermon, Jiaming Song (NeurIPS 2022)

### Danh sách thành viên nhóm

| STT | Họ và tên | MSSV | GitHub |
| :---: | :--- | :---: | :--- |
| 1 | Nguyễn Hữu Minh Vũ | `102220049` | [@Vucore](https://github.com/Vucore) |
| 2 | Hồ Nguyễn Thế Vinh | `102220046` | [@hovinh0412](https://github.com/hovinh0412) |

---

Ứng dụng web tương tác (**Streamlit + PyTorch**) và hệ thống đánh giá quy mô lớn trên **Modal Cloud GPU (NVIDIA L4)** cho bài toán khôi phục ảnh tuyến tính không cần huấn luyện lại (**DDRM**) và so sánh **7 phương pháp** trên **9 tác vụ** ở độ phân giải khuôn mặt $64 \times 64$, kèm tab đối chiếu sinh ảnh **DDIM vs DDPM**.

---

## 1. Dữ liệu sử dụng (Datasets)

| Tập dữ liệu | Vai trò | Số lượng & Kích thước | Vị trí / Nguồn |
| :--- | :--- | :--- | :--- |
| **FFHQ (Train)** | Huấn luyện mô hình khuếch tán `ckpt_708000.pth` | **57.000 ảnh** · $64 \times 64$ *(chia 57k train / 3k test)* | Kaggle: [`mihailchirobocea/ffhq-64-train-50k`](https://www.kaggle.com/datasets/mihailchirobocea/ffhq-64-train-50k) |
| **FFHQ (`Test/`)** | Đánh giá **trong miền (In-domain)** cho cả 7 phương pháp (gồm cả DGP) | **3.000 ảnh** · $64 \times 64$ *(tách từ cùng bộ Kaggle)* | Local: `Test/` · Modal: `/vol/Test/` |
| **CelebA-HQ (`validation`)** | Đánh giá **chéo miền (Cross-domain)** cho nhóm Diffusion *(bỏ DGP để tránh lộ dữ liệu train CelebA)* | **1.000 ảnh** · $64 \times 64$ *(tải tự động từ split `validation` 2.000 ảnh)* | Modal: `/vol/celeba_hq_64/` ([`mattymchen/celeba-hq`](https://huggingface.co/datasets/mattymchen/celeba-hq)) |
| **Ảnh hư tổn mẫu** | Demo nhanh khôi phục trực tiếp trên Web UI | 90 ảnh (9 lỗi × 10 ảnh) | Local: `Test_Degraded/` *(tạo bằng `generate_degraded_dataset.py`)* |

> **Nguyên tắc so sánh công bằng:** Mọi lượt chạy trên Modal đều sắp xếp ảnh cố định theo tên file (`sorted(...)[:N]`) và dùng chung `SEED=1234` (`measurement_seed = 1234 + idx`) nên tất cả các phương pháp (kể cả khi chạy tách script) đều đánh giá trên **cùng ảnh gốc $x$ và cùng phép đo $y_0$ đến từng pixel**.

---

## 2. Checkpoints & Cấu hình mô hình

| Tệp / Mô hình | Vai trò & Kiến trúc | Dung lượng | Cách chuẩn bị |
| :--- | :--- | :---: | :--- |
| **`ckpt_708000.pth`** | Mạng UNet khuếch tán vô điều kiện cho **DDRM, RED-SD, SNIPS, MMSE 1 bước, DDIM/DDPM**.<br>Cấu hình: [`ddrm/configs/custom.yml`](ddrm/configs/custom.yml) (`ch=128`, `ch_mult=[1,2,2,2,4]`, `attn=[16]`, $T=1000$, $\beta \in [10^{-4}, 0.02]$) | ~1.26 GB | [Tải từ Google Drive](https://drive.google.com/file/d/1gq9pUu9SShxSr-htUHHx86MBz4fV8Tu1/view?usp=sharing) rồi đặt tại thư mục gốc `diffusion_resolution/ckpt_708000.pth` *(không đẩy lên Git)* |
| **`diffusion-stylegan2-celeba.pkl`** | Mạng GAN tiền huấn luyện **StyleGAN2 ($G_{\text{ema}} + D$)** $64 \times 64$ cho phương pháp **DGP** (từ [`zhendongw/diffusion-gan`](https://huggingface.co/zhendongw/diffusion-gan)) | ~319 MB | **Chỉ tải & chạy tự động trên Modal Cloud** (`/vol/models/`) thông qua `modal_app.py::setup_assets` *(khuyến nghị không tải `.pkl` về máy cá nhân)* |
| **Inception-v3 (`torch-fidelity`)** | Tính chỉ số phân bố **KID ($\times 10^3$)** và **FID** (khi $N \ge 20$) | ~95 MB | Tự động tải & cache tại `/vol/cache/torch/` |

---

## 3. 9 Tác vụ & 7 Phương pháp đối sánh

### 7 phương pháp
| Phương pháp | Mã (`method_id`) | NFEs mặc định | Mô tả ngắn |
| :--- | :--- | :---: | :--- |
| **Đối chứng cơ bản** | `baseline` | 0 | Phóng Bicubic (SR), ảnh mờ/nhiễu/xám đầu vào, nội suy điều hòa (Vá ảnh), $H^\dagger y$ (CS) |
| **Nghịch đảo giả $H^\dagger y$** | `h_pinv` | 0 | Giải đại số Moore–Penrose $V\Sigma^\dagger U^T y$ (Phụ lục D.5 — áp dụng cho 3 tác vụ Khử mờ) |
| **MMSE 1 bước** | `mmse_1step` | 1 | Khớp đúng mốc nhiễu $t^*$ và gọi UNet 1 lần (Hình 15 — áp dụng cho Khử nhiễu) |
| **DDRM** | `ddrm` | **20** | Suy luận biến phân trên miền phổ SVD của toán tử $H$ (áp dụng đủ 9 tác vụ) |
| **RED-SD** | `red_sd` | 100 (SR) / 500 (Khử mờ) | Plug-and-Play hạ dốc đứng trên kênh độ sáng $Y$ (SR & 3 tác vụ Khử mờ) |
| **SNIPS** | `snips` | **1000** | Lấy mẫu Annealed Langevin trên miền phổ SVD (áp dụng đủ 9 tác vụ) |
| **DGP** | `dgp` | 300 / 600 | Tối ưu mã ẩn $W^+$ + tinh chỉnh dần $G_{\text{ema}}$ với loss đặc trưng $D$ (7 tác vụ, trừ `deno` & `cs`) |

### 9 tác vụ (`SUITE=9tasks`)
| Mã tác vụ | Tên tác vụ | Nhiễu $\sigma_y$ mặc định | Phương pháp áp dụng |
| :--- | :--- | :---: | :--- |
| `sr_block` | Siêu phân giải trung bình khối $\times 4$ | `0.05` | `baseline`, `ddrm`, `red_sd`, `snips`, `dgp` |
| `sr_bicubic` | Siêu phân giải kernel Bicubic $\times 4$ | `0.0` | `baseline`, `ddrm`, `red_sd`, `snips`, `dgp` |
| `deblur_uni` | Khử mờ đều $9 \times 9$ | `0.05` | `baseline`, `h_pinv`, `ddrm`, `red_sd`, `snips`, `dgp` |
| `deblur_aniso` | Khử mờ Gaussian bất đẳng hướng $9 \times 9$ | `0.0` | `baseline`, `h_pinv`, `ddrm`, `red_sd`, `snips`, `dgp` |
| `deblur_gauss` | Khử mờ Gaussian đẳng hướng $5 \times 5$ | `0.0` | `baseline`, `h_pinv`, `ddrm`, `red_sd`, `snips`, `dgp` |
| `inpainting` | Vá ảnh mất ngẫu nhiên 50% pixel | `0.0` | `baseline`, `ddrm`, `snips`, `dgp` |
| `color` | Tô màu ảnh xám | `0.0` | `baseline`, `ddrm`, `snips`, `dgp` |
| `deno` | Khử nhiễu Gaussian ($H = I$) | `0.75` | `baseline`, `mmse_1step`, `ddrm`, `snips` |
| `cs` | Phép đo nén Walsh–Hadamard (giữ 50%) | `0.0` | `baseline` ($H^\dagger y$), `ddrm`, `snips` |

- **Chỉ số đánh giá:** `PSNR (dB)`, `SSIM` (Wang 2004), `KID (×10³)`, `FID`, `NFEs`, `Thời gian TB (s)`, `s/it`, và riêng `inpainting` có thêm `PSNR / MSE vùng mất`.

---

## 4. Cài đặt & Chạy giao diện Web trên máy cá nhân (Local)

Yêu cầu: **Python 3.10 – 3.11**, RAM tối thiểu 8 GB (hỗ trợ tự động `cuda` / `mps` / `cpu`).

```bash
# 1. Clone repo & tạo môi trường ảo
git clone https://github.com/Vucore/diffusion_resolution.git
cd diffusion_resolution
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện
pip install --upgrade pip
pip install -r requirements.txt

# 3. Đặt file ckpt_708000.pth vào thư mục gốc dự án rồi khởi chạy Web UI
streamlit run app.py
```

Mở trình duyệt tại **http://localhost:8501**:
- **Tab 1 — Phục hồi ảnh (DDRM):** lưới 9 tác vụ cấu hình trực tiếp, chạy đối sánh nhiều phương pháp trên cùng phép đo $y_0$, bảng ma trận `Phương pháp × Metrics`, thanh trượt Before/After và tải báo cáo `ZIP/CSV/PNG`.
- **Tab 2 — Sinh ảnh (DDIM & DDPM):** so sánh song song DDIM (~20 bước) vs DDPM (1.000 bước) trên cùng Seed với thanh trượt xem từng bước.
- **Tab 3 — Hướng dẫn & Công thức:** tóm tắt phương pháp và công thức các chỉ số đánh giá.

---

## 5. Chạy quy mô lớn & Triển khai trên Modal Cloud GPU (NVIDIA L4)

### Bước 1: Cài Modal & nạp tài nguyên (chỉ làm 1 lần)
```bash
pip install modal
.venv/bin/modal setup

# Tạo Volume bền vững và tải checkpoint + 3.000 ảnh FFHQ Test/ lên cloud
.venv/bin/modal volume create ddrm-face64-vol
.venv/bin/modal volume put ddrm-face64-vol ckpt_708000.pth /ckpt_708000.pth
.venv/bin/modal volume put ddrm-face64-vol Test /Test

# Tự động tải StyleGAN2 (.pkl), 1.000 ảnh CelebA-HQ 64x64 và cache Inception-v3 ngay trên cloud
.venv/bin/modal run modal_app.py::setup_assets --n-celeba 1000
# (Nếu gặp HTTP 429 từ Hugging Face, thêm: --hf-token hf_...)
```

### Bước 2: (Tùy chọn) Triển khai Web UI chạy trên GPU Modal
```bash
.venv/bin/modal deploy modal_app.py
```

### Bước 3: Chạy thực nghiệm bằng 3 script tách biệt (tự gộp chung vào 1 bảng)
Hệ thống đã tối ưu tốc độ không giảm độ chính xác cho cả nhóm **Diffusion** (`BF16` UNet + `channels_last` + SDPA + `torch.compile` + SNIPS branchless + RED-SD 1 kênh) và **DGP** (batch Giai đoạn 1 + 4 luồng CUDA song song + Fused CUDA Adam + toán tử `H` rút gọn).

**Bộ FFHQ — 1.000 ảnh** *(đổi `N_IMAGES=0` nếu muốn chạy trọn bộ 3.000 ảnh)*:
```bash
# (1) Tất cả đối sánh chuẩn trừ SNIPS & DGP (Baseline, H†y, MMSE, DDRM, RED-SD · 9 tác vụ):
DETACH=true N_IMAGES=1000 ./run_all_modal.sh

# (2) Riêng SNIPS 1.000 bước (9 tác vụ):
DETACH=true N_IMAGES=1000 ./run_snips_modal.sh

# (3) Riêng DGP 300 bước (7 tác vụ hỗ trợ; có thể đổi DGP_STEPS=600):
DETACH=true N_IMAGES=1000 ./run_dgp_modal.sh
```

**Bộ CelebA-HQ chéo miền — 1.000 ảnh** *(chỉ chạy nhóm Diffusion, không chạy DGP)*:
```bash
DETACH=true DATASET=celeba N_IMAGES=1000 ./run_all_modal.sh
DETACH=true DATASET=celeba N_IMAGES=1000 ./run_snips_modal.sh
```

**Các biến tùy chỉnh hay dùng:**
- `DETACH=false` *(mặc định)*: xem log trực tiếp tại terminal; `DETACH=true`: chạy nền trên cloud (tắt máy vẫn chạy).
- `N_IMAGES=1000` *(mặc định)* hoặc `N_IMAGES=0` (chạy toàn bộ thư mục).
- `SUITE=9tasks` *(mặc định)* | `full13` (đủ sạch + nhiễu) | `dgp7` | `dgp11`.
- `MAX_PARALLEL=2` (hạ số GPU song song nếu tài khoản Modal báo `Limit hit`).
- `TASK=sr_block SIGMA_Y=0.05 ./run_snips_modal.sh` (chạy lẻ 1 tác vụ cụ thể cho SNIPS hoặc DGP).

### Bước 4: Gộp bảng CSV + ghép ảnh so sánh & tải về máy
> ⚠️ **Lưu ý bảo mật:** Luôn chỉ kéo thư mục `/results`, **không** kéo `/models` (chứa file `.pkl`).

```bash
# Kiểm tra / dừng app trên Modal khi cần
.venv/bin/modal app list
.venv/bin/modal app stop <app-id>

# Gộp TẤT CẢ bảng CSV + tự động ghép ảnh PNG từ 3 lượt (chuẩn + SNIPS + DGP) & kéo về ./modal_results:
./merge_modal_results.sh

# Hoặc chỉ tải siêu nhanh bộ báo cáo cuối (~2 giây) & mở thẳng trang xem ảnh trong trình duyệt:
SUMMARY_ONLY=true OPEN_GALLERY=true ./merge_modal_results.sh
```

Kết quả tải về tại `./modal_results/results/`:
- `COMBINED_BY_TASK_SUMMARY.csv` — **1 bảng CSV duy nhất** ghép đủ mọi phương pháp (`chuẩn + SNIPS + DGP`) theo từng `(Bộ dữ liệu, Tác vụ, Nhiễu σ_y, Số ảnh)`.
- `COMBINED_FIGURES/*.png` — **mỗi tác vụ 1 ảnh PNG duy nhất** ghép sẵn mọi cột đối sánh trên cùng 1 hàng (phóng chuẩn `192×192`, dùng `MAX_ROWS=4` nếu muốn bản gọn 4 hàng cho báo cáo).
- `COMBINED_FIGURES/index.html` — trang xem offline tổng hợp toàn bộ ảnh + bảng metrics (bấm đúp để mở trên trình duyệt).
- `ALL_TASKS_SUMMARY.csv` — lịch sử đầy đủ mọi lượt chạy.

---

## 6. Cấu trúc thư mục

```text
diffusion_resolution/
├── app.py                        # Điểm khởi chạy Web UI Streamlit
├── modal_app.py                  # Triển khai Modal GPU (setup_assets, web_ui, run_batch, run_suite, merge_results)
├── run_all_modal.sh              # Chạy 9 tác vụ × các đối sánh chuẩn (trừ SNIPS & DGP)
├── run_snips_modal.sh            # Chạy riêng SNIPS (9 tác vụ, đã tối ưu)
├── run_dgp_modal.sh              # Chạy riêng DGP StyleGAN2 (7 tác vụ, đã tối ưu)
├── merge_modal_results.sh        # Gộp CSV + tự động ghép ảnh PNG từ 3 lượt & tải về ./modal_results
├── requirements.txt              # Danh sách thư viện Python
├── generate_degraded_dataset.py  # Script tạo 90 ảnh hư tổn mẫu Test_Degraded/
├── ckpt_708000.pth               # Checkpoint UNet 64x64 (tự tải, nằm trong .gitignore)
├── ddrm/
│   ├── streamlit_app.py          # Giao diện chính 3 Tab (DDRM / DDIM-DDPM / Hướng dẫn)
│   ├── ddrm_tab.py               # Tab 1: lưới 9 tác vụ, cấu hình đối sánh & báo cáo
│   ├── experiment_spec.py        # Danh mục 9 tác vụ, 7 phương pháp, bảng tham chiếu paper
│   ├── experiment_methods.py     # Cài đặt tối ưu cho DDRM, RED-SD, SNIPS, DGP, MMSE, H†y, Baseline
│   ├── h_visualizer.py           # Tạo bảng tổng hợp CSV, ảnh lưới PNG, gói ZIP & trực quan toán tử H
│   ├── configs/custom.yml        # Cấu hình UNet 64x64
│   ├── functions/                # Toán tử SVD (svd_replacement.py) & bộ lấy mẫu (denoising.py)
│   └── models/diffusion.py       # Kiến trúc UNet (F.silu + SDPA)
├── ddim-custom/                  # Mã nguồn huấn luyện & lấy mẫu DDIM/DDPM CLI
├── Test/                         # 3.000 ảnh kiểm thử FFHQ 64x64
├── Test_Degraded/                # 90 ảnh hư tổn mẫu
└── paper/                        # Các bài báo gốc tham khảo
```

---

## 7. Tài liệu tham khảo

- **DDPM:** Ho et al. (2020), *Denoising Diffusion Probabilistic Models*
- **DDIM:** Song et al. (2021), *Denoising Diffusion Implicit Models*
- **DDRM:** Kawar et al. (2022), *Denoising Diffusion Restoration Models*
- **SNIPS:** Kawar et al. (2021), *SNIPS: Solving Noisy Inverse Problems Stochastically*
- **RED:** Romano et al. (2017), *The Little Engine that Could: Regularization by Denoising*
- **DGP:** Pan et al. (2020), *Exploiting Deep Generative Prior for Versatile Image Restoration and Manipulation*
