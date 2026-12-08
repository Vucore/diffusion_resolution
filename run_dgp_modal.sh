#!/usr/bin/env bash
# ==============================================================================
# run_dgp_modal.sh
# Chạy RIÊNG phương pháp DGP (Diffusion-StyleGAN2 64x64: G_ema + D) trên CHỈ
# 7 tác vụ mà DGP hỗ trợ (tự bỏ `deno` và `cs` để không lãng phí GPU).
#
# Dùng cùng tập ảnh sắp xếp xác định và cùng SEED=1234 với `./run_all_modal.sh`
# nên mọi ảnh gốc x và phép đo suy biến y0 KHỚP 100% 1-đối-1.
# Sau khi xong mỗi đợt (hoặc hết vòng lặp), kết quả DGP TỰ ĐỘNG GỘP CHUNG với
# các lượt không-DGP vào file `/vol/results/COMBINED_BY_TASK_SUMMARY.csv`!
#
# Cách dùng phổ biến:
#   1) Chạy nền toàn bộ 7 tác vụ DGP trên 1.000 ảnh FFHQ (4 GPU L4 song song = 2 đợt, tắt máy vẫn chạy):
#        DETACH=true ./run_dgp_modal.sh
#
#   2) Chạy trực tiếp xem log chi tiết từng ảnh & ETA tại terminal (mặc định 300 bước DGP):
#        ./run_dgp_modal.sh
#
#   3) Chạy DGP kỹ hơn với 600 bước (chậm gấp ~2 lần so với 300 bước):
#        DETACH=true DGP_STEPS=600 ./run_dgp_modal.sh
#
#   4) Chạy DGP cho cả 11 cấu hình sạch + có nhiễu (khớp SUITE=full13):
#        DETACH=true SUITE=dgp11 ./run_dgp_modal.sh
#
#   5) Chạy riêng 1 tác vụ cụ thể (ví dụ chỉ sr_block với σ_y=0.05):
#        TASK=sr_block SIGMA_Y=0.05 ./run_dgp_modal.sh
# ==============================================================================

set -euo pipefail

# Chọn binary modal (.venv ưu tiên)
if [[ -x ".venv/bin/modal" ]]; then
  MODAL_BIN=".venv/bin/modal"
else
  MODAL_BIN="modal"
fi

# Cấu hình có thể ghi đè qua biến môi trường
DATASET="${DATASET:-ffhq}"           # Khuyến nghị luôn là ffhq (StyleGAN2 .pkl train trên CelebA -> tránh lộ đề)
SUITE="${SUITE:-dgp7}"               # dgp7 (7 tác vụ mặc định) | dgp11 (11 cấu hình sạch+nhiễu)
TASK="${TASK:-}"                     # Tùy chọn: đặt tên 1 tác vụ cụ thể (vd: sr_block) để chạy lẻ
SIGMA_Y="${SIGMA_Y:--1}"             # Khi dùng TASK lẻ: -1 = giữ mặc định của tác vụ, hoặc chỉ định 0.0 / 0.05
N_IMAGES="${N_IMAGES:-1000}"         # 1000 (khớp run_all_modal.sh) | 0 = toàn bộ 3.000 ảnh FFHQ
BATCH_SIZE="${BATCH_SIZE:-64}"       # Chia chunk 64 ảnh để in tiến độ + PSNR/SSIM từng 64 ảnh (log con mỗi 16 ảnh)
DGP_STEPS="${DGP_STEPS:-300}"        # 300 bước (nhanh ~6-8x nhờ Stage1 batch + 4 CUDA streams + fused Adam) | 600 / 1500
DGP_D_WEIGHT="${DGP_D_WEIGHT:-0.5}"  # Trọng số mất mát đặc trưng Discriminator λ_D
DGP_WORKERS="${DGP_WORKERS:-0}"      # 0 = tự động (4 luồng CUDA song song trên GPU L4 24GB) | đặt 1..6 tùy ý
SEED="${SEED:-1234}"                 # Phải trùng SEED với ./run_all_modal.sh để đo trên cùng phép đo y0!
DETACH="${DETACH:-false}"            # true = chạy song song nhiều GPU nền trên cloud Modal (tắt máy vẫn chạy)
MAX_PARALLEL="${MAX_PARALLEL:-4}"    # 4 GPU L4 song song -> 7 tác vụ xong gọn trong 2 đợt
PULL_RESULTS="${PULL_RESULTS:-true}" # true = tự gộp bảng & kéo /results về ./modal_results khi chạy trực tiếp
VOLUME_NAME="${VOLUME_NAME:-ddrm-face64-vol}"

if [[ "${DATASET}" == "celeba" ]]; then
  echo "⚠️  CẢNH BÁO: diffusion-stylegan2-celeba.pkl được huấn luyện trên CelebA."
  echo "   Đánh giá DGP trên DATASET=celeba có nguy cơ lộ dữ liệu huấn luyện (khuyến nghị DATASET=ffhq)."
fi

# Trường hợp chạy lẻ 1 tác vụ cụ thể: TASK=sr_block ./run_dgp_modal.sh
if [[ -n "${TASK}" ]]; then
  echo "========================================================================"
  echo "🎯 MODAL DGP ĐƠN TÁC VỤ: ${TASK} (sigma_y=${SIGMA_Y})"
  echo "   Dataset=${DATASET} | N_IMAGES=${N_IMAGES} | DGP=${DGP_STEPS}b (λ_D=${DGP_D_WEIGHT}) | Chunk=${BATCH_SIZE}"
  echo "========================================================================"
  cmd=("${MODAL_BIN}" run)
  if [[ "${DETACH}" == "true" ]]; then
    cmd+=(--detach)
  fi
  cmd+=(
    modal_app.py::run_batch
    --task "${TASK}"
    --dataset "${DATASET}"
    --methods dgp
    --n-images "${N_IMAGES}"
    --batch-size "${BATCH_SIZE}"
    --sigma-y "${SIGMA_Y}"
    --dgp-steps "${DGP_STEPS}"
    --dgp-d-weight "${DGP_D_WEIGHT}"
    --dgp-workers "${DGP_WORKERS}"
    --seed "${SEED}"
  )
  "${cmd[@]}"
  if [[ "${DETACH}" != "true" ]]; then
    "${MODAL_BIN}" run modal_app.py::merge_results
    if [[ "${PULL_RESULTS}" == "true" ]]; then
      mkdir -p ./modal_results
      "${MODAL_BIN}" volume get --force "${VOLUME_NAME}" /results ./modal_results
      echo "✅ Đã gộp vào ./modal_results/results/COMBINED_BY_TASK_SUMMARY.csv"
    fi
  fi
  exit 0
fi

# Trường hợp chạy nền song song toàn bộ suite DGP (7 hoặc 11 tác vụ) trên cloud Modal
if [[ "${DETACH}" == "true" ]]; then
  echo "========================================================================"
  echo "🚀 MODAL DGP-ONLY SUITE (DETACHED · TẮT MÁY VẪN CHẠY XONG HẾT)"
  echo "   Suite        : ${SUITE} | Dataset: ${DATASET} | N_IMAGES=${N_IMAGES} (0=toàn bộ)"
  echo "   Methods      : dgp (CHỈ DGP · bỏ qua deno & cs)"
  echo "   DGP config   : ${DGP_STEPS} bước (λ_D=${DGP_D_WEIGHT}, workers=${DGP_WORKERS}/auto) | Chunk log: ${BATCH_SIZE} ảnh | Seed=${SEED}"
  echo "   Song song    : ${MAX_PARALLEL} GPU L4 cùng lúc"
  echo "   Tự động gộp  : Tự ghép vào COMBINED_BY_TASK_SUMMARY.csv sau MỖI ĐỢT!"
  echo "========================================================================"
  "${MODAL_BIN}" run --detach modal_app.py::run_suite \
    --suite "${SUITE}" \
    --dataset "${DATASET}" \
    --methods dgp \
    --n-images "${N_IMAGES}" \
    --batch-size "${BATCH_SIZE}" \
    --dgp-steps "${DGP_STEPS}" \
    --dgp-d-weight "${DGP_D_WEIGHT}" \
    --dgp-workers "${DGP_WORKERS}" \
    --max-parallel "${MAX_PARALLEL}" \
    --seed "${SEED}"
  echo ""
  echo "✅ Đã gửi bộ chạy nền RIÊNG DGP lên cloud Modal (có thể đóng terminal / tắt máy)."
  echo "   Theo dõi log từng ảnh & ETA tại: https://modal.com/apps"
  echo "   Sau mỗi đợt hoàn tất, bảng hợp nhất COMBINED_BY_TASK_SUMMARY.csv tự cập nhật trên Volume."
  echo "   Kéo toàn bộ báo cáo & bảng hợp nhất về máy (CHỈ kéo /results, KHÔNG kéo /models):"
  echo "     ${MODAL_BIN} volume get ${VOLUME_NAME} /results ./modal_results"
  exit 0
fi

# Chạy trực tiếp tuần tự 7 (hoặc 11) tác vụ DGP và xem log chi tiết tại terminal
if [[ "${SUITE}" == "dgp11" ]]; then
  TASKS=(
    "sr_block:0.0"
    "sr_block:0.05"
    "sr_bicubic:0.0"
    "sr_bicubic:0.05"
    "deblur_uni:0.0"
    "deblur_uni:0.05"
    "deblur_aniso:0.0"
    "deblur_aniso:0.05"
    "deblur_gauss:0.0"
    "inpainting:0.0"
    "color:0.0"
  )
else
  TASKS=(
    "sr_block:0.05"
    "sr_bicubic:0.0"
    "deblur_uni:0.05"
    "deblur_aniso:0.0"
    "deblur_gauss:0.0"
    "inpainting:0.0"
    "color:0.0"
  )
fi

echo "========================================================================"
echo "🚀 MODAL DGP-ONLY BENCHMARK SUITE (CHỈ 7 TÁC VỤ HỖ TRỢ DGP)"
echo "   Suite      : ${SUITE} (${#TASKS[@]} tác vụ · bỏ qua deno & cs)"
echo "   Dataset    : ${DATASET} (N_IMAGES=${N_IMAGES}, 0 = toàn bộ)"
echo "   DGP config : ${DGP_STEPS} bước (λ_D=${DGP_D_WEIGHT}, workers=${DGP_WORKERS}/auto) | Chunk log: ${BATCH_SIZE} ảnh | Seed=${SEED}"
echo "========================================================================"

idx=0
total="${#TASKS[@]}"
for entry in "${TASKS[@]}"; do
  idx=$((idx + 1))
  task_id="${entry%%:*}"
  sigma_val="${entry##*:}"

  echo ""
  echo ">>> [${idx}/${total}] Tác vụ DGP: ${task_id} | sigma_y=${sigma_val} | dataset=${DATASET} | steps=${DGP_STEPS}"

  "${MODAL_BIN}" run modal_app.py::run_batch \
    --task "${task_id}" \
    --dataset "${DATASET}" \
    --methods dgp \
    --n-images "${N_IMAGES}" \
    --batch-size "${BATCH_SIZE}" \
    --sigma-y "${sigma_val}" \
    --dgp-steps "${DGP_STEPS}" \
    --dgp-d-weight "${DGP_D_WEIGHT}" \
    --dgp-workers "${DGP_WORKERS}" \
    --seed "${SEED}"

  echo ">>> [${idx}/${total}] Tự động cập nhật bảng hợp nhất COMBINED_BY_TASK_SUMMARY.csv..."
  "${MODAL_BIN}" run modal_app.py::merge_results
done

if [[ "${PULL_RESULTS}" == "true" ]]; then
  echo ""
  echo ">>> Đang tải thư mục /results (CHỈ kéo báo cáo CSV/PNG/ZIP, KHÔNG kéo /models)..."
  mkdir -p ./modal_results
  "${MODAL_BIN}" volume get --force "${VOLUME_NAME}" /results ./modal_results
  echo "✅ Hoàn tất!"
  echo "   - Bảng đối sánh hợp nhất (ghép chung không-DGP + DGP): ./modal_results/results/COMBINED_BY_TASK_SUMMARY.csv"
  echo "   - Lịch sử đầy đủ mọi lượt chạy:                      ./modal_results/results/ALL_TASKS_SUMMARY.csv"
fi
