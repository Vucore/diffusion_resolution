#!/usr/bin/env bash
# ==============================================================================
# run_all_modal.sh
# Chạy toàn bộ 9 tác vụ (hoặc 13 cấu hình full13) với TẤT CẢ ĐỐI SÁNH CHUẨN
# (METHODS=fast mặc định — BỎ SNIPS & DGP để chạy cực nhanh ~3–8 phút/1.000 ảnh):
#   Baseline · H†y · MMSE 1 bước · DDRM (20b) · RED-SD (100v/500v)
#
# -> Để chạy RIÊNG SNIPS (1.000 bước, đã tối ưu ~3-5x) trên 9 tác vụ:
#      ./run_snips_modal.sh
# -> Để chạy RIÊNG DGP (StyleGAN2 G+D, đã tối ưu ~5-8x) trên 7 tác vụ:
#      ./run_dgp_modal.sh
#
# Cả 3 script dùng chung danh sách ảnh sắp xếp cố định và SEED=1234 nên mọi phép đo
# y0 khớp 100% 1-đối-1, và TỰ ĐỘNG GỘP CHUNG vào 1 bảng duy nhất:
#   /vol/results/COMBINED_BY_TASK_SUMMARY.csv
#
# Cách dùng phổ biến:
#   1) Chạy nền toàn bộ 9 tác vụ (tất cả trừ SNIPS & DGP) trên 1.000 ảnh FFHQ:
#        DETACH=true ./run_all_modal.sh
#
#   2) Chạy trực tiếp xem log từng chunk & từng phương pháp tại terminal:
#        ./run_all_modal.sh
#
#   3) Chạy đánh giá chéo miền trên trọn bộ 1.000 ảnh CelebA-HQ:
#        DETACH=true DATASET=celeba N_IMAGES=0 ./run_all_modal.sh
#
#   4) Chạy trọn bộ 3.000 ảnh FFHQ:
#        DETACH=true N_IMAGES=0 ./run_all_modal.sh
#
#   5) Chạy đủ 13 cấu hình (cả không nhiễu σ=0 và có nhiễu σ=0.05 cho SR & Khử mờ):
#        DETACH=true SUITE=full13 ./run_all_modal.sh
#
#   6) Muốn gộp cả SNIPS vào luôn lượt này:
#        DETACH=true METHODS=nodgp ./run_all_modal.sh
# ==============================================================================

set -euo pipefail

# Chọn binary modal (.venv ưu tiên)
if [[ -x ".venv/bin/modal" ]]; then
  MODAL_BIN=".venv/bin/modal"
else
  MODAL_BIN="modal"
fi

# Cấu hình có thể ghi đè qua biến môi trường
DATASET="${DATASET:-ffhq}"           # ffhq | celeba
SUITE="${SUITE:-9tasks}"             # 9tasks | full13
METHODS="${METHODS:-fast}"           # fast (mặc định: TẤT CẢ TRỪ SNIPS & DGP) | nodgp (có SNIPS, bỏ DGP) | all | danh sách phẩy
N_IMAGES="${N_IMAGES:-1000}"         # 1000 (khuyến nghị) | 0 = toàn bộ (3.000 FFHQ hoặc 1.000 CelebA-HQ)
BATCH_SIZE="${BATCH_SIZE:-256}"      # 256 tối ưu cho GPU L4 24GB nhờ BF16 UNet + channels_last
DDRM_STEPS="${DDRM_STEPS:-20}"
SNIPS_STEPS="${SNIPS_STEPS:-1000}"
DGP_STEPS="${DGP_STEPS:-300}"
DGP_D_WEIGHT="${DGP_D_WEIGHT:-0.5}"
SEED="${SEED:-1234}"                 # Giữ cố định 1234 để phép đo y0 khớp 100% với run_snips_modal.sh & run_dgp_modal.sh
DETACH="${DETACH:-false}"            # true = chạy song song nhiều GPU nền trên cloud Modal (tắt máy vẫn chạy)
MAX_PARALLEL="${MAX_PARALLEL:-3}"    # số GPU L4 chạy song song khi DETACH=true (mặc định 3)
PULL_RESULTS="${PULL_RESULTS:-true}" # true = tự gộp bảng & kéo /results về ./modal_results khi chạy trực tiếp
VOLUME_NAME="${VOLUME_NAME:-ddrm-face64-vol}"

if [[ "${DETACH}" == "true" ]]; then
  echo "========================================================================"
  echo "🚀 MODAL SUITE ĐỐI SÁNH CHUẨN (DETACHED · BỎ SNIPS & DGP · CỰC NHANH)"
  echo "   Suite        : ${SUITE} | Dataset: ${DATASET} | N_IMAGES=${N_IMAGES} (0=toàn bộ)"
  echo "   Methods      : ${METHODS} | Batch: ${BATCH_SIZE} | Song song: ${MAX_PARALLEL} GPU L4"
  echo "   DDRM=${DDRM_STEPS}b | RED-SD=auto (100v SR / 500v Khử mờ) | Seed=${SEED}"
  echo "   Tự động gộp  : COMBINED_BY_TASK_SUMMARY.csv sau MỖI ĐỢT (ghép chung SNIPS & DGP)"
  echo "========================================================================"
  "${MODAL_BIN}" run --detach modal_app.py::run_suite \
    --suite "${SUITE}" \
    --dataset "${DATASET}" \
    --methods "${METHODS}" \
    --n-images "${N_IMAGES}" \
    --batch-size "${BATCH_SIZE}" \
    --ddrm-steps "${DDRM_STEPS}" \
    --snips-steps "${SNIPS_STEPS}" \
    --dgp-steps "${DGP_STEPS}" \
    --dgp-d-weight "${DGP_D_WEIGHT}" \
    --max-parallel "${MAX_PARALLEL}" \
    --seed "${SEED}"
  echo ""
  echo "✅ Đã gửi bộ chạy nền (trừ SNIPS & DGP) lên cloud Modal (có thể đóng terminal / tắt máy)."
  echo "   Theo dõi tiến độ chi tiết tại: https://modal.com/apps"
  echo "   Chạy riêng SNIPS hoặc DGP song song / sau đó (cả 3 tự gộp chung vào 1 bảng):"
  echo "     DETACH=true DATASET=${DATASET} N_IMAGES=${N_IMAGES} ./run_snips_modal.sh"
  echo "     DETACH=true N_IMAGES=${N_IMAGES} ./run_dgp_modal.sh"
  echo "   Kéo toàn bộ báo cáo + COMBINED_BY_TASK_SUMMARY.csv (KHÔNG kéo /models):"
  echo "     ${MODAL_BIN} volume get ${VOLUME_NAME} /results ./modal_results"
  exit 0
fi

# Danh sách tác vụ theo dạng "task_id:sigma_y"
if [[ "${SUITE}" == "full13" ]]; then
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
    "deno:0.75"
    "cs:0.0"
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
    "deno:0.75"
    "cs:0.0"
  )
fi

echo "========================================================================"
echo "🚀 MODAL BENCHMARK SUITE (TẤT CẢ ĐỐI SÁNH CHUẨN · BỎ SNIPS & DGP)"
echo "   Suite      : ${SUITE} (${#TASKS[@]} tác vụ)"
echo "   Dataset    : ${DATASET} (N_IMAGES=${N_IMAGES}, 0 = toàn bộ)"
echo "   Methods    : ${METHODS} | Batch size: ${BATCH_SIZE} | Seed=${SEED}"
echo "========================================================================"

idx=0
total="${#TASKS[@]}"
for entry in "${TASKS[@]}"; do
  idx=$((idx + 1))
  task_id="${entry%%:*}"
  sigma_val="${entry##*:}"

  echo ""
  echo ">>> [${idx}/${total}] Tác vụ: ${task_id} | sigma_y=${sigma_val} | dataset=${DATASET} | methods=${METHODS}"

  "${MODAL_BIN}" run modal_app.py::run_batch \
    --task "${task_id}" \
    --dataset "${DATASET}" \
    --methods "${METHODS}" \
    --n-images "${N_IMAGES}" \
    --batch-size "${BATCH_SIZE}" \
    --sigma-y "${sigma_val}" \
    --ddrm-steps "${DDRM_STEPS}" \
    --snips-steps "${SNIPS_STEPS}" \
    --dgp-steps "${DGP_STEPS}" \
    --dgp-d-weight "${DGP_D_WEIGHT}" \
    --seed "${SEED}"
done

echo ""
echo ">>> Gộp toàn bộ bảng tổng hợp (tự ghép chung lượt chuẩn + SNIPS + DGP)..."
"${MODAL_BIN}" run modal_app.py::merge_results

if [[ "${PULL_RESULTS}" == "true" ]]; then
  echo ">>> Đang tải thư mục /results (CHỈ kéo báo cáo CSV/PNG/ZIP, KHÔNG kéo /models)..."
  mkdir -p ./modal_results
  "${MODAL_BIN}" volume get --force "${VOLUME_NAME}" /results ./modal_results
  echo "✅ Hoàn tất!"
  echo "   - Bảng đối sánh hợp nhất (ghép đủ chuẩn + SNIPS + DGP): ./modal_results/results/COMBINED_BY_TASK_SUMMARY.csv"
  echo "   - Lịch sử đầy đủ mọi lượt chạy:                         ./modal_results/results/ALL_TASKS_SUMMARY.csv"
fi
