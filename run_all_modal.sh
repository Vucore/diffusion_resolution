#!/usr/bin/env bash
# ==============================================================================
# run_all_modal.sh
# Chạy tự động toàn bộ các tác vụ và toàn bộ phương pháp áp dụng được trên Modal GPU.
# Kết quả (CSV từng ảnh, CSV tổng hợp, JSON, PNG, ZIP) lưu thẳng vào /vol/results/
# và tự gộp thành ALL_TASKS_SUMMARY.csv.
#
# Cách dùng phổ biến:
#   1) Chạy đủ 9 tác vụ × mọi phương pháp (gồm cả DGP, SNIPS) trên 1.000 ảnh FFHQ:
#        ./run_all_modal.sh
#
#   2) Chạy đủ 9 tác vụ trên trọn bộ 3.000 ảnh FFHQ:
#        N_IMAGES=0 ./run_all_modal.sh
#
#   3) Chạy đánh giá chéo miền trên trọn bộ CelebA-HQ (1.000 ảnh, tự bỏ DGP để không lộ đề):
#        DATASET=celeba N_IMAGES=0 ./run_all_modal.sh
#
#   4) Chạy nhanh toàn bộ 9 tác vụ (chỉ bỏ SNIPS & DGP để kiểm tra trước trong ~5-10 phút):
#        METHODS=fast ./run_all_modal.sh
#
#   5) Chạy đủ 13 cấu hình (9 tác vụ + cả không nhiễu σ=0 và có nhiễu σ=0.05 cho SR & Khử mờ):
#        SUITE=full13 ./run_all_modal.sh
#
#   6) Gửi song song chạy nền trên cloud Modal (--detach, tắt máy vẫn chạy tiếp):
#        DETACH=true ./run_all_modal.sh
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
METHODS="${METHODS:-all}"            # all | fast | danh sách ngăn cách dấu phẩy (vd: baseline,ddrm,red_sd)
N_IMAGES="${N_IMAGES:-1000}"         # 1000 (khuyến nghị) | 0 = toàn bộ (3.000 FFHQ hoặc toàn bộ CelebA-HQ)
BATCH_SIZE="${BATCH_SIZE:-128}"      # 128–256 tối ưu cho GPU L4 24GB
DDRM_STEPS="${DDRM_STEPS:-20}"
SNIPS_STEPS="${SNIPS_STEPS:-1000}"
DGP_STEPS="${DGP_STEPS:-600}"
DGP_D_WEIGHT="${DGP_D_WEIGHT:-0.5}"
SEED="${SEED:-1234}"
DETACH="${DETACH:-false}"            # true = chạy nền cloud toàn bộ qua run_suite (tắt máy vẫn chạy xong hết)
MAX_PARALLEL="${MAX_PARALLEL:-3}"    # số GPU L4 chạy song song khi DETACH=true (mặc định 3)
PULL_RESULTS="${PULL_RESULTS:-true}" # true = tự gộp bảng & kéo /results về ./modal_results khi chạy tuần tự
VOLUME_NAME="${VOLUME_NAME:-ddrm-face64-vol}"

if [[ "${DETACH}" == "true" ]]; then
  echo "========================================================================"
  echo "🚀 MODAL CLOUD SUITE (DETACHED · TẮT MÁY VẪN CHẠY XONG HẾT)"
  echo "   Suite        : ${SUITE} | Dataset: ${DATASET} | N_IMAGES=${N_IMAGES}"
  echo "   Methods      : ${METHODS} | Batch: ${BATCH_SIZE} | Max parallel GPUs: ${MAX_PARALLEL}"
  echo "   DDRM=${DDRM_STEPS} | SNIPS=${SNIPS_STEPS} | DGP=${DGP_STEPS}"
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
  echo "✅ Đã gửi bộ chạy nền lên cloud Modal (có thể đóng terminal / tắt máy)."
  echo "   Theo dõi tiến độ tại: https://modal.com/apps"
  echo "   Sau khi xong, kéo toàn bộ báo cáo + ALL_TASKS_SUMMARY.csv (KHÔNG kéo /models):"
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
echo "🚀 MODAL FULL BENCHMARK SUITE"
echo "   Suite      : ${SUITE} (${#TASKS[@]} cấu hình)"
echo "   Dataset    : ${DATASET} (N_IMAGES=${N_IMAGES}, 0 = toàn bộ)"
echo "   Methods    : ${METHODS}"
echo "   Batch size : ${BATCH_SIZE} | DDRM=${DDRM_STEPS} | SNIPS=${SNIPS_STEPS} | DGP=${DGP_STEPS}"
echo "   Detach     : ${DETACH}"
echo "========================================================================"

idx=0
total="${#TASKS[@]}"
for entry in "${TASKS[@]}"; do
  idx=$((idx + 1))
  task_id="${entry%%:*}"
  sigma_val="${entry##*:}"

  echo ""
  echo ">>> [${idx}/${total}] Tác vụ: ${task_id} | sigma_y=${sigma_val} | dataset=${DATASET} | methods=${METHODS}"

  cmd=(
    "${MODAL_BIN}" run
  )
  if [[ "${DETACH}" == "true" ]]; then
    cmd+=(--detach)
  fi
  cmd+=(
    modal_app.py::run_batch
    --task "${task_id}"
    --dataset "${DATASET}"
    --methods "${METHODS}"
    --n-images "${N_IMAGES}"
    --batch-size "${BATCH_SIZE}"
    --sigma-y "${sigma_val}"
    --ddrm-steps "${DDRM_STEPS}"
    --snips-steps "${SNIPS_STEPS}"
    --dgp-steps "${DGP_STEPS}"
    --dgp-d-weight "${DGP_D_WEIGHT}"
    --seed "${SEED}"
  )

  "${cmd[@]}"
done

if [[ "${DETACH}" == "true" ]]; then
  echo ""
  echo "✅ Đã gửi toàn bộ ${total} job chạy nền trên Modal cloud (bạn có thể tắt máy)."
  echo "   Theo dõi tiến độ tại: https://modal.com/apps"
  echo "   Sau khi toàn bộ hoàn tất, chạy 2 lệnh sau để gộp bảng & kéo kết quả về máy:"
  echo "     ${MODAL_BIN} run modal_app.py::merge_results"
  echo "     ${MODAL_BIN} volume get ${VOLUME_NAME} /results ./modal_results"
else
  echo ""
  echo ">>> Gộp toàn bộ bảng tổng hợp vào /vol/results/ALL_TASKS_SUMMARY.csv..."
  "${MODAL_BIN}" run modal_app.py::merge_results

  if [[ "${PULL_RESULTS}" == "true" ]]; then
    echo ">>> Đang tải thư mục /results (CHỈ kéo báo cáo CSV/PNG/ZIP, KHÔNG kéo /models)..."
    mkdir -p ./modal_results
    "${MODAL_BIN}" volume get "${VOLUME_NAME}" /results ./modal_results
    echo "✅ Hoàn tất! Xem bảng tổng hợp toàn bộ tác vụ tại: ./modal_results/results/ALL_TASKS_SUMMARY.csv"
  fi
fi
