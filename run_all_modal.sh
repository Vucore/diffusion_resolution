#!/usr/bin/env bash
# ==============================================================================
# run_all_modal.sh
# Chạy toàn bộ 9 tác vụ (hoặc 13 cấu hình full13) với MỌI PHƯƠNG PHÁP TRỪ DGP
# (METHODS=nodgp mặc định: Baseline, H†y, MMSE 1 bước, DDRM, RED-SD, SNIPS).
#
# -> Để chạy RIÊNG DGP trên 7 tác vụ hỗ trợ và tự gộp chung bảng với lượt này,
#    hãy dùng script riêng: ./run_dgp_modal.sh
#
# Kết quả được lưu trên Modal Volume `/vol/results/` và tự động gộp thành 2 file:
#   - ALL_TASKS_SUMMARY.csv         (toàn bộ lịch sử các lượt chạy)
#   - COMBINED_BY_TASK_SUMMARY.csv  (bảng đối sánh hợp nhất: TỰ GHÉP lượt không-DGP
#                                    và lượt DGP riêng vào chung từng tác vụ!)
#
# Cách dùng phổ biến:
#   1) Chạy nền toàn bộ 9 tác vụ × mọi phương pháp trừ DGP trên 1.000 ảnh FFHQ (tắt máy vẫn chạy):
#        DETACH=true ./run_all_modal.sh
#
#   2) Chạy trực tiếp xem log từng chunk & từng phương pháp tại terminal:
#        ./run_all_modal.sh
#
#   3) Chạy trọn bộ 3.000 ảnh FFHQ (mọi phương pháp trừ DGP):
#        DETACH=true N_IMAGES=0 ./run_all_modal.sh
#
#   4) Chạy đánh giá chéo miền trên trọn bộ 1.000 ảnh CelebA-HQ:
#        DETACH=true DATASET=celeba N_IMAGES=0 ./run_all_modal.sh
#
#   5) Chạy nhanh (chỉ bỏ SNIPS & DGP để kiểm tra trước trong ~5-10 phút):
#        METHODS=fast ./run_all_modal.sh
#
#   6) Chạy đủ 13 cấu hình (cả không nhiễu σ=0 và có nhiễu σ=0.05 cho SR & Khử mờ):
#        DETACH=true SUITE=full13 ./run_all_modal.sh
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
METHODS="${METHODS:-nodgp}"          # nodgp (mặc định: TẤT CẢ TRỪ DGP) | fast (bỏ SNIPS & DGP) | all (gồm cả DGP) | danh sách phẩy
N_IMAGES="${N_IMAGES:-1000}"         # 1000 (khuyến nghị) | 0 = toàn bộ (3.000 FFHQ hoặc 1.000 CelebA-HQ)
BATCH_SIZE="${BATCH_SIZE:-128}"      # 128–256 tối ưu cho GPU L4 24GB
DDRM_STEPS="${DDRM_STEPS:-20}"
SNIPS_STEPS="${SNIPS_STEPS:-1000}"
DGP_STEPS="${DGP_STEPS:-300}"
DGP_D_WEIGHT="${DGP_D_WEIGHT:-0.5}"
SEED="${SEED:-1234}"                 # Giữ cố định 1234 để phép đo y0 khớp 100% với ./run_dgp_modal.sh
DETACH="${DETACH:-false}"            # true = chạy song song nhiều GPU nền trên cloud Modal (tắt máy vẫn chạy)
MAX_PARALLEL="${MAX_PARALLEL:-3}"    # số GPU L4 chạy song song khi DETACH=true (mặc định 3)
PULL_RESULTS="${PULL_RESULTS:-true}" # true = tự gộp bảng & kéo /results về ./modal_results khi chạy trực tiếp
VOLUME_NAME="${VOLUME_NAME:-ddrm-face64-vol}"

if [[ "${DETACH}" == "true" ]]; then
  echo "========================================================================"
  echo "🚀 MODAL SUITE KHÔNG-DGP (DETACHED · TẮT MÁY VẪN CHẠY XONG HẾT)"
  echo "   Suite        : ${SUITE} | Dataset: ${DATASET} | N_IMAGES=${N_IMAGES} (0=toàn bộ)"
  echo "   Methods      : ${METHODS} | Batch: ${BATCH_SIZE} | Song song: ${MAX_PARALLEL} GPU L4"
  echo "   DDRM=${DDRM_STEPS}b | SNIPS=${SNIPS_STEPS}m | Seed=${SEED}"
  echo "   Tự động gộp  : COMBINED_BY_TASK_SUMMARY.csv sau MỖI ĐỢT (tự ghép với lượt DGP)"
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
  echo "✅ Đã gửi bộ chạy nền (KHÔNG DGP) lên cloud Modal (có thể đóng terminal / tắt máy)."
  echo "   Theo dõi tiến độ chi tiết tại: https://modal.com/apps"
  echo "   Chạy riêng DGP song song hoặc sau đó (sẽ tự gộp vào chung bảng):"
  echo "     DETACH=true N_IMAGES=${N_IMAGES} ./run_dgp_modal.sh"
  echo "   Sau khi xong, kéo toàn bộ báo cáo + COMBINED_BY_TASK_SUMMARY.csv (KHÔNG kéo /models):"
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
echo "🚀 MODAL BENCHMARK SUITE (TẤT CẢ PHƯƠNG PHÁP TRỪ DGP)"
echo "   Suite      : ${SUITE} (${#TASKS[@]} tác vụ)"
echo "   Dataset    : ${DATASET} (N_IMAGES=${N_IMAGES}, 0 = toàn bộ)"
echo "   Methods    : ${METHODS}"
echo "   Batch size : ${BATCH_SIZE} | DDRM=${DDRM_STEPS}b | SNIPS=${SNIPS_STEPS}m | Seed=${SEED}"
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
echo ">>> Gộp toàn bộ bảng tổng hợp (tự ghép lượt không-DGP + lượt DGP nếu có)..."
"${MODAL_BIN}" run modal_app.py::merge_results

if [[ "${PULL_RESULTS}" == "true" ]]; then
  echo ">>> Đang tải thư mục /results (CHỈ kéo báo cáo CSV/PNG/ZIP, KHÔNG kéo /models)..."
  mkdir -p ./modal_results
  "${MODAL_BIN}" volume get "${VOLUME_NAME}" /results ./modal_results
  echo "✅ Hoàn tất!"
  echo "   - Bảng đối sánh hợp nhất (ghép chung không-DGP + DGP): ./modal_results/results/COMBINED_BY_TASK_SUMMARY.csv"
  echo "   - Lịch sử đầy đủ mọi lượt chạy:                      ./modal_results/results/ALL_TASKS_SUMMARY.csv"
fi
