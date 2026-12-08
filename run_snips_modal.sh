#!/usr/bin/env bash
# ==============================================================================
# run_snips_modal.sh
# Chạy RIÊNG phương pháp SNIPS (Annealed Langevin miền phổ SVD, 1.000 bước)
# đã được tối ưu tốc độ ~3–5x KHÔNG ĐỔI ĐỘ CHÍNH XÁC:
#   - BF16 Tensor Core UNet + channels_last + F.silu + SDPA FlashAttention + torch.compile
#   - Vòng lặp SNIPS branchless 100% không đồng bộ CPU-GPU (torch.where, giữ nguyên FP32)
#   - Vector hóa hoàn toàn SuperResolution.V/Vt (bỏ vòng lặp Python 15 bước)
#   - Batch size 256 tận dụng tối đa GPU L4 24GB
#
# Dùng cùng tập ảnh sắp xếp xác định và cùng SEED=1234 với `./run_all_modal.sh`
# và `./run_dgp_modal.sh` nên mọi phép đo y0 KHỚP 100% 1-đối-1 và TỰ ĐỘNG GỘP CHUNG
# vào `/vol/results/COMBINED_BY_TASK_SUMMARY.csv`!
#
# Cách dùng phổ biến:
#   1) Chạy nền toàn bộ 9 tác vụ SNIPS trên 1.000 ảnh FFHQ (3-4 GPU L4 song song, tắt máy vẫn chạy):
#        DETACH=true ./run_snips_modal.sh
#
#   2) Chạy trực tiếp xem log tiến độ 25%/50%/75% tại terminal:
#        ./run_snips_modal.sh
#
#   3) Chạy SNIPS đánh giá chéo miền trên trọn bộ 1.000 ảnh CelebA-HQ:
#        DETACH=true DATASET=celeba N_IMAGES=0 ./run_snips_modal.sh
#
#   4) Chạy SNIPS cho cả 13 cấu hình (khớp SUITE=full13):
#        DETACH=true SUITE=full13 ./run_snips_modal.sh
#
#   5) Chạy lẻ 1 tác vụ cụ thể (ví dụ chỉ sr_block với σ_y=0.05):
#        TASK=sr_block SIGMA_Y=0.05 ./run_snips_modal.sh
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
SUITE="${SUITE:-9tasks}"             # 9tasks (9 tác vụ mặc định) | full13 (13 cấu hình sạch+nhiễu)
TASK="${TASK:-}"                     # Tùy chọn: đặt tên 1 tác vụ cụ thể (vd: sr_block) để chạy lẻ
SIGMA_Y="${SIGMA_Y:--1}"             # Khi dùng TASK lẻ: -1 = giữ mặc định của tác vụ, hoặc chỉ định 0.0 / 0.05
N_IMAGES="${N_IMAGES:-1000}"         # 1000 (khớp run_all_modal.sh & run_dgp_modal.sh) | 0 = toàn bộ
BATCH_SIZE="${BATCH_SIZE:-256}"      # 256 tối ưu cho GPU L4 24GB với BF16 UNet (~4-6 GB VRAM)
SNIPS_STEPS="${SNIPS_STEPS:-1000}"   # Chuẩn bài báo DDRM Phụ lục F (1.000 bước Langevin)
SEED="${SEED:-1234}"                 # Phải trùng SEED=1234 để đo trên cùng phép đo y0!
DETACH="${DETACH:-false}"            # true = chạy song song nhiều GPU nền trên cloud Modal (tắt máy vẫn chạy)
MAX_PARALLEL="${MAX_PARALLEL:-3}"    # 3 GPU L4 song song -> 9 tác vụ xong gọn trong 3 đợt
PULL_RESULTS="${PULL_RESULTS:-true}" # true = tự gộp bảng & kéo /results về ./modal_results khi chạy trực tiếp
VOLUME_NAME="${VOLUME_NAME:-ddrm-face64-vol}"

# Trường hợp chạy lẻ 1 tác vụ cụ thể: TASK=sr_block ./run_snips_modal.sh
if [[ -n "${TASK}" ]]; then
  echo "========================================================================"
  echo "🎯 MODAL SNIPS ĐƠN TÁC VỤ: ${TASK} (sigma_y=${SIGMA_Y})"
  echo "   Dataset=${DATASET} | N_IMAGES=${N_IMAGES} | SNIPS=${SNIPS_STEPS}m | Batch=${BATCH_SIZE}"
  echo "========================================================================"
  cmd=("${MODAL_BIN}" run)
  if [[ "${DETACH}" == "true" ]]; then
    cmd+=(--detach)
  fi
  cmd+=(
    modal_app.py::run_batch
    --task "${TASK}"
    --dataset "${DATASET}"
    --methods snips
    --n-images "${N_IMAGES}"
    --batch-size "${BATCH_SIZE}"
    --sigma-y "${SIGMA_Y}"
    --snips-steps "${SNIPS_STEPS}"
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

# Trường hợp chạy nền song song toàn bộ suite SNIPS trên cloud Modal
if [[ "${DETACH}" == "true" ]]; then
  echo "========================================================================"
  echo "🚀 MODAL SNIPS-ONLY SUITE (DETACHED · TẮT MÁY VẪN CHẠY XONG HẾT)"
  echo "   Suite        : ${SUITE} | Dataset: ${DATASET} | N_IMAGES=${N_IMAGES} (0=toàn bộ)"
  echo "   Methods      : snips (CHỈ SNIPS · đã tối ưu BF16+compile+branchless)"
  echo "   SNIPS config : ${SNIPS_STEPS} bước | Batch: ${BATCH_SIZE} | Seed=${SEED}"
  echo "   Song song    : ${MAX_PARALLEL} GPU L4 cùng lúc"
  echo "   Tự động gộp  : Tự ghép vào COMBINED_BY_TASK_SUMMARY.csv sau MỖI ĐỢT!"
  echo "========================================================================"
  "${MODAL_BIN}" run --detach modal_app.py::run_suite \
    --suite "${SUITE}" \
    --dataset "${DATASET}" \
    --methods snips \
    --n-images "${N_IMAGES}" \
    --batch-size "${BATCH_SIZE}" \
    --snips-steps "${SNIPS_STEPS}" \
    --max-parallel "${MAX_PARALLEL}" \
    --seed "${SEED}"
  echo ""
  echo "✅ Đã gửi bộ chạy nền RIÊNG SNIPS lên cloud Modal (có thể đóng terminal / tắt máy)."
  echo "   Theo dõi log tiến độ 25%/50%/75% & ETA tại: https://modal.com/apps"
  echo "   Sau mỗi đợt hoàn tất, bảng hợp nhất COMBINED_BY_TASK_SUMMARY.csv tự cập nhật trên Volume."
  echo "   Kéo toàn bộ báo cáo & bảng hợp nhất về máy (CHỈ kéo /results, KHÔNG kéo /models):"
  echo "     ${MODAL_BIN} volume get ${VOLUME_NAME} /results ./modal_results"
  exit 0
fi

# Chạy trực tiếp tuần tự 9 (hoặc 13) tác vụ SNIPS và xem log chi tiết tại terminal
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
echo "🚀 MODAL SNIPS-ONLY BENCHMARK SUITE (TỐI ƯU BF16 + BRANCHLESS + COMPILE)"
echo "   Suite        : ${SUITE} (${#TASKS[@]} tác vụ)"
echo "   Dataset      : ${DATASET} (N_IMAGES=${N_IMAGES}, 0 = toàn bộ)"
echo "   SNIPS config : ${SNIPS_STEPS} bước | Batch: ${BATCH_SIZE} | Seed=${SEED}"
echo "========================================================================"

idx=0
total="${#TASKS[@]}"
for entry in "${TASKS[@]}"; do
  idx=$((idx + 1))
  task_id="${entry%%:*}"
  sigma_val="${entry##*:}"

  echo ""
  echo ">>> [${idx}/${total}] Tác vụ SNIPS: ${task_id} | sigma_y=${sigma_val} | dataset=${DATASET} | steps=${SNIPS_STEPS}"

  "${MODAL_BIN}" run modal_app.py::run_batch \
    --task "${task_id}" \
    --dataset "${DATASET}" \
    --methods snips \
    --n-images "${N_IMAGES}" \
    --batch-size "${BATCH_SIZE}" \
    --sigma-y "${sigma_val}" \
    --snips-steps "${SNIPS_STEPS}" \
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
  echo "   - Bảng đối sánh hợp nhất (ghép đủ chuẩn + SNIPS + DGP): ./modal_results/results/COMBINED_BY_TASK_SUMMARY.csv"
  echo "   - Lịch sử đầy đủ mọi lượt chạy:                         ./modal_results/results/ALL_TASKS_SUMMARY.csv"
fi
