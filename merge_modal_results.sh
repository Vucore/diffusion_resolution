#!/usr/bin/env bash
# ==============================================================================
# merge_modal_results.sh
# Script tổng hợp TẤT CẢ kết quả (cả BẢNG CSV lẫn ẢNH LƯỚI SO SÁNH) từ các lượt
# chạy tách rời (run_all_modal.sh + run_snips_modal.sh + run_dgp_modal.sh) và tải
# toàn bộ về máy tính để chèn thẳng vào báo cáo!
#
# Có thể chạy BẤT CỨ LÚC NÀO (kể cả khi SNIPS / DGP mới chạy xong một phần) và
# chạy lại sau cùng khi mọi job hoàn tất để đồng bộ đủ 100% các cột đối sánh.
#
# Kết quả tải về tại `./modal_results/results/`:
#   1) COMBINED_BY_TASK_SUMMARY.csv          -> 1 file CSV bảng số liệu duy nhất
#   2) COMBINED_FIGURES/*.png                -> Mỗi tác vụ 1 ảnh PNG ghép ĐỦ mọi đối sánh
#                                               (Ảnh gốc | y | Baseline | H†y | MMSE | DDRM | RED-SD | DGP | SNIPS)
#   3) COMBINED_FIGURES/index.html           -> Trang web offline mở bằng trình duyệt xem toàn bộ ảnh + bảng
#
# Cách dùng:
#   1) Gộp trên Modal Cloud + tải toàn bộ /results (gồm CSV + ảnh tổng hợp + từng folder):
#        ./merge_modal_results.sh
#
#   2) Chỉ tải gọn bộ báo cáo cuối (CSV tổng + toàn bộ ảnh PNG tổng hợp + index.html, siêu nhanh ~2 giây):
#        SUMMARY_ONLY=true ./merge_modal_results.sh
#
#   3) Xuất ảnh lưới gọn 4 khuôn mặt/hình để vừa khít trang A4 báo cáo:
#        MAX_ROWS=4 ./merge_modal_results.sh
#
#   4) Gộp & mở luôn trang xem ảnh trên trình duyệt:
#        OPEN_GALLERY=true ./merge_modal_results.sh
#
#   5) Gộp cục bộ (offline) trên thư mục ./modal_results/results đã tải sẵn trước đó:
#        LOCAL_ONLY=true ./merge_modal_results.sh
# ==============================================================================

set -euo pipefail

if [[ -x ".venv/bin/modal" ]]; then
  MODAL_BIN=".venv/bin/modal"
  PYTHON_BIN=".venv/bin/python"
else
  MODAL_BIN="modal"
  PYTHON_BIN="python3"
fi

VOLUME_NAME="${VOLUME_NAME:-ddrm-face64-vol}"
OUT_DIR="${OUT_DIR:-./modal_results}"
MAX_ROWS="${MAX_ROWS:-8}"             # Số ảnh mẫu theo chiều dọc trong mỗi PNG ghép (8 mặc định | 4 gọn cho báo cáo)
SUMMARY_ONLY="${SUMMARY_ONLY:-false}" # true = chỉ kéo CSV tổng + COMBINED_FIGURES/ (nhanh ~2 giây)
LOCAL_ONLY="${LOCAL_ONLY:-false}"     # true = gộp offline trên dữ liệu đã kéo về OUT_DIR/results
OPEN_GALLERY="${OPEN_GALLERY:-false}" # true = tự mở COMBINED_FIGURES/index.html sau khi xong

if [[ "${LOCAL_ONLY}" == "true" ]]; then
  RES_LOCAL="${OUT_DIR}/results"
  echo "========================================================================"
  echo "🧩 GỘP OFFLINE CSV + ẢNH SO SÁNH TẠI: ${RES_LOCAL}"
  echo "========================================================================"
  "${PYTHON_BIN}" -c "
import sys
import modal_app
res = sys.argv[1]
max_r = int(sys.argv[2])
all_csv, comb_csv = modal_app._merge_results_dir_local(res)
pngs, html_p = modal_app._merge_combined_figures_local(res, max_rows=max_r)
print('✅ CSV tổng hợp:', comb_csv)
print(f'✅ Đã ghép {len(pngs)} ảnh PNG so sánh -> {res}/COMBINED_FIGURES/')
for p in pngs:
    print('   🖼️ ', p)
print('✅ Trang xem tổng hợp:', html_p)
" "${RES_LOCAL}" "${MAX_ROWS}"
else
  echo "========================================================================"
  echo "🧩 GỘP ĐỒNG BỘ CSV + ẢNH SO SÁNH TRÊN MODAL CLOUD (MAX_ROWS=${MAX_ROWS})"
  echo "========================================================================"
  "${MODAL_BIN}" run modal_app.py::merge_results --max-rows "${MAX_ROWS}"

  echo ""
  mkdir -p "${OUT_DIR}/results"
  if [[ "${SUMMARY_ONLY}" == "true" ]]; then
    echo ">>> Đang tải nhanh bộ báo cáo tổng hợp (CSV + COMBINED_FIGURES/, KHÔNG kéo /models)..."
    "${MODAL_BIN}" volume get --force "${VOLUME_NAME}" /results/COMBINED_BY_TASK_SUMMARY.csv "${OUT_DIR}/results/COMBINED_BY_TASK_SUMMARY.csv"
    "${MODAL_BIN}" volume get --force "${VOLUME_NAME}" /results/ALL_TASKS_SUMMARY.csv "${OUT_DIR}/results/ALL_TASKS_SUMMARY.csv"
    "${MODAL_BIN}" volume get --force "${VOLUME_NAME}" /results/COMBINED_FIGURES "${OUT_DIR}/results"
  else
    echo ">>> Đang tải toàn bộ /results (CHỈ kéo báo cáo & ảnh PNG, KHÔNG kéo /models)..."
    "${MODAL_BIN}" volume get --force "${VOLUME_NAME}" /results "${OUT_DIR}"
  fi
fi

GALLERY_FILE="${OUT_DIR}/results/COMBINED_FIGURES/index.html"
echo ""
echo "========================================================================"
echo "✅ HOÀN TẤT TỔNG HỢP & TẢI VỀ MÁY!"
echo "   📊 Bảng metrics hợp nhất : ${OUT_DIR}/results/COMBINED_BY_TASK_SUMMARY.csv"
echo "   🖼️  Thư mục ảnh PNG ghép  : ${OUT_DIR}/results/COMBINED_FIGURES/"
echo "   🌐 Trang xem toàn bộ ảnh  : ${GALLERY_FILE}"
echo "========================================================================"

if [[ "${OPEN_GALLERY}" == "true" && -f "${GALLERY_FILE}" ]]; then
  if command -v open >/dev/null 2>&1; then
    open "${GALLERY_FILE}"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "${GALLERY_FILE}"
  fi
fi
