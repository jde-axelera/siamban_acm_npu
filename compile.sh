#!/usr/bin/env bash
# Compile the 3 ONNX files to Axelera Metis NPU.
#
# Prereqs:
#   - Voyager SDK 1.6 venv activated:    source <SDK_ROOT>/venv/bin/activate
#   - Run export_onnx.py first to produce ./onnx/*.onnx
#   - A folder of calibration JPGs in   ./cal_images/   (400+ frames suffices)
#
# Output: ./compiled/{template,search_features,final_head}/compiled_model/model.json
#
# Usage:
#   ./compile.sh                         # compile all three
#   ./compile.sh template                # compile one of:  template | search_features | final_head

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONNX_DIR="${HERE}/onnx"
CAL_DIR="${HERE}/cal_images"
OUT_DIR="${HERE}/compiled"
mkdir -p "${OUT_DIR}"

if ! command -v axcompile >/dev/null 2>&1; then
  echo "ERROR: axcompile not on PATH.  Activate the Voyager SDK venv first:" >&2
  echo "       source <SDK_ROOT>/venv/bin/activate" >&2
  exit 1
fi

if [[ ! -d "${CAL_DIR}" ]] && [[ "${1:-all}" != "final_head" ]]; then
  echo "WARNING: ${CAL_DIR} not found. axcompile will fall back to random" >&2
  echo "         calibration. For deployable models you want representative" >&2
  echo "         frames from your target domain." >&2
fi

compile_template() {
  echo "=== template_encoder ==="
  axcompile \
    -i "${ONNX_DIR}/template_encoder_opset17.onnx" \
    --input-shape 1,3,127,127 \
    -o "${OUT_DIR}/template" --overwrite \
    --imageset "${CAL_DIR}" --dataset-len 400 \
    --transform "${HERE}/transform_template.py"
}

compile_search_features() {
  echo "=== search_features ==="
  axcompile \
    -i "${ONNX_DIR}/search_features_opset17.onnx" \
    --input-shape 1,3,255,255 \
    -o "${OUT_DIR}/search_features" --overwrite \
    --imageset "${CAL_DIR}" --dataset-len 400 \
    --transform "${HERE}/transform_search.py"
}

compile_final_head() {
  echo "=== final_head ==="
  # No --imageset: input is intermediate features, not images.  axcompile uses
  # internal random calibration which is correct here (the feature distribution
  # is bounded by upstream BN/ReLU).
  axcompile \
    -i "${ONNX_DIR}/final_head_grouped_opset17.onnx" \
    --input-shape 1,1536,25,25 \
    -o "${OUT_DIR}/final_head" --overwrite
}

case "${1:-all}" in
  template)         compile_template ;;
  search_features)  compile_search_features ;;
  final_head)       compile_final_head ;;
  all)
    compile_template
    compile_search_features
    compile_final_head
    ;;
  *)
    echo "Unknown target: $1   (use one of: template | search_features | final_head | all)" >&2
    exit 1
    ;;
esac

echo
echo "All compiled outputs under: ${OUT_DIR}"
ls -la "${OUT_DIR}"/*/compiled_model/model.json 2>/dev/null || true
