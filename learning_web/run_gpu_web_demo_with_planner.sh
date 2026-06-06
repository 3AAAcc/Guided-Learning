#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p logs
LOG_PATH="${LOG_PATH:-logs/learning_web_gpu_demo_with_planner.log}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8081}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
AUTO_BOOTSTRAP_QWEN36="${AUTO_BOOTSTRAP_QWEN36:-1}"
QWEN36_VENV="${QWEN36_VENV:-learning_web/.qwen36_text_torch26_venv}"
WHEEL_DIR="${WHEEL_DIR:-learning_web/wheels-qwen36}"
MAX_TURNS="${MAX_TURNS:-5}"
QUESTION_MODEL="${QUESTION_MODEL:-checkpoints/best_proactive_questioner}"
if [ ! -e "$QUESTION_MODEL" ]; then
  QUESTION_MODEL="checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008"
fi
ANSWER_MODEL="${ANSWER_MODEL:-models/Qwen3.6-35B-A3B}"

export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export ANSWER_MODEL_PATH="$ANSWER_MODEL"
export QWEN36_HIDE_TORCHVISION="${QWEN36_HIDE_TORCHVISION:-1}"
export QWEN36_PATCH_TORCH_FLOAT8="${QWEN36_PATCH_TORCH_FLOAT8:-1}"

echo "[$(date -Is)] starting personalized learning Web Demo with local Qwen planner" | tee "$LOG_PATH"
echo "[$(date -Is)] python command: $PYTHON_BIN" | tee -a "$LOG_PATH"
echo "[$(date -Is)] python resolved: $(command -v "$PYTHON_BIN" || true)" | tee -a "$LOG_PATH"
echo "[$(date -Is)] auto bootstrap Qwen3.6 env: $AUTO_BOOTSTRAP_QWEN36" | tee -a "$LOG_PATH"
echo "[$(date -Is)] Qwen3.6 venv: $QWEN36_VENV" | tee -a "$LOG_PATH"
echo "[$(date -Is)] Qwen3.6 wheel dir: $WHEEL_DIR" | tee -a "$LOG_PATH"
echo "[$(date -Is)] max clarification turns: $MAX_TURNS" | tee -a "$LOG_PATH"
echo "[$(date -Is)] hide incompatible torchvision: $QWEN36_HIDE_TORCHVISION" | tee -a "$LOG_PATH"
echo "[$(date -Is)] patch torch float8 for Transformers: $QWEN36_PATCH_TORCH_FLOAT8" | tee -a "$LOG_PATH"
echo "[$(date -Is)] question model: $QUESTION_MODEL" | tee -a "$LOG_PATH"
echo "[$(date -Is)] answer/planner model: $ANSWER_MODEL" | tee -a "$LOG_PATH"
echo "[$(date -Is)] web bind: http://${HOST}:${PORT}" | tee -a "$LOG_PATH"
echo "[$(date -Is)] tunnel from your computer: ssh -L 18081:127.0.0.1:${PORT} root@183.242.150.6 -p 32259" | tee -a "$LOG_PATH"
echo "[$(date -Is)] this script does not stop or restart keep_gpu.py" | tee -a "$LOG_PATH"

test -e "$QUESTION_MODEL"
test -e "$ANSWER_MODEL"

run_preflight() {
  local python_bin="$1"
  "$python_bin" - <<'PY'
import json
import os
import sys
from pathlib import Path

from learning_web.qwen36_runtime import prepare_qwen36_text_runtime
prepare_qwen36_text_runtime()

print(f"sys.executable: {sys.executable}")
try:
    import torch
except Exception as exc:
    print(f"torch import: FAIL {type(exc).__name__}: {exc}")
    sys.exit(2)
print(f"torch.__version__: {torch.__version__}")
print(f"torch.cuda.is_available: {torch.cuda.is_available()}")
try:
    import transformers
except Exception as exc:
    print(f"transformers import: FAIL {type(exc).__name__}: {exc}")
    sys.exit(2)
print(f"transformers.__version__: {transformers.__version__}")
print(f"transformers.__file__: {transformers.__file__}")

try:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
except Exception as exc:
    print(f"CONFIG_MAPPING import: FAIL {type(exc).__name__}: {exc}")
    sys.exit(2)
qwen36_supported = "qwen3_5_moe" in CONFIG_MAPPING
print(f"qwen3_5_moe supported: {qwen36_supported}")

try:
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: F401
except Exception as exc:
    print(f"AutoModelForImageTextToText import: FAIL {type(exc).__name__}: {exc}")
    sys.exit(2)
print("AutoModelForImageTextToText import: OK")
print("AutoTokenizer import: OK")

model_path = Path(os.environ.get("ANSWER_MODEL_PATH", ""))
config_path = model_path / "config.json"
try:
    model_type = json.loads(config_path.read_text(encoding="utf-8")).get("model_type", "")
except Exception as exc:
    print(f"answer model config read: FAIL {type(exc).__name__}: {exc}")
    sys.exit(2)
print(f"answer model_type: {model_type}")
if model_type == "qwen3_5_moe" and not qwen36_supported:
    print("ERROR: this Python environment cannot load Qwen3.6-35B-A3B because Transformers lacks qwen3_5_moe support.")
    sys.exit(2)
PY
}

bootstrap_qwen36_venv() {
  if [ ! -d "$WHEEL_DIR" ]; then
    echo "ERROR: missing offline wheel directory: $WHEEL_DIR"
    return 2
  fi
  echo "[$(date -Is)] creating/reusing Qwen3.6 Web Demo venv: $QWEN36_VENV"
  if [ ! -x "$QWEN36_VENV/bin/python" ]; then
    "$PYTHON_BIN" -m venv --system-site-packages "$QWEN36_VENV"
  fi
  local venv_python="$QWEN36_VENV/bin/python"
  if run_preflight "$venv_python" >/dev/null 2>&1; then
    echo "[$(date -Is)] Qwen3.6 venv already passes preflight; skipping package install"
    return 0
  fi
  echo "[$(date -Is)] installing missing Qwen3.6 Python packages from local wheelhouse"
  "$venv_python" -m pip install --no-index --find-links "$WHEEL_DIR"     transformers huggingface-hub tokenizers safetensors regex accelerate psutil     pyyaml packaging filelock tqdm numpy
  echo "[$(date -Is)] using system torch with isolated Qwen3.6 Transformers wheels inside the venv"
}

APP_PYTHON="$PYTHON_BIN"
echo "[$(date -Is)] preflight: checking Python and Transformers runtime before loading models" | tee -a "$LOG_PATH"
if run_preflight "$APP_PYTHON" 2>&1 | tee -a "$LOG_PATH"; then
  echo "[$(date -Is)] preflight passed for: $APP_PYTHON" | tee -a "$LOG_PATH"
else
  echo "[$(date -Is)] preflight failed for: $APP_PYTHON" | tee -a "$LOG_PATH"
  if [ "$AUTO_BOOTSTRAP_QWEN36" != "1" ]; then
    echo "[$(date -Is)] AUTO_BOOTSTRAP_QWEN36 is disabled; set PYTHON_BIN to a compatible interpreter or enable bootstrap." | tee -a "$LOG_PATH"
    exit 2
  fi
  bootstrap_qwen36_venv 2>&1 | tee -a "$LOG_PATH"
  APP_PYTHON="$QWEN36_VENV/bin/python"
  echo "[$(date -Is)] preflight: checking bootstrapped Qwen3.6 venv" | tee -a "$LOG_PATH"
  run_preflight "$APP_PYTHON" 2>&1 | tee -a "$LOG_PATH"
  echo "[$(date -Is)] preflight passed for bootstrapped env: $APP_PYTHON" | tee -a "$LOG_PATH"
fi

"$APP_PYTHON" -m learning_web.qwen36_runtime_runner   --host "$HOST"   --port "$PORT"   --question-model-path "$QUESTION_MODEL"   --answer-model-path "$ANSWER_MODEL"   --torch-dtype bfloat16   --max-turns "$MAX_TURNS"   --planner-use-answer-model 2>&1 | tee -a "$LOG_PATH"
