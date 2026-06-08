#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p logs
LOG_PATH="${LOG_PATH:-logs/learning_web_gpu_demo_with_planner.log}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8081}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MAX_TURNS="${MAX_TURNS:-5}"
QUESTION_MODEL="${QUESTION_MODEL:-checkpoints/best_proactive_questioner}"
if [ ! -e "$QUESTION_MODEL" ]; then
  QUESTION_MODEL="checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008"
fi
ANSWER_MODEL="${ANSWER_MODEL:-models/Qwen2.5-72B-Instruct}"

export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

echo "[$(date -Is)] starting personalized learning Web Demo with local 72B planner" | tee "$LOG_PATH"
echo "[$(date -Is)] python command: $PYTHON_BIN" | tee -a "$LOG_PATH"
echo "[$(date -Is)] python resolved: $(command -v "$PYTHON_BIN" || true)" | tee -a "$LOG_PATH"
echo "[$(date -Is)] max clarification turns: $MAX_TURNS" | tee -a "$LOG_PATH"
echo "[$(date -Is)] question model: $QUESTION_MODEL" | tee -a "$LOG_PATH"
echo "[$(date -Is)] answer/planner model: $ANSWER_MODEL" | tee -a "$LOG_PATH"
echo "[$(date -Is)] web bind: http://${HOST}:${PORT}" | tee -a "$LOG_PATH"
echo "[$(date -Is)] tunnel from your computer: ssh -L 18081:127.0.0.1:${PORT} root@183.242.150.6 -p 32259" | tee -a "$LOG_PATH"
echo "[$(date -Is)] this script does not stop or restart keep_gpu.py" | tee -a "$LOG_PATH"

test -e "$QUESTION_MODEL"
test -e "$ANSWER_MODEL"

"$PYTHON_BIN" -m learning_web.app   --host "$HOST"   --port "$PORT"   --question-model-path "$QUESTION_MODEL"   --answer-model-path "$ANSWER_MODEL"   --torch-dtype bfloat16   --max-turns "$MAX_TURNS"   --planner-use-answer-model 2>&1 | tee -a "$LOG_PATH"
