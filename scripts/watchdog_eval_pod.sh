#!/usr/bin/env bash
# Restart a crashed GSM8K ablation, and stop retrying if the job stalls or
# keeps dying. The pod itself is terminated by the agent, or by stopAt.
set -u

ROLE="${ROLE:-both}"
ROOT="${ROOT:-/workspace/sdar_dloop}"
RES="${RES:-/workspace/results}"
LOG="${LOG:-${RES}/watchdog_${ROLE}.log}"
STATUS="${STATUS:-${RES}/watchdog_${ROLE}.status}"
MAX_RESTARTS="${MAX_RESTARTS:-3}"
STALL_SEC="${STALL_SEC:-1200}"
MAX_SEC="${MAX_SEC:-10800}"
POLL_SEC="${POLL_SEC:-30}"

mkdir -p "${RES}"
touch "${LOG}"

write_status() {
  printf '%s\n' "$1" > "${STATUS}"
  echo "[watchdog] $1 $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "${LOG}"
}

eval_alive() {
  pgrep -f "sdar_dloop.eval|run_loop_ablations_gsm8k_a100.sh" >/dev/null 2>&1
}

log_mtime() {
  stat -c %Y "${LOG}" 2>/dev/null || stat -f %m "${LOG}"
}

start_job() {
  echo "[watchdog] starting ROLE=${ROLE} attempt=$1" | tee -a "${LOG}"
  ROLE="${ROLE}" RESUME=1 bash "${ROOT}/scripts/run_loop_ablations_gsm8k_a100.sh" >> "${LOG}" 2>&1 &
  echo $! > "${RES}/watchdog_${ROLE}.pid"
}

job_pid() {
  if [[ -f "${RES}/watchdog_${ROLE}.pid" ]]; then
    cat "${RES}/watchdog_${ROLE}.pid"
  fi
}

kill_job() {
  local pid
  pid="$(job_pid || true)"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    echo "[watchdog] killing pid ${pid}" | tee -a "${LOG}"
    kill -TERM "${pid}" 2>/dev/null || true
    sleep 5
    kill -KILL "${pid}" 2>/dev/null || true
  fi
  pkill -f "sdar_dloop.eval" 2>/dev/null || true
}

started_at="$(date +%s)"
attempt=1
write_status "RUNNING attempt=${attempt}"
start_job "${attempt}"
last_progress="$(date +%s)"
last_size="$(wc -c < "${LOG}")"

while true; do
  now="$(date +%s)"
  elapsed="$((now - started_at))"
  size="$(wc -c < "${LOG}")"
  if [[ "${size}" -gt "${last_size}" ]]; then
    last_size="${size}"
    last_progress="${now}"
  fi

  if grep -q "LOOP_ABLATIONS_GSM8K_DONE role=${ROLE}" "${LOG}"; then
    write_status "DONE"
    exit 0
  fi

  pid="$(job_pid || true)"
  alive=0
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    alive=1
  elif eval_alive; then
    alive=1
  fi

  if [[ "${elapsed}" -ge "${MAX_SEC}" ]]; then
    kill_job
    write_status "KILL max_runtime_${MAX_SEC}s"
    exit 2
  fi

  if [[ "${alive}" -eq 0 ]]; then
    if grep -q "LOOP_ABLATIONS_GSM8K_DONE role=${ROLE}" "${LOG}"; then
      write_status "DONE"
      exit 0
    fi
    if [[ "${attempt}" -ge "${MAX_RESTARTS}" ]]; then
      write_status "KILL crashed_after_${attempt}_attempts"
      exit 3
    fi
    attempt="$((attempt + 1))"
    write_status "RESTART crash attempt=${attempt}"
    start_job "${attempt}"
    last_progress="$(date +%s)"
    last_size="$(wc -c < "${LOG}")"
    sleep "${POLL_SEC}"
    continue
  fi

  stalled="$((now - last_progress))"
  if [[ "${stalled}" -ge "${STALL_SEC}" ]]; then
    echo "[watchdog] stall ${stalled}s with no log growth" | tee -a "${LOG}"
    kill_job
    if [[ "${attempt}" -ge "${MAX_RESTARTS}" ]]; then
      write_status "KILL stalled_after_${attempt}_attempts"
      exit 4
    fi
    attempt="$((attempt + 1))"
    write_status "RESTART stall attempt=${attempt}"
    start_job "${attempt}"
    last_progress="$(date +%s)"
    last_size="$(wc -c < "${LOG}")"
  fi

  sleep "${POLL_SEC}"
done
