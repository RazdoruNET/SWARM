#!/usr/bin/env bash
# Build and upload ESP32-CAM firmware over Wi-Fi (ArduinoOTA / espota).
# Usage: bash tools/flash_cam_ota.sh [CAM_IP]
# Prerequisite: the CAM was flashed once over UART with the OTA-enabled build.
#
# Notes:
# - Uses the system Python for espota.py: on macOS the PlatformIO Python
#   binary may be blocked by the application firewall for incoming UDP.
# - If the local SWARM server is running, it is briefly paused (SIGSTOP) so
#   the CAM leaves SERVER_GUIDED and stops video TX, then resumed on exit.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IP="${1:-192.168.0.188}"
SECRETS="$ROOT/firmware/cam/include/swarm_secrets.h"
FRAMEWORK_DIR="$HOME/.platformio/packages/framework-arduinoespressif32"
ESPOTA="$FRAMEWORK_DIR/tools/espota.py"

if [[ ! -f "$SECRETS" ]]; then
  echo "error: $SECRETS not found (copy swarm_secrets.example.h and fill it)" >&2
  exit 1
fi
if [[ ! -f "$ESPOTA" ]]; then
  echo "error: espota.py not found: $ESPOTA" >&2
  exit 1
fi

extract_define() {
  local name="$1"
  sed -nE "s/^[[:space:]]*#define[[:space:]]+${name}[[:space:]]+\"([^\"]*)\".*/\\1/p" \
    "$SECRETS" | head -n 1
}

PASSWORD="${SWARM_OTA_PASSWORD:-}"
if [[ -z "$PASSWORD" ]]; then
  PASSWORD="$(extract_define CAM_OTA_PASSWORD || true)"
fi
if [[ -z "$PASSWORD" ]]; then
  PASSWORD="$(extract_define CAM_AUTH_KEY || true)"
fi
if [[ -z "$PASSWORD" ]]; then
  echo "error: CAM_OTA_PASSWORD/CAM_AUTH_KEY not found in $SECRETS" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x /usr/bin/python3 ]]; then
    PYTHON_BIN=/usr/bin/python3
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

echo "[ota] building firmware..."
pio run -d "$ROOT/firmware/cam" -e esp32cam >/dev/null
BIN="$ROOT/firmware/cam/.pio/build/esp32cam/firmware.bin"

SERVER_PID=""
resume_server() {
  if [[ -n "$SERVER_PID" ]]; then
    kill -CONT "$SERVER_PID" 2>/dev/null || true
    echo "[ota] SWARM server resumed (pid $SERVER_PID)"
    SERVER_PID=""
  fi
}
trap resume_server EXIT

if [[ "${SWARM_OTA_PAUSE_SERVER:-1}" != "0" ]]; then
  SERVER_PIDS="$(ps -axo pid=,args= | awk '$2 ~ /python/ && /server\.main/ {print $1}')"
  SERVER_PID="${SERVER_PIDS%%$'\n'*}"
  if [[ -n "$SERVER_PID" ]]; then
    echo "[ota] pausing SWARM server pid=$SERVER_PID to stop CAM video TX..."
    kill -STOP "$SERVER_PID"
    sleep 10
  fi
fi

echo "[ota] uploading ${BIN##*/} to $IP ..."
for attempt in 1 2 3; do
  if "$PYTHON_BIN" "$ESPOTA" --debug --progress -i "$IP" -a "$PASSWORD" -f "$BIN"; then
    exit 0
  fi
  if [[ "$attempt" -lt 3 ]]; then
    echo "[ota] upload failed (attempt $attempt/3), retrying..."
    sleep 3
  fi
done
echo "[ota] upload failed after 3 attempts" >&2
exit 1
