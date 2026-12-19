#!/usr/bin/env bash
# Build the complete SWARM unit firmware: ESP32-CAM (vision/bridge) + FC (flight).
# Usage: bash tools/build_unit_firmware.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "[unit] building CAM firmware (ESP32-CAM)..."
(cd "$ROOT/firmware/cam" && pio run)

echo "[unit] building FC firmware (ESP32-WROOM-DA)..."
(cd "$ROOT/firmware/fc" && pio run)

echo "[unit] done:"
echo "  CAM: $ROOT/firmware/cam/.pio/build/esp32cam/firmware.bin"
echo "  FC:  $ROOT/firmware/fc/.pio/build/esp32fc/firmware.bin"
