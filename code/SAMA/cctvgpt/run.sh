#!/usr/bin/env bash
set -euo pipefail
CCTV_INTERFACE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$CCTV_INTERFACE_DIR/../../.envs/cctvgpt/bin/python" "$CCTV_INTERFACE_DIR/../scripts/sdp/start_local_services.py" "$@"
