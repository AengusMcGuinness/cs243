#!/usr/bin/env bash
# Retry once per minute; finish after one allocation and its success email.
set -u
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." || exit 1
launcher_python="${PRISM_LAUNCHER_PYTHON:-$HOME/.local/share/prism-launcher/venv/bin/python}"
launcher_config="${PRISM_LAUNCHER_CONFIG:-$HOME/.config/prism-launcher/config.json}"
launcher_module="${PRISM_LAUNCHER_MODULE:-benchmarks.prism.acquire}"
if [[ "${1:-}" == "--check" || "${1:-}" == "--once" ]]; then
    if [[ "$1" == "--check" ]]; then
        exec "$launcher_python" -m "$launcher_module" --config "$launcher_config" --check
    fi
    exec "$launcher_python" -m "$launcher_module" --config "$launcher_config"
fi
while true; do
    launcher_started=$SECONDS
    "$launcher_python" -m "$launcher_module" --config "$launcher_config"
    launcher_rc=$?
    case "$launcher_rc" in
        0) exit 0 ;;
        75)
            # Aim for one pass per minute, without overlapping slow API calls.
            launcher_delay=$((60 - (SECONDS - launcher_started)))
            (( launcher_delay > 0 )) || launcher_delay=1
            sleep "$launcher_delay"
            ;;
        *) exit "$launcher_rc" ;;
    esac
done
