#!/usr/bin/env bash
# Build report.pdf (ICML 2025 style files are copied into this folder).
set -euo pipefail
cd "$(dirname "$0")"
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
