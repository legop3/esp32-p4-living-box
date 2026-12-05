#!/bin/bash
set -eu
cd "$(dirname "$0")"
${PYTHON:-python3} -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install 'transformers>=4.45,<5'
