#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then bash setup.sh; fi
.venv/bin/python -m pip install 'datasets>=3,<6' numpy
