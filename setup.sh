#!/bin/bash
# One-time setup. Run from inside this folder:  bash setup.sh
set -e
cd "$(dirname "$0")"
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements-dev.txt
mkdir -p data results
[ -d .git ] || git init -q
echo ""
echo "Setup done. Each time you open a new terminal here, run:  source venv/bin/activate"
