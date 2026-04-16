#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup.sh — One-shot environment bootstrap for llm-bench on Apple Silicon
# Usage: bash setup.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  llm-bench — Apple Silicon setup"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 1. Create and activate virtualenv
if [ ! -d ".venv" ]; then
  echo "→ Creating virtualenv..."
  python3 -m venv .venv
fi
source .venv/bin/activate
echo "→ Virtualenv active: $(which python)"

# 2. Upgrade pip
pip install --upgrade pip --quiet

# 3. Install llama-cpp-python with Metal support FIRST
# This MUST be installed with the Metal flag before other packages
echo "→ Installing llama-cpp-python with Metal (this takes ~2 min)..."
CMAKE_ARGS="-DGGML_METAL=on" \
FORCE_CMAKE=1 \
pip install "llama-cpp-python>=0.2.90" --no-cache-dir

# 4. Install remaining dependencies
echo "→ Installing remaining dependencies..."
pip install -r requirements.txt --quiet

# 5. Install dashboard deps
echo "→ Installing dashboard dependencies..."
cd dashboard
npm install --silent
cd ..

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Setup complete!"
echo ""
echo "  Activate env:    source .venv/bin/activate"
echo "  Run benchmarks:  python -m benchmarks.run_all"
echo "  Start API:       uvicorn api.main:app --reload"
echo "  Start dashboard: cd dashboard && npm run dev"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
