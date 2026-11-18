#!/usr/bin/env bash
# One-time local setup after cloning: dependencies, Git hooks and notebook filter.
# Usage (from anywhere in the project): bash scripts/setup.sh
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

echo "1/4 Installing dependencies..."
uv sync

echo "2/4 Installing pre-commit hooks..."
uv run pre-commit install

echo "3/4 Installing the notebook filter..."
uv run nbstripout --install
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info"

echo "4/4 Checking the setup..."
uv run pytest tests/test_setup.py -q

echo "Done. Next: download the data (README, step 4)."
