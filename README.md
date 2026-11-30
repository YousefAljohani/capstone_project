# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions, built with a reproducible workflow so every team member works in the same environment.

**Datasets:**

- [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (main dataset)
- [Kaggle – Fraud Detection Dataset (PaySim)](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset)

## Getting started

1. **Install the tools** (once per machine)

   | Tool | Windows | Mac |
   |---|---|---|
   | Git | [git-scm.com](https://git-scm.com/downloads) | `xcode-select --install` |
   | VS Code | [code.visualstudio.com](https://code.visualstudio.com) | [code.visualstudio.com](https://code.visualstudio.com) |
   | uv | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |

   After installing `uv`, close and reopen the terminal. You do not need to install Python: `uv` downloads the right version automatically.

2. **Set up Git** (once per machine). Use the same email as your GitHub account so your commits are linked to your profile.

   ```bash
   git config --global user.name "Your Name"
   git config --global user.email "your-github-email"
   ```

3. **Clone and set up the project**

   ```bash
   git clone https://github.com/YousefAljohani/capstone_project.git
   cd capstone_project
   bash scripts/setup.sh
   code .
   ```

   The setup script installs the libraries, the Git hooks and the notebook filter, then runs the setup tests.
   Already have the project? Run `git pull` first, then `bash scripts/setup.sh` once.

   When VS Code opens, click **Install All** for the recommended extensions, then select the interpreter: `Ctrl+Shift+P` (Mac: `Cmd+Shift+P`) → **Python: Select Interpreter** → `.venv`.

4. **Download the data**

   ```bash
   uv run python -m fraud_detection.data
   uv run python -m fraud_detection.data --dataset paysim
   ```

   Expected output:

   ```
   Rows: 284,807 | Frauds: 492 (0.173%)
   Rows: 6,362,620 | Frauds: 8,213 (0.129%)
   ```

5. **Check that everything works**

   ```bash
   uv run pytest
   ```

## Daily commands

| Command | What it does |
|---|---|
| `uv sync` | Updates libraries (run after every `git pull`) |
| `uv sync --group advanced` | Also installs the deep learning and local LLM libraries (only for notebooks `03b`, `04b` and the optional LLM) |
| `uv run pytest` | Runs the tests |
| `uv add <library>` | Adds a library to the project |
| `uv add --dev <library>` | Adds a development-only tool |
| `uv run pre-commit run --all-files` | Runs all code checks manually |
| `uv run python -m fraud_detection.pipeline` | Runs the full pipeline |
| `uv run streamlit run app/app.py` | Opens the demo app at http://localhost:8501 (run the notebooks first) |

## Project structure

```
capstone_project/
├── .github/
│   ├── workflows/ci.yml          # Runs checks and tests on every pull request
│   └── pull_request_template.md
├── .vscode/                      # Shared editor settings and extensions
├── app/
│   └── app.py                    # Streamlit demo: scoring, monitoring replay, model summary
├── configs/
│   └── config.yaml               # Project settings
├── data/
│   ├── raw/                      # Original datasets (not committed)
│   └── processed/                # Prepared data (not committed)
├── models/                       # Trained models (not committed)
├── notebooks/                    # Exploration, named NN-stage-topic.ipynb
├── reports/                      # Model Card, Executive Summary, key numbers
│   └── figures/                  # Charts for the report and the slides
├── scripts/
│   └── setup.sh                  # One-time local setup (bash scripts/setup.sh)
├── src/fraud_detection/
│   ├── config.py                 # Load settings
│   ├── data.py                   # Download, load and validate datasets
│   ├── features.py               # Split and scale data
│   ├── train.py                  # Train the model
│   ├── evaluate.py               # Compute metrics
│   ├── plots.py                  # Save charts to reports/figures
│   ├── toolkit.py                # Shared PaySim code: scoring, explanations, alert texts
│   └── pipeline.py               # Run all stages in order
├── tests/                        # Tests (uv run pytest)
├── pyproject.toml                # Dependencies and tool settings
└── uv.lock                       # Exact library versions
```

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening your first pull request.

## Team

**ATHAR (Group 7)** — AI Course Capstone Project

Samsung Innovation Campus - Immersive with MISK Skills

| Name | GitHub |
|---|---|
| Albandari Altalhi | [@AlbandariAltalhi](https://github.com/AlbandariAltalhi) |
| Aser Zahrani | [@ZahraniAser](https://github.com/ZahraniAser) |
| Razan Alrashed | [@RazanAlrashed](https://github.com/RazanAlrashed) |
| Remas Hamrun | [@Remas-pro](https://github.com/Remas-pro) |
| Wiam Alrefaei | [@Wiam1O](https://github.com/Wiam1O) |
| Yousef Aljohani | [@YousefAljohani](https://github.com/YousefAljohani) |
