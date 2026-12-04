# Bank Transaction Fraud Detection System

A system that scores bank transactions for fraud, raises an alert above a decision threshold and gives the analyst a short explanation for each flagged transaction. Built with a reproducible workflow so every team member works in the same environment.

**Datasets:**

- [Kaggle – Fraud Detection Dataset (PaySim)](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset) (used by the API and demo)
- [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (real-data benchmark)

## System diagram

![System diagram](docs/system_diagram.png)

The dashboard and the replay script send a transaction to `POST /predict`. The API sends it to NVIDIA's hosted Kumo Tabular model together with 5,000 labeled PaySim rows, raises an alert if the score is at least 0.892, and explains flagged transactions (LLM, with a template fallback). Details: [docs/api_input_scope.md](docs/api_input_scope.md).

## Run the demo

You need the PaySim data (step 4 below) and an NVIDIA API key: copy `.env.example` to `.env` and fill in `NVIDIA_API_KEY`. Run each command in its own terminal:

```bash
uv run uvicorn fraud_detection.api:app --port 8000
uv run streamlit run app.py
uv run python scripts/replay_demo.py
```

The dashboard opens at http://localhost:8501 and the API docs are at http://localhost:8000/docs. For the demo, open the **Live Replay** page in the dashboard and press **Start Replay**; the script does the same in the terminal. The replay sends 10 PaySim transactions (3 of them fraud) and compares each decision with the real label. The first request is slower because the API loads the context rows.

With Docker (the data and the key are not inside the image, so pass both in):

```bash
docker build -t athar-fraud .
docker run --env-file .env -v "${PWD}/data:/app/data" -p 8000:8000 -p 8501:8501 athar-fraud
```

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
| `uv run pytest` | Runs the tests |
| `uv add <library>` | Adds a library to the project |
| `uv add --dev <library>` | Adds a development-only tool |
| `uv run pre-commit run --all-files` | Runs all code checks manually |
| `uv run python -m fraud_detection.pipeline` | Runs the full pipeline |

## Project structure

```
capstone_project/
├── .github/
│   ├── workflows/ci.yml          # Runs checks and tests on every pull request
│   └── pull_request_template.md
├── .vscode/                      # Shared editor settings and extensions
├── configs/
│   └── config.yaml               # Project settings
├── app.py                        # Streamlit dashboard
├── Dockerfile                    # Runs the API and dashboard
├── docs/                         # API scope and system diagram
├── data/
│   ├── raw/                      # Original datasets (not committed)
│   └── processed/                # Prepared data (not committed)
├── models/                       # Trained models (not committed)
├── notebooks/                    # Exploration, named NN-stage-topic.ipynb
├── reports/figures/              # Saved charts and results
├── scripts/
│   ├── replay_demo.py            # Replay transactions for the demo
│   └── setup.sh                  # One-time local setup (bash scripts/setup.sh)
├── src/fraud_detection/
│   ├── config.py                 # Load settings
│   ├── api.py                    # FastAPI service (POST /predict)
│   ├── nvidia_api.py             # Call hosted Kumo Tabular, apply the threshold
│   ├── explain.py                # Explain flagged transactions
│   ├── data.py                   # Download, load and validate datasets
│   ├── features.py               # Split and scale data
│   ├── train.py                  # Train the model
│   ├── evaluate.py               # Compute metrics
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
| Wiam Alrefaei | [@Wiam1O](https://github.com/Wiam1O) |
| Yousef Aljohani | [@YousefAljohani](https://github.com/YousefAljohani) |
