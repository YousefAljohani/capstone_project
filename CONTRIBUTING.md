# Contributing Guide

This guide explains how the team works together on this repository.

## Core rule

All changes reach `main` through a pull request. Never commit or push directly to `main`.

## Workflow

1. **Update your local `main`**

   ```bash
   git checkout main
   git pull
   uv sync
   ```

2. **Create a branch for your task**

   ```bash
   git checkout -b feature/short-description
   ```

3. **Commit your work** in small, meaningful steps

   ```bash
   git status
   git add <file>
   git commit -m "Add amount analysis"
   ```

   Add files by name instead of `git add .`, so only the changes you intend are committed.

4. **Push the branch**

   ```bash
   git push -u origin feature/short-description
   ```

5. **Open a pull request** on GitHub. Describe what changed, why, and how to test it.

6. **Wait for review.** CI must pass and at least one teammate must approve.

7. **Merge** using **Squash and merge**, then delete the branch.

8. **Clean up locally**

   ```bash
   git checkout main
   git pull
   git branch -D feature/short-description
   ```

## Branch names

| Prefix | Use for | Example |
|---|---|---|
| `feature/` | New work | `feature/amount-eda` |
| `fix/` | Bug fixes | `fix/data-validation` |
| `exp/` | Model experiments | `exp/random-forest` |
| `test/` | Tests | `test/model` |
| `docs/` | Documentation | `docs/update-readme` |

## Commit messages

Write short messages in English, starting with a verb.

| Good | Avoid |
|---|---|
| `Add SMOTE experiment` | `update` |
| `Fix stratified split` | `final v2` |
| `Add EDA for transaction amounts` | `asdf` |

## Pre-commit checks

Checks run automatically before every commit. If a commit is blocked:

| Message | What to do |
|---|---|
| `files were modified by this hook` | The check fixed the file. Run `git add <file>` and `git commit` again. |
| `fixed mixed line endings` | Line endings were converted to LF (common on Windows). Run `git add <file>` and `git commit` again. |
| `don't commit to branch ... Failed` | You are on `main`. Create a branch with `git checkout -b feature/...`; your changes move with you. |
| `check for added large files ... Failed` | You tried to commit a large file, usually data. Unstage it with `git reset <file>`. |
| `detect private key ... Failed` | A key or secret is in your files. Remove it before committing. |

## Notebooks

Use notebooks to explore. Move final code to `src/fraud_detection/`.

### Naming

Format: `NN-stage-topic.ipynb`

| Stage | Number | Example |
|-------|--------|---------|
| Template | 00 | `00-template-creditcard.ipynb`, `00-template-paysim.ipynb` |
| EDA | 01 | `01-eda-amount-time.ipynb` |
| Features | 02 | `02-features-scaling.ipynb` |
| Training | 03 | `03-train-baseline.ipynb` |
| Evaluation | 04 | `04-evaluate-threshold.ipynb` |
| Monitoring | 05 | `05-monitor-drift.ipynb` |
| GenAI | 06 | `06-genai-explanations.ipynb` |
| Report | 07 | `07-report-model-card.ipynb` |

Notebooks run in number order. When one stage has several notebooks that run in a set order, add a letter after the number: `03a-train-creditcard.ipynb`, `03b-train-creditcard-advanced.ipynb`, ...

### Rules

1. Copy the template for your dataset to start a new notebook.
2. Pick a topic no one else is using.
3. Do not edit someone else's notebook.
4. Clear all outputs before switching branches.
5. Move reusable code to `src/fraud_detection/` and add tests.

## Dependencies

```bash
uv add pandas          # a library the code needs
uv add --dev seaborn   # a development-only tool
uv add --group advanced torch   # a heavy library only some notebooks need
```

The `advanced` group is optional. Install it with `uv sync --group advanced`; a plain `uv sync` removes it again.

Always commit `pyproject.toml` and `uv.lock` together. Do not use `pip install`: it installs the library only on your machine, and the code will fail for everyone else.

## What not to commit

- Data (`data/`) or trained models (`models/`).
- Keys, passwords or tokens (`.env`, `kaggle.json`, ...).
- Paths from your own machine, such as `C:/Users/...`. Use the paths in `configs/config.yaml`.
- Generated results in `reports/`. Only the documents and charts listed in `.gitignore` are committed; to share a new chart, add its name to that list in the same pull request. Charts are named after the notebook that makes them (`save_figure(..., prefix="03c")` → `03c-ps-main-model-choice.png`).

`.gitignore` and the pre-commit checks block most of these automatically.

## What not to do

- Do not use `git push --force` on `main` or on a branch someone else is working on.
- Do not merge a pull request while CI is failing.

## Resolving merge conflicts

```bash
git checkout main
git pull
git checkout your-branch
git merge main
```

VS Code highlights the conflicting files. Choose the correct changes, then:

```bash
git add .
git commit
git push
```

If you are unsure how to resolve a conflict, ask the author of the other change.
