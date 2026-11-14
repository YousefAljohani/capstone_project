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
   git add .
   git commit -m "Add amount analysis"
   ```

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
| `files were modified by this hook` | The check fixed the file. Run `git add .` and `git commit` again. |
| `don't commit to branch ... Failed` | You are on `main`. Create a branch with `git checkout -b feature/...`; your changes move with you. |
| `check for added large files ... Failed` | You tried to commit a large file, usually data. Unstage it with `git reset <file>`. |
| `detect private key ... Failed` | A key or secret is in your files. Remove it before committing. |

## Notebooks

- Copy `notebooks/00-template-load-data.ipynb` and name it `number-name-topic.ipynb`, for example `01-sara-eda.ipynb`.
- Do not edit a teammate's notebook. Work on your own copy.
- Outputs are removed automatically on commit.
- Before switching branches, click **Clear All Outputs** and save; otherwise Git will refuse to switch.
- Move reusable code to `src/fraud_detection/` and add a test for it in `tests/`.

## Dependencies

```bash
uv add pandas          # a library the code needs
uv add --dev seaborn   # a development-only tool
```

Always commit `pyproject.toml` and `uv.lock` together. Do not use `pip install`: it installs the library only on your machine, and the code will fail for everyone else.

## What not to commit

- Data (`data/`) or trained models (`models/`).
- Keys, passwords or tokens (`.env`, `kaggle.json`, ...).
- Paths from your own machine, such as `C:/Users/...`. Use the paths in `configs/config.yaml`.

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
