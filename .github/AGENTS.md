# AGENTS.md — .github/

CI/CD workflows and repo automation.

## Workflows (source of truth)
- `intel-ci.yml` — Intel CI: builds and tests the conda packages of `conda-recipe` and the wheels, for the platforms and Python versions the recipe and `pyproject.toml` declare (`ci/matrix.py`); see `ci/README.md`; its `Agent guidance` job (`ci/guidance.py`) fails a pull request that adds a broken claim to a changed guidance file
- `build-with-clang.yml` — clang compatibility checks
- `build_pip.yml` — editable pip build pipeline
- `build-with-standard-clang.yml` — standard clang compatibility checks
- `pre-commit.yml` — lint/format checks
- `openssf-scorecard.yml` — security scanning
- `agent-guidance.yml` — checks the commands, paths and names in every agent instruction file (the `AGENTS.md` files and `copilot-instructions.md` today), and in the docs the manifest `.github/dokimi/repo.yaml` lists to scan as well, against the tree with dokimi; a failed claim, including a backticked name that no tracked file has or a claim that resolved before the change and no longer does, fails the job (on a pull request, only a failed claim that the pull request brings), and an unresolved one only goes to the job summary; a name that is not in the tree, such as a gitignored or external one, goes in `.github/dokimi/scan.toml` with a reason, unless it belongs to a dependency `pyproject.toml` declares; it is not a required check

## Policy
- Treat workflow YAML as canonical for platform/Python matrices, except `intel-ci.yml`, whose conda matrix is `conda-recipe/conda_build_config.yaml` and whose wheel matrix is the Python classifiers in `pyproject.toml`.
- Avoid doc claims about CI coverage unless present in workflow config.
- Dependabot (`dependabot.yml`) skips dokimi: bump the `uses:` SHA in `agent-guidance.yml` by hand.
