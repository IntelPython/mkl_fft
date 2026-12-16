# AGENTS.md — .github/

CI/CD workflows and repo automation.

## Workflows (source of truth)
- `intel-ci.yml` — Intel CI: builds and tests the conda packages of `conda-recipe` and the wheels, for the platforms and Python versions the recipe and `pyproject.toml` declare (`ci/matrix.py`); see `ci/README.md`; its `Agent guidance` job (`ci/guidance.py`) fails a pull request that adds a broken claim to a changed guidance file
- `build-with-clang.yml` — clang compatibility checks
- `build_pip.yml` — editable pip build pipeline
- `build-with-standard-clang.yml` — standard clang compatibility checks
- `pre-commit.yml` — lint/format checks
- `openssf-scorecard.yml` — security scanning
- `agent-guidance.yml` — calls the reusable repo-eval workflow of intel/dokimi: `repo scan` checks every claim in the agent instruction files that the manifest `.github/dokimi/repo.yaml` matches (every `AGENTS.md` and `copilot-instructions.md` today, and the CLAUDE.md, GEMINI.md, skill and rule files of the other agents once there are any, and the docs the manifest lists to scan as well; names that are not in the tree, such as gitignored or external ones, go in `.github/dokimi/scan.toml`, and a name of a dependency `pyproject.toml` declares needs no entry there) and reports in the job summary; a failed claim, including a backticked name that no tracked file has (on a pull request, only a failed claim that the pull request brings, such as a path it renames), or a broken manifest fails it (an unresolved claim does not), and it is not a required check

## Policy
- Treat workflow YAML as canonical for platform/Python matrices, except `intel-ci.yml`, whose conda matrix is `conda-recipe/conda_build_config.yaml` and whose wheel matrix is the Python classifiers in `pyproject.toml`.
- Avoid doc claims about CI coverage unless present in workflow config.
- Dependabot (`dependabot.yml`) skips dokimi: bump the `uses:` SHA in `agent-guidance.yml` by hand.
