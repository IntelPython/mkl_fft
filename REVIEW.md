# Review instructions for mkl_fft

mkl_fft is a oneMKL-backed drop-in for `numpy.fft` and `scipy.fft`: Intel NumPy patches `numpy.fft` with it, and
`mkl_fft.interfaces.scipy_fft` serves as a `scipy.fft` backend. "Breaking" here means any value, dtype, shape, memory
order, signature or exception that differs from upstream NumPy/SciPy, even when the new behaviour is arguably better.

## Severity in this repository
- **Critical**: wrong values or wrong `norm` scaling; writes outside `out` or outside an input buffer (strided,
  negative-stride or F-ordered `out`); `out` returned unmodified or uncomputed while reporting success; a DFTI status
  that is not checked; leaks or double frees on error paths in `mkl_fft/src/`; Python API calls or shared state touched
  inside a GIL-released section (the extension is built `freethreading_compatible`); an import cycle with Intel NumPy.
- **High**: a public or interface signature (parameter order, names, defaults) that differs from NumPy/SciPy (see 5); a change
  in result dtype, shape or C/F order with no CHANGELOG bullet; `scipy` or `mkl-service` made a hard dependency;
  packaging changes that break RPATH, linking, `pip check` or the shipped file list; a bug fix without a regression test
  that fails on the PR's base branch; patching that cannot be fully undone.
- **Medium**: missing or wrong CHANGELOG entry; tests that skip where they should fail (or fail where they should
  skip); performance claims without reproducible context; duplicated helper logic that already exists in the module.
- **Low (nit)**: wording of comments, naming, docstring polish. At most 3 low findings per review.

## Always check
1. Flag an `out=` fast-path decision that inspects `x` when MKL actually reads a cast or zero-padded copy (`x_arr`).
   The layout test must compare `out` with the array passed to MKL; the wrong one gave wrong values and out-of-bounds
   writes for rank >= 3 input.
2. Flag new or changed `out=`, padding or cast logic whose tests do not cover non-contiguous, negative-stride,
   F-ordered and both-C-and-F-contiguous input (e.g. shape `(m, 1)` padded along axis 1) with C, F and strided `out`.
3. Flag `norm="forward"`/`"ortho"` scales computed from the full array shape instead of the transformed axes and `s`,
   or a complex-to-real scale that uses the input length instead of the output length (`2 * (n - 1)` by default).
4. Flag code paths that skip the cast for dtypes MKL does not take (integer, `bool`, `float16`) or that turn
   `float32`/`complex64` results into double precision where NumPy 2 keeps single precision.
5. Flag a function in `mkl_fft/interfaces/` whose signature (order, keyword-only markers, defaults) differs from its
   counterpart in current `scipy.fft` or NumPy 2.x `numpy.fft`; `scipy.fft.set_backend` forwards positional arguments
   unchanged. Extras an older supported NumPy lacks (e.g. `out=` on NumPy 1.26) are fine.
6. Flag an unguarded `import scipy` or `import mkl` on an import path of `mkl_fft` or `mkl_fft.interfaces`, and a copy
   of a public `scipy.fft` function where a thin wrapper would do (copies reintroduced a circular import).
7. Flag a DFTI call whose status is not checked and raised through `_raise_dfti_error`, an allocation not freed on
   every failure branch, or an out-of-memory status surfaced as anything other than `MemoryError`.
8. Flag a bug fix whose test would pass on the PR's base branch, or a test that never reaches the changed branch (e.g. a
   test for a non-direct path that always takes `_direct_fftnd`).
9. Flag a user-visible change with no bullet under `## [dev]` in `CHANGELOG.md`, a bullet without its `[gh-NNN]` link,
   a wrong-result fix filed under Changed instead of Fixed, or a bullet that names private helpers instead of the
   public functions and the effect users will see.
10. Flag a new Python module under `mkl_fft/` (outside `mkl_fft/tests/`, which `install_subdir` installs) that is not
    added to the `py.install_sources` lists in `meson.build`; it will be missing from installed packages.
11. Flag tests whose expectations hold only for recent NumPy/SciPy when the floors in `pyproject.toml` (`numpy`,
    `scipy` extras) still allow older releases. Ask for version-aware expectations, not a raised floor, unless the PR
    means to raise it.

## By kind of pull request

### Performance claims (any PR that says faster, fewer copies or less memory)
- Judge the mechanism from the code first: does it remove real cost on the changed path, how large is it next to the
  transform, for which sizes and dtypes. Flag a description that names a technique the code does not use.
- Numbers confirm, never replace, that judgement: before and after on one machine, with noise measured (repeats or
  A/A). A gain inside the noise is no speedup; every slower row is called out or fixed. Results must stay identical.

### Automated pull requests (opened by automation, or marked AI-generated)
- Assume nothing was built, tested or measured until CI ran; check who wrote each commit and each claim.
- One fix or one optimization per PR; flag automation edits outside `mkl_fft/`, except the `CHANGELOG.md` entry a
  user-visible change requires (dependency bumps: see below).
- No weakened tests: a removed test, new `skip`/`xfail`, looser tolerance or changed expected value needs upstream
  NumPy/SciPy behavior you verified.

### Release, version and backports (`mkl_fft/_version.py`, `CHANGELOG.md`, `maintenance/*`)
- A release PR renames `## [dev]` and checks each entry against the merged code; the next PR starts the cycle with
  `X.Y.0dev0` and an empty `## [dev] - YYYY-MM-DD` stub.
- A backport to `maintenance/X.Y.x` is titled `Backport gh-NNN` and contains only that change; the released changelog section is then backported to
  master.

### Dependency bumps (dependabot)
- Nothing to review beyond: SHA and version comment agree, and the PR touches only pins. Post no findings otherwise.

## Do not report
- Anything pre-commit enforces: black, isort, flake8 (+docstrings, bugbear), cython-lint, double-quote-cython-strings,
  clang-format, codespell, pylint `--errors-only`, shellcheck, actionlint, gitleaks, pretty-format-toml, whitespace.
- Missing docstrings: `.flake8` ignores them on purpose.
- Style inside `_vendored/conv_template.py` and `_vendored/process_src_template.py` (vendored; never restyled).
- CI failures caused by infrastructure (runner, internal channel or conda-forge outages).
- A missing changelog entry for docs, CI, tooling-only or Coverity-silencing PRs.
- `intel-ci.yml` test jobs waiting for every build job: intended.
- Matrix jobs cancelled by fail-fast after one failing job: say that once, do not list each cancelled job.

## Evidence bar
- Cite file:line for every behavioural claim; for numerical, layout or out-of-bounds claims, give the input
  (shape, dtype, strides, `axes`, `s`/`n`, `norm`, `out` layout) that fails.
- Do not claim a NumPy/SciPy incompatibility without naming the upstream function and its behaviour.
- When a CI failure is attributed to master, name the master run or commit that fails the same way.
- Do not claim a performance regression without a measured case; do not demand benchmarks for non-performance PRs.
