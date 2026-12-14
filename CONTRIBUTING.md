# Contributing to kfactors

Bug reports, documentation fixes and pull requests are welcome. This guide covers the
development setup, the tests and the linter, the coding conventions and the pull-request
workflow.

## Development setup

```bash
git clone https://github.com/nabdullaev/kfactors.git
cd kfactors
python3.11 -m venv .venv                     # Python 3.11 or newer
.venv/bin/python -m pip install -e ".[dev]"  # dev = pytest, pytest-cov, ruff, statsmodels, optht
.venv/bin/python -m pytest -q                # should end with "N passed"
```

On Windows replace `.venv/bin/python` with `.venv\Scripts\python`. The `dev` extra pins the
ruff version, so the linter gives the same result locally and in CI.

## Running the tests

```bash
# the offline suite (network and slow tests are excluded by pyproject.toml)
.venv/bin/python -m pytest -q

# one file, or the tests whose name matches a keyword
.venv/bin/python -m pytest tests/test_engine.py -v
.venv/bin/python -m pytest -q -k leakage

# tests that download public data (needs internet) and long-running tests
.venv/bin/python -m pytest -q -m network
.venv/bin/python -m pytest -q -m slow

# coverage, with the same threshold as CI
.venv/bin/python -m pytest -q --cov=kfactors --cov-report=term-missing --cov-fail-under=85
```

Downloaded data is cached under `$KFACTORS_DATA` (default `~/.cache/kfactors`). Point it at a
scratch directory if you want network tests to start from an empty cache.

The benchmark has a tiny offline configuration that runs in a few seconds:

```bash
.venv/bin/python -m kfactors.bench all --config configs/ci.yaml --out /tmp/kfactors_ci
```

## Linting

```bash
.venv/bin/ruff check src tests
.venv/bin/ruff check --fix src tests   # apply the automatic fixes
```

The ruff settings are in `pyproject.toml` (line length 100, Python 3.11 target).

## Coding conventions

* **Docstrings.** Public functions and classes have numpy-style docstrings with parameters,
  return values and raised exceptions. Where the code implements a method from a paper, cite
  the paper and the section or equation. Keep docstrings in sync with the behaviour.
* **Units and shapes.** Returns are simple returns in decimals (0.01 = 1%). Data matrices are
  `n x p`: rows are dates, columns are assets.
* **No look-ahead.** A strategy may only use the `window`, `model` and `context` it receives.
  The leakage test in `tests/test_engine.py` must keep passing.
* **Fail loudly.** Invalid input raises `ValueError` or `TypeError` with a clear message. Do not
  return NaN weights or swallow exceptions with a bare `except:`. A rule that cannot be applied
  as designed emits a `kfactors.rules.base.RuleWarning`.
* **Deterministic.** Every stochastic function takes `random_state` and normalises it with
  `kfactors.utils.check_random_state`. Never use the global numpy random state.
* **No `print` in library code.** Use warnings, or `logging` in the benchmark CLI.
* **Public API.** Keep signatures backwards compatible: add new options as keyword arguments
  with defaults. Update [`docs/design.md`](https://github.com/nabdullaev/kfactors/blob/main/docs/design.md) in the same pull request when an
  interface or a documented behaviour changes.
* **Dependencies.** The runtime dependency list is short on purpose. Open an issue before
  adding a new one.
* **Tests.** Every bug fix and every new feature comes with a test. Offline tests use the small
  synthetic files in `tests/fixtures/` or monkeypatch the download layer
  (`kfactors.data.cache._http_get`). Mark tests that need internet with
  `@pytest.mark.network` and long-running ones with `@pytest.mark.slow`.
* **Repository hygiene.** Do not commit downloaded data, caches (`results/cache/` is ignored),
  `.venv/`, API keys or passwords; benchmark outputs belong in `results/` only.

New selection rules are registered with the `kfactors.rules.base.register` decorator and have
the signature `rule(Z, *, kmax, **options) -> KResult`. New strategies subclass
`kfactors.strategy.Strategy` and implement `weights(window, model, context)`;
`src/kfactors/strategies/_template.py` is a minimal working example. Per-run state belongs in
`context.state`, not on `self`.

## Pull requests

1. Fork the repository (or create a branch if you have write access) and start from an
   up-to-date `main`:

   ```bash
   git switch main && git pull
   git switch -c fix-onatski-small-panels
   ```

2. Make focused commits with clear messages. Keep unrelated changes in separate pull requests.
3. Before pushing, run `ruff check src tests` and `pytest -q`.
4. Push the branch and open a pull request against `main`. Describe what changed and why, link
   the related issue, and paste the pytest summary line.
5. CI must pass before a maintainer reviews. Address review comments by pushing more commits to
   the same branch; the pull request updates automatically.

Checklist for the pull-request description:

```
- [ ] `ruff check src tests`: All checks passed!
- [ ] `pytest -q`: all passed (summary line pasted below)
- [ ] New or changed behaviour is covered by tests
- [ ] Docstrings and docs/design.md match the behaviour
- [ ] No data, caches or large files committed
```

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and on every pull request:

* **tests** (Python 3.11, 3.12 and 3.13 on ubuntu-latest): `pip install -e ".[dev]"`,
  `ruff check src tests`, then
  `pytest -m "not network and not slow" --cov=kfactors --cov-report=term-missing --cov-fail-under=85`.
* **wheel install** (Python 3.11): builds the wheel, installs it into a clean virtual
  environment and runs the test suite from a directory outside the checkout, so a missing
  package-data file fails the build.

CI does not run the `network` and `slow` tests. Run them locally when you change the data
loaders or the benchmark.

## Reporting bugs

Open an issue with a minimal example that reproduces the problem (a synthetic panel from
`kfactors.sim.simulate` is ideal), the expected and the actual result, and the versions of
kfactors (`python -c "import kfactors; print(kfactors.__version__)"`), Python and numpy.

## Licence

By contributing you agree that your contribution is released under the project's
[MIT License](https://github.com/nabdullaev/kfactors/blob/main/LICENSE).
