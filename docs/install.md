# Installation

## Requirements

- Python 3.11 or newer (tested on 3.11, 3.12 and 3.13)
- pip
- Git

kfactors is installed from its Git repository. Its runtime dependencies (numpy, pandas, scipy,
scikit-learn, joblib, matplotlib, pyyaml, requests) are installed automatically.

## Clone the repository

```bash
git clone https://github.com/nabdullaev/kfactors.git
cd kfactors
```

## Create a virtual environment

Create the environment with a Python 3.11+ interpreter (check with `python --version`; on some
systems the command is `python3` or `python3.11`):

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```bat
.venv\Scripts\activate
```

**Linux and macOS:**

```bash
source .venv/bin/activate
```

## Install the package

Install `kfactors` in editable mode:

```bash
python -m pip install -e .
```

To run the tests as well, install the `dev` extra (pytest, pytest-cov, ruff, statsmodels and
optht; statsmodels and optht are also used by `kfactors.baselines`):

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Install documentation dependencies

To build or preview this documentation, install the pinned documentation tools and run MkDocs
from the repository root:

```bash
python -m pip install -r docs/requirements.txt
mkdocs build --strict
mkdocs serve
```

## Verify the installation

Check that Python can import the package:

```bash
python -c "import kfactors; print(kfactors.__version__)"
```

This prints the installed version, for example `0.1.0a1`.
