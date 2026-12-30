# Releasing audivane-stems

The GitHub Actions workflow builds the Python package from the repository root. The browser module has its own build and tests in [browser](browser/README.md).

## One-time setup

1. Create the GitHub environment `pypi`, restrict deployments to the `main` branch, and configure required reviewers where available.
2. For a new project, add a [pending trusted publisher](https://pypi.org/manage/account/publishing/) on PyPI. For an existing project, use the project's Publishing settings. Enter these exact values.

   | Field | Value |
   | --- | --- |
   | PyPI project | `audivane-stems` |
   | GitHub owner | `audivane` |
   | Repository | `stems` |
   | Workflow filename | `publish.yml` |
   | Environment | `pypi` |

The [first successful upload](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) creates the project for a pending publisher. Only the publish job can request the [OIDC token](https://docs.pypi.org/trusted-publishers/using-a-publisher/). No PyPI credentials are stored in GitHub.

## Release checks

Keep the versions in `pyproject.toml`, `Cargo.toml`, `Cargo.lock` and `python/audivane_stems/__init__.py` in sync. Check the model links and test the release locally on Linux x86-64 with a recent stable Rust toolchain and a clean Python 3.12 virtual environment.

```sh
python -m pip install 'maturin>=1.12,<2' ziglang==0.14.1 twine auditwheel
export RUSTFLAGS="--remap-path-prefix=$HOME=/build"
maturin build --release --locked --sdist --zig --compatibility manylinux_2_17 --out dist -i python
twine check --strict dist/*
auditwheel show dist/*.whl
python -m venv .venv
source .venv/bin/activate
python -m pip install dist/*.whl pytest
python -m pip check
audivane-stems --version
AUDIVANE_STEMS_FIXTURES=/path/to/fixtures python -I -m pytest -q tests
```

Start with an empty `dist/`. [Maturin with Zig](https://www.maturin.rs/distribution.html) builds the CPython stable ABI wheel from the source archive. Confirm the wheel targets manylinux 2.17. The fixture directory should contain `long-small`, `long-medium` and `long-quality`, each with model files, `input.f32` and `expected.f32`. Without fixtures, GitHub runs only the self-contained tests.

## Manual publication

In GitHub Actions, run **Build and publish audivane-stems** on `main` with the expected version. Leave **Upload to production PyPI** unchecked to build and inspect the `distributions` artifact without publishing. Only check the box after approving the release. Without required environment reviewers, publishing starts automatically when the build passes. With reviewers, check the commit and rebuilt artifact before approving deployment. The upload includes the wheel and source distribution. Verify both on [PyPI](https://pypi.org/project/audivane-stems/) after publication.
