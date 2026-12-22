# Contributing to the Elhio Python Client

Thank you for considering contributing to the Elhio Python client! We welcome contributions from everyone, whether it’s fixing bugs, 
adding new features, sharpening the ergonomics, or improving documentation.

The following is a set of guidelines for contributing to this repository.

## The Contributor License Agreement (CLA)

Before we can merge your first Pull Request, you will need to sign our Contributor License Agreement.

Don't worry, the process is fully automated! When you open your first Pull Request, our CLA bot will automatically 
comment on it with instructions. You will simply need to reply to that comment to sign the agreement. You only have to 
do this once.

This repository is licensed under the **Apache-2.0**, and your contributions are published under those terms. That 
covers both packages it holds:

* `elhio`, the client, in `src/elhio` at the repository root.
* `elhio-local`, the optional on-device engine, in `packages/elhio-local`. It ships as a package of its own because its 
model and runtime are heavy, and the client installs it only through the `local` extra.

The two form a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) with a single `uv.lock`, and are 
always released together at the same version.

## Getting Started

Before you start writing code, make sure your development environment is set up properly.

0. Fork the repository to your own GitHub account.

1. Install prerequisites: [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer. You do not need to install Python 
yourself — uv will fetch a suitable interpreter.

2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/elhio-python.git`

3. Sync the environment: `uv sync`

That last command creates a `.venv`, reads `uv.lock`, and installs the runtime and development dependencies exactly as 
they were locked. Nothing else is needed — the test suite is fully mocked, so there is no API key to obtain and no 
network access at any point.

Note that two things are deliberately left out of that default environment. The local engine is not installed, so that 
the client is always tested the way most users install it. If you need it, run `uv sync --all-packages` and see 
[Working on the local engine](#working-on-the-local-engine). The `docs` group is also excluded since it is only used for 
building documentation.

## Branching Strategy

To keep the repository organized, please use descriptive branch names based on the type of work you are doing:

* **Features:** `feature/prediction-pagination` or `feat/share-expiry-filters`
* **Bug Fixes:** `fix/presigned-upload-retry`
* **Documentation:** `docs/update-readme`

Always branch off of the `main` branch, and make sure your fork is up to date before starting new work.

## Development, Linting & Testing

Please ensure your changes pass all code quality checks and tests before opening a Pull Request.

### Code Quality & Types

Run the formatter, linter, and type-checker to ensure your code complies with our standards:

```bash
# format the code
uv run ruff format

# check for lint issues
uv run ruff check

# automatically fix lint issues where possible
uv run ruff check --fix

# check types (strict mode), the client and the local engine each with their own settings
uv run mypy src/
(cd packages/elhio-local && uv run --no-sync mypy src/)
```

Ruff picks up the settings of the package each file belongs to, so one run covers both.

Note that `ruff format` rewraps code but never touches comments or docstrings. If you still see an `E501` error, the 
long line is inside a comment or docstring and must be split manually.

### Running Tests

We use pytest. Please add or update tests whenever you introduce new features or fix bugs.

```bash
# run the whole suite
uv run pytest

# run one test with output
uv run pytest tests/test_local.py::test_analyze_returns_unified_result -v
```

The suite needs no fixture files: images and video clips are generated in `tests/conftest.py` at run time. If you add a 
new media format, add its builder there rather than committing a binary. Similarly, every API response comes from a 
builder function in that file, such as `create_response`, `detail_response`, `space_response`, and friends. These are 
served through respx against [https://api.test.invalid](https://api.test.invalid). If you add a new endpoint, please 
add its builder there instead of committing a fixture. Async tests need no marker since `asyncio_mode` is set to `auto`.

### Documentation

Every release publishes a JSON description of the public API built straight from the docstrings. The build runs on every 
pull request, so a missing docstring fails the PR instead of the release:

```bash
uv sync --group docs
uv run python scripts/build_docs.py --strict
uv run python scripts/build_docs.py --strict --project packages/elhio-local
```

The script documents one package at a time and reads everything it needs out of that package's `pyproject.toml`. By 
default it documents the client; `--project` points it at the local engine.

### Working on the Local Engine

The `local` engine routes through `src/elhio/local.py` to `elhio-local` in `packages/elhio-local`. It is not installed 
by default, so install both packages of the workspace when you need it:

```bash
uv sync --all-packages

# the client's tests, now with the real engine installed
uv run --no-sync pytest

# the engine's own tests, including the contract the client relies on
uv run --no-sync pytest packages/elhio-local
```

Run the two suites separately, since both packages name their test folder `tests`. Pass `--no-sync` as long as you 
want the engine installed, as a plain `uv run` returns the environment to the client alone.

The client's suite drives a fake implementing the `LocalEngine` protocol, allowing everything to pass without the engine 
installed. However, changes to anything the engine interacts with (like `local.py`, the `LocalEngine` protocol, 
`_adapt`, and the exception mapping) should be checked against the real thing. The
`packages/elhio-local/tests/test_contract.py` file pins down what the client expects of the engine, so a change to 
either side that breaks the other fails there.

### Testing against a Live API

The test suite is fully mocked and never touches the network. To exercise the real lifecycle end-to-end, create an 
prediction. **This runs against production by default and spends real tokens** — one prediction per run. You can point it 
elsewhere using the `ELHIO_BASE_URL` environment variable.

```bash
export ELHIO_API_KEY=... # a token_raw from POST /api/v1/tokens/
export ELHIO_SPACE_ID=...

# see the space and the projected cost, creating nothing
uv run python scripts/create_prediction.py path/to/photo.jpg --list-only

uv run python scripts/create_prediction.py path/to/photo.jpg

# against a local dev server instead
ELHIO_BASE_URL=http://localhost:8000 uv run python scripts/create_prediction.py path/to/photo.jpg

# on-device, which needs no space, no network and no tokens
uv run python scripts/create_prediction.py path/to/photo.jpg --engine local
```

Credentials resolve the same way everywhere in this client: explicit arguments, followed by `ELHIO_* `environment 
variables, and finally a `.env` file. You can simply run `cp .env.example .env` and fill in your details instead of 
exporting variables. The `.env` file is git-ignored and must stay that way. Please never put a real key in 
`.env.example`.

If you do not have a `space_id` yet, four more scripts can help:

```bash
# list the spaces your key can see, with their ids
uv run python scripts/list_spaces.py

# the two ids a new space needs: a predictor, and optionally some targets
uv run python scripts/list_predictors.py
uv run python scripts/list_targets.py --predictor-id <uuid>

# walk predictors -> targets -> create a space (--list-only creates nothing)
uv run python scripts/create_space.py --list-only

# and then, with a space id in hand, analyze something in it
uv run python scripts/create_prediction.py path/to/photo.jpg --list-only
```

## What to Watch Out For

This package is mostly a thin, well-typed shell around an HTTP API, but a few things in it are load-bearing in ways that 
are not obvious from the code.

**`import elhio` must never import `elhio_local`.** Because the local engine is optional, `local.py` imports it 
lazily inside the call. The `tests/test_local.py` file checks this in a subprocess. An in-process assertion would only 
report whatever the rest of the test session had already imported.

**Never make `elhio-local` a hard dependency.** It must remain an extra. Its model and runtime are far heavier than the 
client, and most users only ever talk to the Elhio API. The engine in turn has no need for the client.

**Both packages share one version.** A release tag such as `v0.2.0` publishes `elhio` and `elhio-local` together, and 
the release workflow refuses it unless both `pyproject.toml` files carry that version and the `local` extra pins 
`elhio-local==0.2.0`. Bump all three together. Each package is uploaded from its own GitHub environment
(`pypi-elhio-local` first, then `pypi-elhio`), and each environment is registered on PyPI as that project's trusted
publisher.

**Everything raised must subclass `ElhioError`.** That is the promise our `except` clauses rely on. The engine's own 
exceptions do not subclass it, so `local.py` translates each one before it escapes using `_map_local_error`. Anything 
that does not come from `elhio_local` propagates untouched. This is intentional, as a bug in the engine should surface 
exactly as the bug it is.

**The target labels are a public API.** `_adapt` derives each local result's id from `uuid5(namespace, label)`. Renaming a 
label silently changes the ID that callers rely on. These labels also mirror the targets the Elhio API seeds, allowing 
users to test locally and then route to the Elhio API without changing their code.

**Engine scores must be floats between `0.0` and `1.0`.** The `_score_to_int` function rescales by value rather than by 
a declared scale, meaning an integer `1` would be read as full confidence rather than as near-zero.

**Docstrings have a house style, and it is enforced twice.** The summary goes on the line below the opening quotes and 
keeps that shape even when the body is one sentence (with `D200` and `D212` off, and `D213` on). Since Ruff cannot 
enforce this expanded form everywhere, `tests/test_docstyle.py` walks the package to verify it. Any public object with 
no docstring at all will also fail the strict documentation build.

## Submitting a Pull Request

When you are ready to submit your code, open a Pull Request (PR) against the main branch of the original repository.

Please include the following in your PR description:

* **The Problem:** What issue does this PR solve? (Link to an existing Issue if applicable).
* **The Solution:** A brief explanation of how you solved it.
* **Testing:** How did you test your changes? Mention which tests were added, and whether you ran the contract suite 
with the `[local]` extra.
* **Public API impact:** If anything in a module's `__all__` changed, say so. The generated documentation is published 
with every release, and every new public object needs a docstring that survives `--strict`.

Once submitted, a maintainer will review your code. We may request some changes before merging, but we will always be 
respectful and constructive!

## Reporting Bugs & Requesting Features

If you aren't writing code but found a bug or have a feature idea, please open an Issue!

* Provide as much detail as possible, including your Python version, operating system, and `elhio.__version__`. 
The `elhio-local` version matters too, but only for `engine="local"` reports.
* For a failed request, include the full traceback, the status code, and the request id. Every `ElhioAPIError` carries 
one as `.request_id`, taken from the server's `x-request-id` header — it is the single most useful thing in a report, 
because it lets us find your exact request in our logs.
* If media was flagged incorrectly, please provide feedback by verifying the result against one of our verification 
models (offered through API endpoints) and send a reaction for this particular result. 
