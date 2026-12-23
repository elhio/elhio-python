<div align="center">
  <h1>
    <img src="https://raw.githubusercontent.com/elhio/elhio-python/main/docs/logo.svg" width="100" alt="Elhio Logo"><br>
    Elhio Local Detector
  </h1>
  <p><em>The local detection engine of the Elhio Python client, which lets Elhio check images and videos on your own device</em></p>
  <p>
    <a href="https://pypi.org/project/elhio-local/"><img src="https://img.shields.io/pypi/v/elhio-local.svg?label=Release" alt="Version"></a>
    <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
    <a href="https://github.com/elhio/elhio-python/fork"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs Welcome"></a>  
  </p>
</div>

## Features

**🛡️ Multi-Layered Content Moderation:** Elhio checks images and videos for AI-generated, violent, and explicit content, 
right on your device.

**⚡ Fast Local Inference:** Runs a lightweight computer vision model entirely on-device using ONNX Runtime. It operates 
with zero network latency and completely avoids pulling in massive deep-learning dependencies like PyTorch.

**🏢 Seamless Production Testing:** Designed to perfectly mirror the data structures of the Elhio API. This allows
enterprise teams to easily build and test their integration logic locally before routing production traffic to the 
Elhio API.

**🧑‍💻 Instant Open-Source Baseline:** Provides open-source developers and hobbyists with a free, immediately usable 
baseline classifier. Get a foundational media safety layer up and running in minutes, not days.

## Installation

### Recommended Way

We highly recommend using this package as an optional extension of the Elhio client. This provides a single, 
unified API for checks through the Elhio API and on your device.

```bash
pip install "elhio[local]"
```

### Standalone Way

```bash
pip install elhio-local
```

## Quick Start

### Using the Unified Client (Recommended)

If you installed via `elhio[local]`, you do not need to import this package directly. Ask the client for the 
local engine and it routes every call here — no API key, and no network access.

```python
from elhio import ElhioClient

with ElhioClient(engine="local") as client:
    result = client.analyze("/local/paths/to/video.mp4")

    for score in result.scores:
        print(f"{score.target.name}: {score.score}")  # AI-Generated: 71
```

The results carry the same targets and 0-100 scores, in the same result type, as a check through the Elhio API, so the same code works 
against either engine. A client configured for the API can also send a single call locally with `client.analyze(source, 
engine="local")`.

### Using the Standalone Engine

The engine works on bytes and a MIME type, never a path — reading the source is the caller's job.

```python
import elhio_local

engine = elhio_local.LocalDetectorEngine()

with open("/local/paths/to/image.png", "rb") as handle:
    results = engine.analyze(handle.read(), "image/png")
    
for item in results:
    print(f"{item['label']}: {item['score']:.2f}")

# AI-Generated: 0.90
# Violent: 0.02
# Explicit: 0.01
```

## Development

This package lives in `packages/elhio-local` of the [elhio-python](https://github.com/elhio/elhio-python) repository, 
next to the client, and is developed in the repository's [uv](https://docs.astral.sh/uv/) workspace.

### Prerequisites

* [uv](https://docs.astral.sh/uv/) (already installed on your system)

### Setup

1. Clone the repository:
    ```bash
    git clone https://github.com/elhio/elhio-python.git
    cd elhio-python
    ```

2. Sync the environment with both packages of the workspace:
    ```bash
    uv sync --all-packages
    ```
    *This command automatically creates a `.venv` virtual environment, reads the `uv.lock` file, and installs all core* 
    *and development dependencies exactly as they were locked.*

3. Run tests:
    ```bash
    uv run --no-sync pytest packages/elhio-local
    ```

4. Formatting, linting, and type checking:
    ```bash
    uv run --no-sync ruff format
    uv run --no-sync ruff check
    (cd packages/elhio-local && uv run --no-sync mypy src/)
    ```

5. Build for production:
    ```bash
    uv build --package elhio-local
    ```

## Contributing

We welcome contributions! Please note that all contributors must sign our automated CLA. Read more in our 
[Contributing Guide](https://github.com/elhio/elhio-python/blob/main/CONTRIBUTING.md).

## License

This package is licensed under the Apache v2.0 (Apache-2.0) - see the 
[LICENSE](https://github.com/elhio/elhio-python/blob/main/LICENSE) file for details.
