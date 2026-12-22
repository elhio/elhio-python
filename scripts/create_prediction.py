#!/usr/bin/env python3
"""
Create one prediction after showing the space and its estimated cost.

This script runs the complete detection lifecycle through `analyze()`. It creates the
prediction, uploads the media, confirms it, polls until completion, and prints the final
scores. Be aware that running this against a live API will spend real tokens. You can
pass `--list-only` to see the cost estimate without creating anything, or use
`--engine local` to run the detection on your device for free.

Only `ELHIO_API_KEY` and a space ID are required. Everything else resolves through the
standard client precedence using arguments, the environment, or a `.env` file. The
media file is taken from the first argument or the `ELHIO_MEDIA` environment variable.

Example:
    ```bash
    # preview the cost without creating anything
    uv run python scripts/create_prediction.py photo.jpg --list-only

    # run the prediction against the Elhio API
    uv run python scripts/create_prediction.py photo.jpg
    uv run python scripts/create_prediction.py photo.jpg --space-id <uuid>

    # run on-device instead, which requires no space and consumes no tokens
    uv run python scripts/create_prediction.py photo.jpg --engine local
    ```
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

from elhio import ElhioClient, ElhioError, Engine, probe_media, read_env_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("media", nargs="?", help="media file; defaults to ELHIO_MEDIA")
    parser.add_argument("--space-id", help="the space to run in; or ELHIO_SPACE_ID")
    parser.add_argument("--user-id", help="create a user-owned prediction")
    parser.add_argument(
        "--account-id", help="create a service-account-owned prediction"
    )
    parser.add_argument(
        "--engine", choices=["api", "local"], help="client default: api"
    )
    parser.add_argument(
        "--timeout", type=float, help="seconds to wait for processing to finish"
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="print the space and the estimate, then exit without creating anything",
    )
    return parser.parse_args()


def from_env(name: str) -> Optional[str]:
    """Read one setting the way the client does: real environment first, then .env."""
    return os.environ.get(name) or read_env_file().get(name)


def media_path(argument: Optional[str]) -> Path:
    """The one setting the client does not resolve for us."""
    media = argument or from_env("ELHIO_MEDIA")
    if not media:
        sys.exit("Pass a media file path as the first argument or set ELHIO_MEDIA")

    path = Path(media)
    if not path.is_file():
        sys.exit(f"No such file: {path}")
    return path


def print_media(path: Path) -> None:
    """Show what the probe read out of the file headers."""
    info = probe_media(path)
    print(f"Media: {path.name}")
    print(f"  type    {info.media_type.value}")
    print(f"  size    {path.stat().st_size} bytes")
    print(f"  pixels  {info.width}x{info.height}")
    print(f"  frames  {info.frames} ({info.duration_seconds:.1f}s)")


def print_space(client: ElhioClient, space_id: str, media: Path) -> None:
    """Show the space this will run in, and what it is expected to cost."""
    space = client.spaces.get(space_id)
    targets = ", ".join(target.name for target in space.enabled_targets) or "-"
    media_kinds = ", ".join(kind.value for kind in space.enabled_media) or "-"

    print(f"\nSpace: {space.name}")
    print(f"  id         {space.id}")
    print(f"  predictor  {space.predictor_name} (x{space.predictor_multiplier})")
    print(f"  max media  {space.max_media_size or '-'} bytes")
    print(f"  media      {media_kinds}")
    print(f"  targets      {targets}")

    print(f"\nEstimated cost: {client.estimate_tokens(media, space_id=space_id)}")
    print("  An estimate: the API reserves the minimum, payed_tokens is final.")


def main() -> int:
    args = parse_args()
    media = media_path(args.media)
    space_id = args.space_id or from_env("ELHIO_SPACE_ID")

    try:
        with ElhioClient(space_id=space_id, engine=args.engine) as client:
            # asked of the client, so that ELHIO_ENGINE counts as much as --engine
            local = client.engine is Engine.LOCAL
            if not local and not space_id:
                sys.exit(
                    "Pass --space-id or set ELHIO_SPACE_ID "
                    "(scripts/list_spaces.py finds one)"
                )
            if not local:
                print(f"Connected to {client.base_url}\n")

            print_media(media)
            if local:
                print("\nEngine: local. No space, no network, no tokens.")
            else:
                print_space(client, str(space_id), media)

            if args.list_only:
                print("\n--list-only: nothing was created.")
                return 0

            print(f"\nAnalyzing {media.name}...")
            result = client.analyze(
                media,
                user_id=args.user_id,
                account_id=args.account_id,
                **({} if args.timeout is None else {"timeout": args.timeout}),
            )

            print(f"\nDone: engine={result.engine.value}")
            print(f"  prediction  {result.prediction_id or '-'}")
            for score in result.scores:
                print(f"  - {score.target.name}: {score.score}/100 ({score.label})")
            if not result.scores:
                print("  (no scores returned)")
            print(f"  max_score {result.max_score}")
            print(f"  picture   {result.picture_url or '-'}")
    except ElhioError as exc:
        # Covers a missing API key or space id too, which the client reports itself.
        print(f"\nFAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
