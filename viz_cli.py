"""
viz_cli.py — explain a scientific visualization from the command line.

Usage:
    python viz_cli.py path/to/figure.png
    python viz_cli.py chart.jpg --audience kid
    python viz_cli.py plot.png --focus "what does the dashed line mean?"

Audiences: kid | general | student | new_expert  (default: general)

Auth: uses ANTHROPIC_API_KEY or an `ant auth login` profile.
"""
import argparse
import sys
from pathlib import Path

import viz_analyzer as va


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Explain a scientific visualization in plain language.")
    p.add_argument("image", help="Path to an image (PNG, JPG, GIF, or WebP).")
    p.add_argument(
        "--audience",
        choices=list(va.AUDIENCES),
        default=va.DEFAULT_AUDIENCE,
        help="Who the explanation is for (default: general).",
    )
    p.add_argument("--focus", default=None, help="Optional specific question about the image.")
    p.add_argument("--model", default=va.MODEL, help=f"Model to use (default: {va.MODEL}).")
    p.add_argument("--no-stream", action="store_true", help="Wait for the full response instead of streaming.")
    args = p.parse_args(argv)

    path = Path(args.image)
    if not path.is_file():
        print(f"error: no such file: {path}", file=sys.stderr)
        return 2

    req = va.AnalysisRequest(
        image_bytes=path.read_bytes(),
        media_type=va.guess_media_type(path.name),
        audience=args.audience,
        focus=args.focus,
        model=args.model,
    )
    try:
        req.validate()
    except ValueError as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 2

    try:
        if args.no_stream:
            result = va.analyze(req)
            if result.refused:
                print("The model declined to analyze this image.", file=sys.stderr)
                return 1
            print(result.text)
        else:
            for chunk in va.analyze_stream(req):
                sys.stdout.write(chunk)
                sys.stdout.flush()
            print()
    except Exception as ex:  # noqa: BLE001
        print(f"error: analysis failed: {ex}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
