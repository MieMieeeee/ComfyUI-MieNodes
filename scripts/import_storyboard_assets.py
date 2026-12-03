"""Import storyboard asset JSON files into the machine's asset library.

Pure filesystem: no ComfyUI, no torch. Each JSON is validated by the
plugin's own ``save_storyboard`` (which re-checks the v2 contract) and
written atomically to ``<library>/storyboards/<name>/storyboard.json``.

Usage:
    python scripts/import_storyboard_assets.py docs/storyboard-assets
    python scripts/import_storyboard_assets.py docs/storyboard-assets \
        --library "C:/path/to/asset_library" --overwrite
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys

from mie_craft.assets import library, script_asset as storyboard
from mie_craft.script import review


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path,
                        help="a JSON file or a directory of storyboard JSON files")
    parser.add_argument("--library", default="",
                        help="asset library root (default: the machine's fixed root)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing storyboard with the same name")
    args = parser.parse_args(argv)

    library_dir = library.resolve_library_dir(args.library)
    create_only_supported = "create_only" in inspect.signature(storyboard.save_storyboard).parameters
    grounding_check = getattr(review, "check_execution_grounding", None)

    files = [args.source] if args.source.is_file() else sorted(args.source.glob("*.json"))
    if not files:
        print("No storyboard JSON files found in %s" % args.source, file=sys.stderr)
        return 2

    failures = 0
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            cleaned = storyboard.validate_storyboard_payload(payload, require_shots=True)
            name = cleaned["name"]
            if grounding_check is not None and cleaned.get("version") == 2:
                grounding_check(cleaned)
            existing = storyboard.list_storyboards(library_dir)["names"].splitlines()
            local = Path(library_dir) / storyboard.STORYBOARDS_DIRNAME
            if local.is_dir():
                existing.extend(entry.name for entry in local.iterdir())
            if not args.overwrite and any(item.casefold() == name.casefold() for item in existing):
                print("skip (exists): %s" % name)
                continue
            if create_only_supported:
                cleaned, saved, status = storyboard.save_storyboard(
                    library_dir, cleaned, create_only=not args.overwrite)
            else:
                cleaned, saved, status = storyboard.save_storyboard(library_dir, cleaned)
            print("%s: %s -> %s" % (status, cleaned["name"], saved))
        except FileExistsError as exc:
            if args.overwrite:
                failures += 1
                print("failed: %s: %s" % (path.name, exc), file=sys.stderr)
            else:
                print("skip (exists): %s" % name)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            failures += 1
            print("failed: %s: %s" % (path.name, exc), file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
