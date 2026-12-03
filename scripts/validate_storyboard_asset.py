"""Validate an external storyboard without importing ComfyUI, torch or the plugin."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from mie_craft.script import contract, review


def check_locked_input(payload, asset, request):
    if not isinstance(request, dict) or request.get("mode") != "script":
        raise ValueError("--locked-input expects the original mode=script request")
    header, events = request.get("asset_header"), request.get("locked_events")
    if not isinstance(header, dict) or not isinstance(events, list) or not events:
        raise ValueError("locked request must contain asset_header and locked_events")
    actual = [event for shot in asset["shots"] for event in shot["events"]]
    if actual != events:
        raise ValueError("compiled events differ from locked_events in the original request")
    for key, value in header.items():
        if key not in payload or payload[key] != value:
            raise ValueError("locked asset_header field changed: " + key)
    required = request.get("required_shot_count")
    if required is not None and (type(required) is not int or len(asset["shots"]) != required):
        raise ValueError("required_shot_count in the locked request was not honored")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("--output", type=Path, help="write canonical asset to this file")
    parser.add_argument("--locked-input", type=Path, help="check against the original mode=script request JSON")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.asset.read_text(encoding="utf-8-sig"))
        asset = contract.validate_v2(payload)
        if args.locked_input:
            request = json.loads(args.locked_input.read_text(encoding="utf-8-sig"))
            check_locked_input(payload, asset, request)
        grounding_check = getattr(review, "check_execution_grounding", None)
        if grounding_check is not None:
            grounding_check(asset)
        frames = contract.allocate_frames(asset)
        seconds = (sum(frames) - asset["continuation_overlap_frames"] * (len(frames) - 1)) / 24
        warnings = contract.storyboard_warnings(asset)
        if args.output:
            args.output.write_text(json.dumps(asset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"valid": True, "name": asset["name"], "roles": len(asset["roles"]),
                          "shots": len(frames), "frames": frames, "delivered_seconds": seconds,
                          "continuation_overlap_frames": asset["continuation_overlap_frames"],
                          "execution_grounding_checked": grounding_check is not None,
                          "locked_input_checked": args.locked_input is not None,
                          "warnings": warnings},
                         ensure_ascii=False))
        return 0
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print("Invalid storyboard asset: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
