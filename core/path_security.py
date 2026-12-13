"""Resolve workflow paths against local ComfyUI settings, never workflow grants."""
import json
import os
import stat
from pathlib import Path


def _roots():
    import folder_paths as fp

    base = Path(fp.base_path).resolve()
    roots = {}
    for key in ("input", "output", "temp"):
        getter = getattr(fp, f"get_{key}_directory", None)
        roots[key] = Path(getter() if getter else base / key).resolve()
    extra = []
    config = base / "mie_paths.json"
    if config.is_file():
        entries = json.loads(config.read_text(encoding="utf-8-sig"))["writable_dirs"]
        if not isinstance(entries, list):
            raise ValueError("mie_paths.json needs a list of writable_dirs")
        for entry in entries:
            root = Path(entry)
            if not root.is_absolute() or not root.is_dir():
                raise ValueError("Configure existing absolute directories in mie_paths.json")
            extra.append(root.resolve())
    return base, roots, extra


def _within(path, root):
    return path == root or root in path.parents


def checked_path(value, *, write=False, directory=False):
    """Allow only descendants of trusted roots. Never return a root as a file."""
    base, roots, extra = _roots()
    raw = str(value).strip()
    path = Path(raw)
    if not raw or ".." in path.parts or (path.anchor and not path.is_absolute()):
        raise ValueError(f"Invalid MieNodes path: {raw!r}")
    if os.name == "nt":
        if path.drive.startswith("\\\\") or any(
            ":" in part or part.endswith((" ", ".")) or Path(part).is_reserved()
            for part in path.parts if part != path.anchor
        ):
            raise ValueError(f"Invalid Windows path: {raw!r}")
    if not path.is_absolute():
        if path.parts and path.parts[0] in roots:
            path = roots[path.parts[0]].joinpath(*path.parts[1:])
        else:
            path = base / path
    # Reject links inside a root, including Windows junctions and dangling links.
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Linked paths are not allowed: {path}")
    path = path.resolve()
    allowed = [roots["output"], roots["temp"], *extra]
    if not write:
        allowed.append(roots["input"])
    if not any(root.parent != root and not _within(base, root) and _within(path, root)
               for root in allowed):
        raise ValueError(f"Outside permitted MieNodes directories: {path}")
    if write and _within(path, roots["input"]):
        raise ValueError(f"Input is read-only: {path}")
    if not directory and any(_within(root, path) for root in [*roots.values(), *extra]):
        raise ValueError(f"Protected directory: {path}")
    if write and path.is_file() and path.stat().st_nlink > 1:
        raise ValueError(f"Refusing to overwrite a hard link: {path}")
    return path
