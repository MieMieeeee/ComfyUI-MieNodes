"""Cache and filesystem contracts for untrusted workflow inputs."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import loop
from core import tensor_store as store


@pytest.fixture
def nodes(tmp_path, monkeypatch):
    for name in ("input", "output", "temp"):
        (tmp_path / name).mkdir()
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(base_path=str(tmp_path)))
    source = Path(__file__).resolve().parents[1] / "nodes/common/general.py"
    spec = importlib.util.spec_from_file_location("mie_pkg.nodes.common.general", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_value_cache_roundtrip(nodes):
    path = "output/cache/test.pkl"
    mask = torch.rand(3, 4).T
    payload = {1: (mask, [mask, None, True, "ok"]), "boxes": np.arange(6).reshape(2, 3),
               "score": np.float32(0.9)}
    nodes.SaveAny().execute(payload, path)
    assert nodes.FileExists().execute(path) == (True,)
    back = nodes.LoadAny().execute(path)[0]
    assert type(back[1]) is tuple and torch.equal(back[1][0], mask)
    assert torch.equal(back[1][1][0], mask) and back[1][1][1:] == [None, True, "ok"]
    np.testing.assert_array_equal(back["boxes"], payload["boxes"])
    assert isinstance(back["score"], np.float32)
    assert nodes.LoadOrCompute().check_lazy_status(path) == []
    assert torch.equal(nodes.LoadOrCompute().execute(path)[0][1][0], mask)


def test_legacy_and_invalid_cache_miss(nodes, tmp_path):
    path = tmp_path / "output/old.pkl"
    for contents in (b"\x80\x04K*.", b"invalid", b""):
        path.write_bytes(contents)
        assert nodes.FileExists().execute(path) == (False,)
        assert nodes.LoadAny().execute(path, fallback=5) == (5,)
        lazy = nodes.LoadOrCompute()
        assert lazy.check_lazy_status(path) == ["value"]
        assert lazy.execute(path, 42) == (42,)
        assert lazy.check_lazy_status(path) == []
        assert lazy.execute(path) == (42,)
        with pytest.raises(TypeError):
            nodes.SaveAny().execute(object(), path)
        assert nodes.LoadAny().execute(path) == (42,)


def test_path_policy(nodes, tmp_path):
    outside = tmp_path / "external"
    outside.mkdir()
    for path in ("input/test.pkl", "output/../file", outside / "test", "output"):
        with pytest.raises(ValueError):
            nodes.SaveAny().execute(1, path)
    with pytest.raises(ValueError):
        loop._resolve_offload_dir({}, str(outside))
    (tmp_path / "mie_paths.json").write_text(json.dumps({"writable_dirs": [str(outside)]}))
    nodes.SaveAny().execute(1, outside / "track.pkl")
    assert nodes.LoadAny().execute(outside / "track.pkl") == (1,)
    assert Path(loop._resolve_offload_dir({}, str(outside))) == outside


def test_copy_delete_scope(nodes, tmp_path):
    source = tmp_path / "input/source.txt"
    source.write_text("data")
    copier = nodes.CopyFiles()
    with pytest.raises(ValueError):
        copier.copy_files("input", "output/copy", "*", True, False)
    copier.copy_files("input", "output/copy", "*", False, False)
    dest = tmp_path / "output/copy/source.txt"
    assert dest.read_text() == "data"
    delete = nodes.DeleteFiles()
    delete.delete_files("output/copy", False)
    delete.delete_files("output/*", False)
    assert dest.exists()
    delete.delete_files("output/copy/*.txt", False)
    assert not dest.exists() and source.exists()
    with pytest.raises(ValueError):
        delete.delete_files("input/source.txt", False)


def test_caption_batch_paths(nodes, tmp_path):
    source = Path(__file__).resolve().parents[1] / "nodes/files/caption_ops.py"
    spec = importlib.util.spec_from_file_location("mie_pkg.nodes.files.caption_ops", source)
    captions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(captions)
    delete = captions.BatchDeleteFiles().batch_delete_files
    with pytest.raises(ValueError):
        delete("input", ".txt", "")
    with pytest.raises(ValueError):
        captions._output("output", "../file.txt")
    file = tmp_path / "output/clip.txt"
    file.write_text("test")
    delete("output", ".txt", "clip")
    assert not file.exists()


def test_link_rejected(nodes, tmp_path):
    linked = tmp_path / "output/link"
    try:
        linked.symlink_to(tmp_path / "input", target_is_directory=True)
    except OSError:
        pytest.skip("No symlink privileges")
    with pytest.raises(ValueError):
        nodes.SaveAny().execute(42, linked / "test.pkl")


def test_reparse_point_rejected_without_symlink_privilege(nodes, tmp_path, monkeypatch):
    import stat
    linked = tmp_path / "output/junction"
    linked.mkdir()
    original = Path.lstat

    def fake_stat(path):
        if path == linked:
            return SimpleNamespace(st_mode=stat.S_IFDIR,
                                   st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return original(path)

    monkeypatch.setattr(Path, "lstat", fake_stat)
    with pytest.raises(ValueError, match="Linked paths"):
        nodes.SaveAny().execute(42, linked / "cache.pkl")


def test_shard_manifest_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SHARD_FILE_CAP_BYTES", 16)
    path = Path(store.save_tensor(torch.ones(4, 4), tmp_path / "image.pt"))
    marker = path / "meta.json"
    meta = json.loads(marker.read_text())
    extra = path / "keep.txt"
    extra.write_text("keep")
    with pytest.raises(ValueError):
        store.remove_old_shards(path)
    assert extra.exists()
    for filename in ("../other.pt", str(extra), "part_00001.pt", "part_00000.bin"):
        meta["parts"][0]["file"] = filename
        marker.write_text(json.dumps(meta))
        assert not store.is_complete_shard_dir(path)
        with pytest.raises(store.CorruptShardError):
            store.load_tensor(path)
        with pytest.raises(store.CorruptShardError):
            list(store.iter_parts(path))


def test_only_tensor_archives(tmp_path, monkeypatch):
    path = tmp_path / "invalid.pt"
    path.write_bytes(b"unsupported")
    with pytest.raises(store.CorruptShardError):
        store.load_tensor(path)
    torch.save(torch.zeros(1), path)
    original = torch.load

    def restricted(*args, **kwargs):
        assert kwargs.get("weights_only") is True
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", restricted)
    assert store.load_tensor(path).item() == 0
