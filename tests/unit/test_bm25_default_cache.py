import hashlib
import errno
import json
import os
import sys
from pathlib import Path

import pytest
import requests

from pinecone_text.sparse import BM25Encoder
from pinecone_text.sparse import bm25_encoder

PARAMS = {
    "avgdl": 5.5,
    "n_docs": 3,
    "doc_freq": {"indices": [1, 2], "values": [1.0, 2.0]},
    "b": 0.75,
    "k1": 1.2,
    "lower_case": True,
    "remove_punctuation": True,
    "remove_stopwords": False,
    "stem": True,
    "language": "english",
}
PAYLOAD = json.dumps(PARAMS).encode()
FILE_NAME = "msmarco_bm25_params_v4_0_0.json"
TEMP_CACHE = bm25_encoder._temp_cache_dir().name


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=8192):
        for i in range(0, len(self.payload), chunk_size):
            yield self.payload[i : i + chunk_size]


@pytest.fixture
def downloads(monkeypatch, tmp_path):
    """Fake the network and point the cache at a temp dir; returns the list of requested URLs"""
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(PAYLOAD)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(
        bm25_encoder, "_DEFAULT_PARAMS_SHA256", hashlib.sha256(PAYLOAD).hexdigest()
    )
    monkeypatch.setattr(bm25_encoder, "_DEFAULT_PARAMS_SIZE", len(PAYLOAD))
    monkeypatch.setenv("PINECONE_TEXT_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(
        bm25_encoder.tempfile, "gettempdir", lambda: str(tmp_path / "tmp")
    )
    return calls


class TestBM25DefaultCache:
    def test_first_call_downloads_and_caches(self, downloads, tmp_path):
        bm25 = BM25Encoder.default()

        assert bm25.get_params()["n_docs"] == 3
        assert len(downloads) == 1
        assert (tmp_path / "cache" / FILE_NAME).read_bytes() == PAYLOAD
        assert os.listdir(tmp_path / "cache") == [FILE_NAME]

    def test_second_call_uses_cache(self, downloads):
        BM25Encoder.default()
        bm25 = BM25Encoder.default()

        assert bm25.get_params()["n_docs"] == 3
        assert len(downloads) == 1

    def test_corrupted_cache_is_redownloaded(self, downloads, tmp_path):
        BM25Encoder.default()
        cached = tmp_path / "cache" / FILE_NAME
        cached.write_bytes(b"x" * len(PAYLOAD))

        bm25 = BM25Encoder.default()

        assert bm25.get_params()["n_docs"] == 3
        assert len(downloads) == 2
        assert cached.read_bytes() == PAYLOAD

    def test_truncated_cache_is_redownloaded(self, downloads, tmp_path):
        BM25Encoder.default()
        cached = tmp_path / "cache" / FILE_NAME
        cached.write_bytes(PAYLOAD[:10])

        BM25Encoder.default()

        assert len(downloads) == 2
        assert cached.read_bytes() == PAYLOAD

    def test_xdg_cache_home(self, downloads, monkeypatch, tmp_path):
        monkeypatch.delenv("PINECONE_TEXT_CACHE_DIR")
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

        BM25Encoder.default()

        assert (tmp_path / "xdg" / "pinecone_text" / FILE_NAME).exists()

    def test_unwritable_cache_dir_falls_back_to_temp_dir_cache(
        self, downloads, monkeypatch, tmp_path
    ):
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("")
        monkeypatch.setenv("PINECONE_TEXT_CACHE_DIR", str(blocker / "cache"))

        bm25 = BM25Encoder.default()

        assert bm25.get_params()["n_docs"] == 3
        assert (tmp_path / "tmp" / TEMP_CACHE / FILE_NAME).exists()

    def test_no_writable_location_still_works(self, downloads, monkeypatch, tmp_path):
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("")
        monkeypatch.setattr(
            bm25_encoder,
            "_cache_dirs",
            lambda: [blocker / "a", blocker / "b"],
        )

        first = BM25Encoder.default()
        second = BM25Encoder.default()

        assert first.get_params()["n_docs"] == 3
        assert second.get_params()["n_docs"] == 3
        assert len(downloads) == 2

    def test_hash_mismatch_warns_loads_and_does_not_cache(
        self, downloads, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(bm25_encoder, "_DEFAULT_PARAMS_SHA256", "0" * 64)

        with pytest.warns(UserWarning, match="checksum"):
            bm25 = BM25Encoder.default()

        assert bm25.get_params()["n_docs"] == 3
        assert os.listdir(tmp_path / "cache") == []

    def test_download_error_propagates(self, downloads, monkeypatch, tmp_path):
        def failing_get(url, **kwargs):
            raise requests.ConnectionError("network down")

        monkeypatch.setattr(requests, "get", failing_get)

        with pytest.raises(requests.ConnectionError):
            BM25Encoder.default()

        assert os.listdir(tmp_path / "cache") == []

    def test_unresolvable_home_falls_back_to_temp_dir_cache(
        self, downloads, monkeypatch, tmp_path
    ):
        def no_home():
            raise RuntimeError("Could not determine home directory.")

        monkeypatch.delenv("PINECONE_TEXT_CACHE_DIR")
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.setattr(Path, "home", no_home)

        bm25 = BM25Encoder.default()

        assert bm25.get_params()["n_docs"] == 3
        assert (tmp_path / "tmp" / TEMP_CACHE / FILE_NAME).exists()

    def test_temp_file_cleanup_failure_is_ignored(self, downloads, monkeypatch):
        def failing_remove(path):
            raise PermissionError("cannot remove")

        monkeypatch.setattr(bm25_encoder.os, "remove", failing_remove)

        assert BM25Encoder.default().get_params()["n_docs"] == 3

    def test_disk_full_on_close_falls_back(self, downloads, monkeypatch, tmp_path):
        real_fdopen = os.fdopen

        class FullDiskFile:
            def __init__(self, f):
                self.f = f

            def write(self, data):
                return self.f.write(data)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.f.close()
                raise OSError(errno.ENOSPC, "No space left on device")

        def fdopen(fd, mode="r", *args, **kwargs):
            f = real_fdopen(fd, mode, *args, **kwargs)
            return FullDiskFile(f) if mode == "wb" else f

        monkeypatch.setattr(bm25_encoder.os, "fdopen", fdopen)

        bm25 = BM25Encoder.default()

        assert bm25.get_params()["n_docs"] == 3
        assert os.listdir(tmp_path / "cache") == []

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
    def test_shared_temp_cache_dir_is_not_used(self, downloads, monkeypatch, tmp_path):
        monkeypatch.setenv("PINECONE_TEXT_CACHE_DIR", str(tmp_path / "missing" / "x"))
        (tmp_path / "missing").write_text("")
        shared = tmp_path / "tmp" / TEMP_CACHE
        shared.mkdir()
        shared.chmod(0o777)

        bm25 = BM25Encoder.default()

        assert bm25.get_params()["n_docs"] == 3
        assert os.listdir(shared) == []

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
    def test_symlinked_temp_cache_dir_is_not_used(
        self, downloads, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("PINECONE_TEXT_CACHE_DIR", str(tmp_path / "missing" / "x"))
        (tmp_path / "missing").write_text("")
        target = tmp_path / "elsewhere"
        target.mkdir(mode=0o700)
        (tmp_path / "tmp" / TEMP_CACHE).symlink_to(target)

        bm25 = BM25Encoder.default()

        assert bm25.get_params()["n_docs"] == 3
        assert os.listdir(target) == []
