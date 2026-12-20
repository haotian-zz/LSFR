"""The weights downloader against a local server: both layouts, a rate limit, a bad file."""

import hashlib
import http.server
import threading

import pytest

from lsfr import checkpoints


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A file server, a three-file manifest and a piece size of 1,000 bytes."""
    monkeypatch.setattr(checkpoints, "PART_BYTES", 1000)
    blobs = {"bge/toy/seed13/selector.safetensors": bytes(range(256)) * 13,      # 3,328 bytes
             "bge/toy/seed42/selector.safetensors": bytes(range(255, -1, -1)) * 9,
             "bge/toy/seed13/calibrator.safetensors": b"calibrator" * 40}        # 400 bytes
    files = [{"path": p, "encoder": "bge", "dataset": "toy", "bytes": len(b),
              "sha256": hashlib.sha256(b).hexdigest()} for p, b in blobs.items()]
    monkeypatch.setattr(checkpoints, "manifest", lambda: {"files": files})
    served, log, refuse = {}, [], []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.lstrip("/")
            log.append(path)
            if refuse and refuse.pop():
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            if path not in served:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(served[path])))
            self.end_headers()
            self.wfile.write(served[path])

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield {"url": f"http://127.0.0.1:{server.server_port}", "blobs": blobs, "served": served,
           "log": log, "refuse": refuse, "root": tmp_path / "checkpoints"}
    server.shutdown()


def in_pieces(blobs, size=1000):
    out = {}
    for path, blob in blobs.items():
        if len(blob) <= size:
            out[path] = blob
            continue
        for i in range(checkpoints.n_parts(len(blob))):
            out[f"{path}.part{i:02d}"] = blob[i * size:(i + 1) * size]
    return out


def test_whole_files(host):
    host["served"].update(host["blobs"])
    checkpoints.download(host["url"], root=host["root"])
    assert checkpoints.verify(root=host["root"]) == []
    assert len(host["log"]) == 3


def test_pieces_are_joined_and_the_layout_is_remembered(host):
    host["served"].update(in_pieces(host["blobs"]))
    checkpoints.download(host["url"] + "/", root=host["root"])
    assert checkpoints.verify(root=host["root"]) == []
    whole_requests = [p for p in host["log"] if p.endswith("selector.safetensors")]
    assert len(whole_requests) == 1          # only the first large file is asked for whole
    assert len(host["log"]) == 1 + 4 + 3 + 1   # probe, 4 pieces, 3 pieces, the small file

    host["log"].clear()
    checkpoints.download(host["url"], root=host["root"])
    assert host["log"] == []                 # intact files are not fetched again


def test_waits_when_the_host_limits_the_rate(host, capsys):
    host["served"].update(in_pieces(host["blobs"]))
    host["refuse"].extend([True, False, False, True])   # popped from the end: 1st and 4th request
    checkpoints.download(host["url"], root=host["root"])
    assert checkpoints.verify(root=host["root"]) == []
    assert capsys.readouterr().out.count("answered 429") == 2


def test_a_corrupt_file_is_rejected(host):
    host["served"].update(host["blobs"])
    host["served"]["bge/toy/seed13/calibrator.safetensors"] = b"x" * 400
    with pytest.raises(RuntimeError, match="checksum"):
        checkpoints.download(host["url"], root=host["root"])
    assert not (host["root"] / "bge/toy/seed13/calibrator.safetensors").exists()


def test_a_missing_small_file_is_an_error(host):
    host["served"].update(in_pieces(host["blobs"]))
    del host["served"]["bge/toy/seed13/calibrator.safetensors"]
    with pytest.raises(Exception) as err:
        checkpoints.download(host["url"], root=host["root"])
    assert getattr(err.value, "code", None) == 404


def test_a_repository_page_is_read_through_its_file_address():
    page = "https://anonymous.4open.science/r/some-id-1A2B"
    files = "https://anonymous.4open.science/api/repo/some-id-1A2B/file"
    assert checkpoints.file_base(page) == files
    assert checkpoints.file_base(page + "/") == files
    assert checkpoints.file_base(files) == files
    assert checkpoints.file_base("http://127.0.0.1:8000/weights/") == "http://127.0.0.1:8000/weights"
    assert checkpoints.file_base("https://example.org/r/mirror") == "https://example.org/r/mirror"

