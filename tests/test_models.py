"""Downloads: resumed, checked by sha256, against a local server.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import hashlib
import http.server
import threading
from dataclasses import replace

import pytest

from hy_mt3_addon import models, spec

BODY = bytes(range(256)) * 4096   # 1 MiB


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        start = 0
        if self.headers.get('Range'):
            start = int(self.headers['Range'].split('=')[1].rstrip('-'))
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header('Content-Length', str(len(BODY) - start))
        self.end_headers()
        self.wfile.write(BODY[start:])

    def log_message(self, *args):
        pass


@pytest.fixture
def server(monkeypatch, tmp_path):
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv('HF_ENDPOINT', f'http://127.0.0.1:{httpd.server_address[1]}')
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path))
    monkeypatch.delenv('HY_MT3_MODEL_FILE', raising=False)
    yield
    httpd.shutdown()


def _weights(**changes):
    fields = {'size': len(BODY), 'sha256': hashlib.sha256(BODY).hexdigest(), **changes}
    return replace(spec.MODELS[0], **fields)


def test_a_download_resumes_and_is_kept(server, tmp_path):
    weights = _weights()
    path = models.model_path(weights)
    path.parent.mkdir(parents=True)
    path.with_name(path.name + '.part').write_bytes(BODY[:1000])
    seen = []
    assert models.ensure(weights, lambda done, total: seen.append(done), lambda: False) == path
    assert path.read_bytes() == BODY and seen[0] == 1000 and seen[-1] == len(BODY)
    assert models.present(weights)
    assert models.ensure(weights, lambda *a: pytest.fail('downloaded again'), lambda: False) == path


def test_a_bad_download_is_thrown_away(server):
    weights = _weights(sha256='0' * 64)
    with pytest.raises(models.DownloadError, match='sha256'):
        models.ensure(weights, lambda *a: None, lambda: False)
    assert not models.model_path(weights).exists()


def test_a_cancel_stops_it(server):
    with pytest.raises(models.Cancelled):
        models.ensure(_weights(), lambda *a: None, lambda: True)


def test_a_file_of_ones_own(monkeypatch, tmp_path):
    own = tmp_path / 'mine.gguf'
    monkeypatch.setenv('HY_MT3_MODEL_FILE', str(own))
    with pytest.raises(models.DownloadError):
        models.ensure(spec.MODELS[0], lambda *a: None, lambda: False)
    own.write_bytes(b'x')
    assert models.ensure(spec.MODELS[0], lambda *a: None, lambda: False) == own
