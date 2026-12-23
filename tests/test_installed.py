"""The frozen binary, unpacked from its release archive the way Subtitld installs it.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

$HY_MT3_TEST_BINARY names the binary; without it these tests skip. The
release workflow sets it on every platform, with $HY_MT3_MODEL_FILE pointing
at the 1.8B 4-bit model, so the translations are real: the archive is
unpacked as Subtitld does it (no permission bits but the add-on's own), and
its llama-server must still start. Without a model, the tests that translate
skip.

    HY_MT3_TEST_BINARY=... pytest tests/test_installed.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

BINARY = os.environ.get('HY_MT3_TEST_BINARY', '')
pytestmark = pytest.mark.skipif(not BINARY, reason='HY_MT3_TEST_BINARY is not set')


class Addon:
    """The binary on the protocol, with a watchdog so a hang fails instead of stalling CI."""

    def __init__(self, tmp_path: Path, timeout: float, model: bool = True):
        env = dict(os.environ, SUBTITLD_TEMP_DIR=str(tmp_path))
        if not model:
            # None on the disk, and nowhere to download one from.
            env.pop('HY_MT3_MODEL_FILE', None)
            env.update(SUBTITLD_MODELS_DIR=str(tmp_path / 'models'), HF_ENDPOINT='http://127.0.0.1:9')
        self.proc = subprocess.Popen([BINARY], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=env)
        self.timer = threading.Timer(timeout, self.proc.kill)
        self.timer.start()

    def send(self, frame: dict) -> None:
        self.proc.stdin.write((json.dumps(frame) + '\n').encode())
        self.proc.stdin.flush()

    def read(self) -> dict:
        line = self.proc.stdout.readline()
        assert line, 'the add-on closed its output (crashed or timed out)'
        return json.loads(line)

    def until_terminal(self, req_id: str, on_progress=None) -> dict:
        while True:
            frame = self.read()
            if frame.get('id') != req_id:
                continue
            if frame['type'] in ('result', 'error'):
                return frame
            if on_progress is not None:
                on_progress(frame)

    def close(self) -> int:
        try:
            self.send({'type': 'shutdown'})
        except (BrokenPipeError, OSError):
            pass
        try:
            return self.proc.wait(timeout=15)
        finally:
            self.timer.cancel()
            self.proc.kill()


def test_version():
    out = subprocess.run([BINARY, '--version'], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.startswith('hy-mt3-addon ')


HAVE_MODEL = bool(os.environ.get('HY_MT3_MODEL_FILE'))
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason='HY_MT3_MODEL_FILE is not set')


def test_self_test_runs_the_server():
    out = subprocess.run([BINARY, '--self-test'], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report['ok'] is True and report['runtime'].startswith('llama.cpp ')
    if HAVE_MODEL:
        assert set(report['translations']) == {'fr', 'ja', 'zh'}
        assert 'jeudi' in report['translations']['fr'].lower()


def test_handshake_and_refusals(tmp_path):
    addon = Addon(tmp_path, timeout=120, model=False)
    try:
        hello = addon.read()
        assert hello['type'] == 'hello' and hello['addon'] == 'hy-mt3'
        assert hello['capabilities'][0]['task'] == 'translate.text'
        addon.send({'type': 'ready', 'host': 'test'})
        addon.send({'id': 'a', 'type': 'translate.text', 'params': {'text': 'Hi', 'source': 'en', 'target': 'tlh'}})
        assert addon.until_terminal('a')['code'] == 'unsupported_language'
        addon.send({'id': 'b', 'type': 'translate.text', 'params': {'text': 'Hi', 'source': 'en', 'target': 'en-us'}})
        assert addon.until_terminal('b')['data'] == {'text': 'Hi'}
    finally:
        assert addon.close() == 0


@needs_model
def test_translates_lines_with_glossary_and_context(tmp_path):
    addon = Addon(tmp_path, timeout=600)
    try:
        addon.read()
        addon.send({'id': 'a', 'type': 'translate.text', 'params': {
            'text': 'The meeting moved to Thursday.', 'source': 'en-us', 'target': 'fr', 'options': {}}})
        result = addon.until_terminal('a')
        assert result['type'] == 'result', result
        assert 'jeudi' in result['data']['text'].lower()
        addon.send({'id': 'b', 'type': 'translate.text', 'params': {
            'text': 'Ask the Ministry about it.', 'source': 'en', 'target': 'es',
            'glossary': [{'source': 'Ministry', 'found': 'Ministry', 'targets': ['Secretaría']}],
            'context': {'previous': 'Who signs the permit?', 'next': 'They open at nine.'}}})
        result = addon.until_terminal('b')
        assert result['type'] == 'result' and 'Secretaría' in result['data']['text'], result
    finally:
        assert addon.close() == 0


@needs_model
def test_no_server_is_left_running_after_shutdown(tmp_path):
    addon = Addon(tmp_path, timeout=300)
    try:
        addon.read()
        addon.send({'id': 'a', 'type': 'translate.text', 'params': {
            'text': 'One line, to start the server.', 'source': 'en', 'target': 'de'}})
        assert addon.until_terminal('a')['type'] == 'result'
    finally:
        assert addon.close() == 0
    import time
    # The server's own path: under _internal/ in the frozen bundles, app/ on Haiku.
    server = str(next(Path(BINARY).parent.rglob('llama-server')).resolve()) if os.name != 'nt' else ''
    for _ in range(30):
        if os.name == 'nt':
            running = 'llama-server.exe' in subprocess.run(['tasklist'], capture_output=True, text=True).stdout
        else:
            # Haiku's ps has no -e/-o, and lists every team's command line by itself.
            listing = subprocess.run(['ps'] if sys.platform.startswith('haiku') else ['ps', '-eo', 'args'],
                                     capture_output=True, text=True, check=True).stdout
            assert 'ps' in listing
            running = server in listing or (sys.platform.startswith('haiku') and 'llama-server' in listing)
        if not running:
            break
        time.sleep(0.2)
    assert not running, 'llama-server outlived the add-on'
