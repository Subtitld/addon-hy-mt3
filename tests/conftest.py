"""Shared fixtures: the request handler with a stand-in for the engine and the download.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hy_mt3_addon import __main__ as addon  # noqa: E402
from hy_mt3_addon import engine, models  # noqa: E402


class FakeEngine:
    """Records each request and answers with a fixed translation."""

    def __init__(self):
        self.calls: list[tuple[Path, str, dict]] = []
        self.answer = '  Bonjour, le monde  '

    def complete(self, model, message, **kwargs):
        self.calls.append((model, message, kwargs))
        return self.answer


@pytest.fixture
def run(monkeypatch, tmp_path):
    """run(params) -> (frames, fake): one translate.text request through the handler."""
    frames: list[dict] = []
    fake = FakeEngine()
    fetched: list[str] = []

    def ensure(weights, progress, cancel):
        fetched.append(weights.key)
        progress(weights.size, weights.size)
        return tmp_path / weights.file

    monkeypatch.setattr(addon, '_emit', frames.append)
    monkeypatch.setattr(engine, 'complete', fake.complete)
    monkeypatch.setattr(models, 'ensure', ensure)
    for name in ('HY_MT3_MODEL', 'HY_MT3_THREADS'):
        monkeypatch.delenv(name, raising=False)
    fake.fetched = fetched

    def _run(params: dict, cancelled: bool = False):
        state = addon._Request('req-1')
        if cancelled:
            state.cancel.set()
        frames.clear()
        addon._handle_translate(state, params)
        return list(frames), fake
    return _run
