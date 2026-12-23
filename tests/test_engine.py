"""llama-server as built by tools/build_native.py, with a real Hy-MT3 model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Needs build/assets/ (run tools/build_native.py first). The translations need
the 1.8B 4-bit model: $HY_MT3_MODEL_FILE, or the one in the model cache;
without it they are skipped.
"""

from __future__ import annotations

import pytest

from hy_mt3_addon import engine, models, prompt, spec

WEIGHTS = spec.BY_KEY[spec.DEFAULT_MODEL]


def _model():
    if not models.present(WEIGHTS):
        pytest.skip('no Hy-MT3 model here: set HY_MT3_MODEL_FILE')
    return models.model_path(WEIGHTS)


@pytest.fixture(scope='module', autouse=True)
def server():
    yield
    engine.stop()


def _translate(text, source, target, **hints):
    message = prompt.build(text, prompt.resolve(source), prompt.resolve(target), **hints)
    return prompt.clean(engine.complete(_model(), message), text)


def test_the_runtime_is_there():
    assert engine.server_path().is_file()
    assert engine.runtime_version().startswith('llama.cpp ')


def test_translates_between_languages():
    french = _translate('The meeting moved to Thursday.', 'en', 'fr').lower()
    assert 'jeudi' in french and 'réunion' in french
    assert 'Thursday' in _translate('A reunião passou para quinta-feira.', 'pt-br', 'en')
    chinese = _translate('Good morning, everyone.', 'en', 'zh')
    assert any('\u4e00' <= ch <= '\u9fff' for ch in chinese)
    assert 'morning' in _translate('大家早上好。', 'zh', 'en').lower()


def test_follows_the_glossary():
    out = _translate('Ask the Ministry about it.', 'en', 'es',
                     glossary=[{'source': 'Ministry', 'found': 'Ministry', 'targets': ['Secretaría']}])
    assert 'Secretaría' in out


def test_context_is_read_but_not_translated():
    context = {'previous': 'Did you talk to the bank?', 'next': 'So we have to sell the house.'}
    out = _translate('They turned us down.', 'en', 'pt-br', context=context)
    assert out and 'casa' not in out.lower()


def test_the_server_is_reused_and_restarts_after_it_stops():
    first = engine.start(_model())
    assert engine.start(_model()) is first
    first.process.kill()
    first.process.wait()
    assert _translate('Back again.', 'en', 'de')
    assert engine.start(_model()) is not first


def test_a_server_without_permission_bits_is_made_executable(tmp_path, monkeypatch):
    import os
    import shutil
    import sys
    if sys.platform == 'win32':
        pytest.skip('no permission bits on Windows')
    model = _model()
    engine.stop()
    copy = tmp_path / 'assets'
    shutil.copytree(engine.assets_dir(), copy)
    binary = copy / 'llama' / engine.SERVER
    binary.chmod(0o644)
    monkeypatch.setenv('HY_MT3_ASSETS', str(copy))
    assert engine.complete(model, prompt.build('Yes.', None, prompt.resolve('fr')))
    assert os.access(binary, os.X_OK)
    engine.stop()


def test_a_server_started_from_a_finished_thread_keeps_running():
    """Linux's parent-death signal follows the thread that started the server, not the process."""
    import threading
    import time
    model = _model()
    engine.stop()
    worker = threading.Thread(target=lambda: engine.start(model))
    worker.start()
    worker.join()
    time.sleep(0.5)
    assert _translate('Still answering.', 'en', 'it')
