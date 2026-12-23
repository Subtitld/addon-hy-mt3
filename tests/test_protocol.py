"""The translate.text handler, with a stand-in for the engine.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from hy_mt3_addon import spec

REPO = Path(__file__).resolve().parents[1]


def _terminal(frames):
    terminal = [f for f in frames if f.get('type') in ('result', 'error')]
    assert len(terminal) == 1, frames
    return terminal[0]


def test_a_line_is_translated_with_the_default_model(run):
    frames, fake = run({'text': ' Hello, world ', 'source': 'en-us', 'target': 'fr', 'options': {}})
    result = _terminal(frames)
    assert result == {'id': 'req-1', 'type': 'result', 'data': {'text': 'Bonjour, le monde'}}
    model, message, kwargs = fake.calls[-1]
    assert model.name == 'Hy-MT3-1.8B-Q4_K_M.gguf' and kwargs == {'threads': 0}
    assert message.startswith('Translate the following text into French.') and message.endswith('\n\nHello, world')
    assert fake.fetched == ['1.8b-q4']
    progress = [f for f in frames if f['type'] == 'progress']
    assert progress and 'Downloading' in progress[-1]['message']


def test_options_pick_the_model_and_threads(run, monkeypatch):
    _frames, fake = run({'text': 'Hi', 'source': 'en', 'target': 'de', 'options': {'model': '7b-q4', 'threads': '3'}})
    assert fake.calls[-1][0].name == 'Hy-MT3-7B-Q4_K_M.gguf' and fake.calls[-1][2]['threads'] == 3
    monkeypatch.setenv('HY_MT3_MODEL', '1.8b-q8')
    monkeypatch.setenv('HY_MT3_THREADS', '5')
    _frames, fake = run({'text': 'Hi', 'source': 'en', 'target': 'de'})
    assert fake.calls[-1][0].name == 'Hy-MT3-1.8B-Q8_0.gguf' and fake.calls[-1][2]['threads'] == 5
    _frames, fake = run({'text': 'Hi', 'source': 'en', 'target': 'de', 'options': {'model': 'huge'}})
    assert fake.calls[-1][0].name == 'Hy-MT3-1.8B-Q4_K_M.gguf'


def test_chinese_lines_get_the_chinese_prompt(run):
    _frames, fake = run({'text': '今天天气真好。', 'source': 'zh-cn', 'target': 'en-gb'})
    assert fake.calls[-1][1] == '将以下文本翻译为英式英语，注意只需要输出翻译后的结果，不要额外解释：\n\n今天天气真好。'
    _frames, fake = run({'text': 'Hi', 'source': 'en', 'target': 'zh-TW'})
    assert '翻译为繁体中文' in fake.calls[-1][1]


def test_glossary_and_context_go_into_the_prompt(run):
    params = {'text': 'Ask Kim at the Ministry.', 'source': 'en', 'target': 'pt-br',
              'glossary': [{'source': 'Ministry', 'found': 'Ministry', 'targets': ['Ministério', 'Pasta']},
                           {'source': 'nothing', 'found': 'x', 'targets': []}],
              'context': {'previous': 'Where is the file?', 'next': 'She will know.'}}
    _frames, fake = run(params)
    message = fake.calls[-1][1]
    assert message.startswith('Reference the following translations:\nMinistry translates to Ministério\n\n')
    assert 'x translates' not in message
    assert ('[Background Information]\nPrevious subtitle: "Where is the file?"\n'
            'Next subtitle: "She will know."\n\n') in message
    assert 'Translate ONLY the source text' in message
    assert 'into Brazilian Portuguese' in message and message.endswith('[Source Text]\nAsk Kim at the Ministry.')


def test_a_neighbour_translated_too_is_asked_again_without_context(run, monkeypatch):
    from hy_mt3_addon import engine
    asked = []

    def leaky(model, message, **kwargs):
        asked.append(message)
        return 'Eles negaram. Vamos vender a casa.' if 'Background' in message else 'Eles negaram.'

    params = {'text': 'They turned us down.', 'source': 'en', 'target': 'pt-br',
              'context': {'previous': '', 'next': 'We have to sell the house.'}}
    run(params)
    monkeypatch.setattr(engine, 'complete', leaky)
    assert _terminal(run(params)[0])['data']['text'] == 'Eles negaram.'
    assert len(asked) == 2 and 'Background' not in asked[1]


def test_subtitlds_own_mandarin_codes(run):
    for code, name in (('cmn-hans-cn', '中文'), ('cmn-hans-hk', '中文'), ('cmn-hant-tw', '繁体中文'),
                       ('yue-hant-hk', '粤语')):
        _frames, fake = run({'text': 'Hi', 'source': 'en-us', 'target': code})
        assert f'翻译为{name}，' in fake.calls[-1][1], code


def test_unsupported_and_same_languages(run):
    error = _terminal(run({'text': 'Hi', 'source': 'en', 'target': 'tlh'})[0])
    assert error['code'] == 'unsupported_language'
    frames, fake = run({'text': 'Hello', 'source': 'en-us', 'target': 'en-us'})
    assert _terminal(frames)['data'] == {'text': 'Hello'} and not fake.calls
    # A plain language is any of its regions.
    for source, target in (('en', 'en-us'), ('en_US', 'en'), ('pt', 'pt-br'), ('zh', 'cmn-hans-cn'), ('es-es', 'es-ar')):
        frames, fake = run({'text': 'Hello', 'source': source, 'target': target})
        assert _terminal(frames)['data'] == {'text': 'Hello'} and not fake.calls, (source, target)
    frames, fake = run({'text': '   ', 'source': 'en', 'target': 'fr'})
    assert _terminal(frames)['data'] == {'text': ''} and not fake.calls
    # An unknown source still translates: the prompt never names it.
    frames, fake = run({'text': 'Hi', 'source': 'xx', 'target': 'fr'})
    assert _terminal(frames)['type'] == 'result' and fake.calls


def test_named_regions_of_one_language_are_translated(run):
    pairs = (('en-gb', 'en-us'), ('pt-pt', 'pt-br'), ('es-es', 'es-mx'), ('zh', 'cmn-hant-tw'))
    for count, (source, target) in enumerate(pairs, 1):
        _frames, fake = run({'text': 'Hello', 'source': source, 'target': target})
        assert len(fake.calls) == count, (source, target)


def test_two_line_subtitles_keep_their_break_and_one_liners_stay_one(run):
    frames, fake = run({'text': 'One\ntwo', 'source': 'en', 'target': 'fr'})
    fake.answer = 'Un\ndeux'
    frames, fake = run({'text': 'One\ntwo', 'source': 'en', 'target': 'fr'})
    assert _terminal(frames)['data']['text'] == 'Un\ndeux'
    fake.answer = 'Un\ndeux'
    frames, fake = run({'text': 'One two', 'source': 'en', 'target': 'fr'})
    assert _terminal(frames)['data']['text'] == 'Un deux'


def test_a_cancelled_request_translates_nothing(run):
    frames, fake = run({'text': 'Hi', 'source': 'en', 'target': 'fr'}, cancelled=True)
    assert _terminal(frames)['code'] == 'cancelled' and not fake.calls


def test_engine_and_download_failures_are_reported(run, monkeypatch):
    from hy_mt3_addon import engine, models

    def broken(*args, **kwargs):
        raise engine.EngineError('llama-server stopped (exit 1)')

    monkeypatch.setattr(engine, 'complete', broken)
    error = _terminal(run({'text': 'Hi', 'source': 'en', 'target': 'fr'})[0])
    assert error['code'] == 'internal' and 'stopped' in error['message'] and error['retryable'] is True

    def offline(*args, **kwargs):
        raise models.DownloadError('Hy-MT3-1.8B-Q4_K_M.gguf: Name or service not known')

    monkeypatch.setattr(models, 'ensure', offline)
    error = _terminal(run({'text': 'Hi', 'source': 'en', 'target': 'fr'})[0])
    assert 'could not be downloaded' in error['message'] and error['retryable'] is True


def test_the_process_says_hello_and_leaves_on_shutdown():
    env = dict(os.environ, PYTHONPATH=str(REPO))
    proc = subprocess.Popen([sys.executable, '-m', 'hy_mt3_addon'], cwd=REPO, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        hello = json.loads(proc.stdout.readline())
        proc.stdin.write(b'{"type":"ready","host":"test"}\n')
        proc.stdin.write(b'{"id":"x","type":"asr.transcribe","params":{}}\n')
        proc.stdin.flush()
        error = json.loads(proc.stdout.readline())
        proc.stdin.write(b'{"type":"shutdown"}\n')
        proc.stdin.flush()
        assert proc.wait(timeout=20) == 0
    finally:
        proc.kill()
    assert hello['type'] == 'hello' and hello['addon'] == 'hy-mt3'
    capability = hello['capabilities'][0]
    assert capability['task'] == 'translate.text' and capability['features'] == ['glossary', 'context']
    assert capability['languages'] == spec.manifest_languages() and len(capability['languages']) == 103
    assert error['code'] == 'bad_params'
