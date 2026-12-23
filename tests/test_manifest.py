"""manifest.json agrees with the code: languages, settings, version, models.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from hy_mt3_addon import __main__ as addon
from hy_mt3_addon import __version__, prompt, spec

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / 'manifest.json').read_text(encoding='utf-8'))
FIELDS = {field['key']: field for field in MANIFEST['config_schema']['fields']}


def test_identity_and_version():
    assert MANIFEST['id'] == 'hy-mt3'
    assert MANIFEST['executable'] == 'bin/hy-mt3-addon'
    assert MANIFEST['tasks'] == ['translate.text'] and MANIFEST['features'] == ['glossary', 'context']
    assert MANIFEST['platforms'] == ['linux', 'macos', 'windows', 'haiku']
    pyproject = (REPO / 'pyproject.toml').read_text(encoding='utf-8')
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == __version__
    assert MANIFEST['version'] == __version__ == addon.ADDON_VERSION


def test_languages_match_the_code():
    assert MANIFEST['languages'] == spec.manifest_languages()
    assert len(spec.LANGUAGES) == 102
    for code in MANIFEST['languages']:
        assert prompt.resolve(code).code == code
    for alias, code in spec.ALIASES.items():
        assert code in spec.LANGUAGES, alias
    for tag, (english, chinese) in spec.REGIONS.items():
        assert prompt.resolve(tag).english == english


def test_every_setting_the_code_reads_is_declared():
    assert set(addon._options()) == set(FIELDS)


def test_the_model_choice_matches_the_models():
    field = FIELDS['model']
    assert [o['value'] for o in field['options']] == [m.key for m in spec.MODELS]
    assert field['default'] == spec.DEFAULT_MODEL
    listed = {m['id']: m for m in MANIFEST['models']}
    for weights in spec.MODELS:
        model = listed[weights.key]
        assert model['repo'] == weights.repo and model['revision'] == weights.revision
        assert model['bundled'] is False and model['license'] == 'Apache-2.0'
        assert model['default'] == (weights.key == spec.DEFAULT_MODEL)
    assert MANIFEST['compute'] == 'cpu' and 'accelerators' not in MANIFEST


def test_threads_are_held_to_range(monkeypatch):
    field = FIELDS['threads']
    assert field['min'] <= field['default'] <= field['max']
    monkeypatch.setenv('HY_MT3_THREADS', '9999')
    assert addon._options()['threads'] == field['max']
    monkeypatch.setenv('HY_MT3_THREADS', '-3')
    assert addon._options()['threads'] == field['min']
