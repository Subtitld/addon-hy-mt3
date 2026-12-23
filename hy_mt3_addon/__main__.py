"""Hy-MT3 add-on for Subtitld — JSON-line protocol entry point.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use this file except in compliance with the License. You may obtain a copy of
the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
applicable law or agreed to in writing, software distributed under the License
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.

What this add-on is
-------------------
Translation with Tencent's Hy-MT3 (Apache-2.0), 102 languages, run by
llama.cpp's server (see engine.py). Serves `translate.text`. The model
downloads once, the first time a line is translated with it (models.py);
after that nothing leaves the machine.

Wire format
-----------
One JSON object per line on stdin/stdout. Stderr is free-form logging, which
the host prefixes with `[addon:hy-mt3]` and surfaces.

  host -> add-on : {"id", "type": "translate.text",
                    "params": {"text", "source", "target", "options",
                               "glossary"?, "context"?}}
  add-on -> host : {"id", "type": "progress", "value", "message"}  (download)
                   {"id", "type": "result", "data": {"text"}}

The manifest lists the `glossary` and `context` features: the glossary's
terms in the line go into Tencent's terminology prompt, and the subtitles
around it into its background-information prompt (prompt.py).

Options (the host sets them from Configure as HY_MT3_<KEY>, and sends them in
`options` too)
--------------------------------------------------------------------------
model, threads.

Limits
------
One line at a time. A line takes a second or two on a CPU with the 1.8B
model, so a cancel that comes during it takes effect when it is done; one
that comes during the download stops it.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import signal
import sys
import threading
import time
import traceback

from hy_mt3_addon import ADDON_ID, PROTOCOL_VERSION, __version__
from hy_mt3_addon import engine, models, prompt, spec, tls

ADDON_VERSION = __version__

ERR_UNSUPPORTED_LANGUAGE = 'unsupported_language'
ERR_BAD_PARAMS = 'bad_params'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'

log = logging.getLogger('hy_mt3_addon')


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`: native code may write to
    fd 1 directly. Falls back to the
    Python-level swap if the fd dance fails.
    """
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd = os.dup(0)
        out_fd = os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN = sys.stdin.buffer
        _PROTO_OUT = sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')  # stray input() -> EOFError
    sys.stdout = sys.stderr                        # stray print() -> the log


def _emit(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def _emit_progress(req_id: str, value: float, message: str = '') -> None:
    _emit({'id': req_id, 'type': 'progress',
           'value': max(0.0, min(1.0, float(value))), 'message': message})


def _emit_result(req_id: str, data: dict) -> None:
    _emit({'id': req_id, 'type': 'result', 'data': data})


def _emit_error(req_id: str, code: str, message: str, retryable: bool = False) -> None:
    _emit({'id': req_id, 'type': 'error', 'code': code,
           'message': message, 'retryable': retryable})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _env(*names: str) -> str:
    """First non-empty value among `names`, stripped. '' when none are set."""
    for name in names:
        value = (os.environ.get(name) or '').strip()
        if value:
            return value
    return ''


def _env_number(name: str, default: float, low: float, high: float) -> float:
    raw = _env(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        log.warning('%s=%r is not a number; using %s', name, raw, default)
        value = default
    return max(low, min(high, value))


def _options(params: dict | None = None) -> dict:
    """The options: the request's own, else the environment's, else the defaults."""
    sent = (params or {}).get('options') if isinstance(params, dict) else None
    sent = sent if isinstance(sent, dict) else {}
    model = str(sent.get('model') or _env('HY_MT3_MODEL') or spec.DEFAULT_MODEL).strip().lower()
    if model not in spec.BY_KEY:
        log.warning('model %r is not one of %s; using %s', model, ', '.join(spec.BY_KEY), spec.DEFAULT_MODEL)
        model = spec.DEFAULT_MODEL
    threads = sent.get('threads')
    try:
        threads = int(threads) if threads not in (None, '') else int(_env_number('HY_MT3_THREADS', 0, 0, 256))
    except (TypeError, ValueError):
        threads = 0
    return {'model': spec.BY_KEY[model], 'threads': max(0, min(256, threads))}


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
_engine_lock = threading.Lock()   # one line at a time


class _Request:
    def __init__(self, req_id: str):
        self.req_id = req_id
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None

    def check(self) -> None:
        if self.cancel.is_set():
            raise engine.Cancelled()


_active: dict[str, _Request] = {}
_active_lock = threading.Lock()


def _download_progress(req_id: str, weights: spec.Weights):
    last = [-1.0]

    def report(done: int, total: int) -> None:
        value = done / total if total else 0.0
        if value - last[0] >= 0.01 or done >= total:
            last[0] = value
            _emit_progress(req_id, value * 0.95,
                           f'Downloading {weights.name}: {done / 2**20:,.0f} of {total / 2**20:,.0f} MB')
    return report


def _handle_translate(state: _Request, params: dict) -> None:
    req_id = state.req_id
    text = str(params.get('text') or '').strip()
    if not text:
        _emit_result(req_id, {'text': ''})
        return
    target = prompt.resolve(params.get('target'))
    if target is None:
        _emit_error(req_id, ERR_UNSUPPORTED_LANGUAGE,
                    f'Hy-MT3 does not translate into {params.get("target")!r}. Pick another translation engine for it.')
        return
    source = prompt.resolve(params.get('source'))
    if prompt.nothing_to_do(params.get('source'), params.get('target')):
        _emit_result(req_id, {'text': text})
        return
    options = _options(params)
    weights = options['model']

    outcome: tuple = ('error', ERR_INTERNAL, 'no outcome', False)
    try:
        state.check()
        with _engine_lock:
            state.check()
            path = models.ensure(weights, _download_progress(req_id, weights), state.cancel.is_set)
            state.check()
            glossary, context = params.get('glossary'), params.get('context')
            started = time.monotonic()
            answer = engine.complete(path, prompt.build(text, source, target, glossary, context),
                                     threads=options['threads'])
            if context and prompt.says_too_much(answer.strip(), text):
                # A neighbour may have been translated too: ask for the line alone.
                state.check()
                log.info('translate %s: more than the line came back; asking without its context', req_id)
                answer = engine.complete(path, prompt.build(text, source, target, glossary),
                                         threads=options['threads'])
            took = time.monotonic() - started
        state.check()
        translated = prompt.clean(answer, text)
        log.info('translate %s: %s -> %s with %s, %d chars in %.2fs',
                 req_id, source.code if source else '?', target.code, weights.key, len(text), took)
        outcome = ('result', {'text': translated})
    except (engine.Cancelled, models.Cancelled):
        log.info('translate %s: cancelled', req_id)
        outcome = ('error', ERR_CANCELLED, 'cancelled', False)
    except models.DownloadError as exc:
        log.warning('translate %s: download failed: %s', req_id, exc)
        outcome = ('error', ERR_INTERNAL, f'{weights.name} could not be downloaded: {exc}', True)
    except engine.EngineError as exc:
        log.warning('translate %s failed: %s', req_id, exc)
        outcome = ('error', ERR_INTERNAL, f'{exc} (the model takes about {weights.ram_gb:g} GB of memory)', True)
    except Exception as exc:  # noqa: BLE001 — every path must end in one terminal frame
        log.exception('translate %s failed', req_id)
        outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)

    if outcome[0] == 'result':
        _emit_result(req_id, outcome[1])
    else:
        _emit_error(req_id, *outcome[1:])


def _spawn(req_id: str, target, *args) -> None:
    state = _Request(req_id)
    with _active_lock:
        _active[req_id] = state

    def _run():
        try:
            target(state, *args)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            _emit_error(req_id, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(req_id, None)

    thread = threading.Thread(target=_run, name=f'hy-mt3-{req_id}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def _send_hello() -> None:
    _emit({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': ADDON_VERSION,
        'capabilities': [{
            'task': 'translate.text',
            'languages': spec.manifest_languages(),
            'features': ['glossary', 'context'],
        }],
    })


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    text = line.decode('utf-8', errors='replace').strip().lstrip('﻿')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError as exc:
        log.warning('malformed frame %r: %s', line[:200], exc)
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        ftype = frame.get('type')

        if ftype == 'shutdown':
            log.info('shutdown requested')
            return 0

        if ftype == 'ready':
            log.info('handshake complete; host=%s host_version=%s',
                     frame.get('host'), frame.get('host_version'))
            continue

        if ftype == 'cancel':
            target = frame.get('target')
            with _active_lock:
                state = _active.get(target) if isinstance(target, str) else None
            if state is not None:
                log.info('cancel %s', target)
                state.cancel.set()
            continue

        if ftype == 'translate.text':
            req_id = frame.get('id')
            params = frame.get('params')
            if not isinstance(req_id, str) or not req_id:
                log.warning('translate.text without id')
                continue
            if params is None:
                params = {}
            if not isinstance(params, dict):
                _emit_error(req_id, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(req_id, _handle_translate, params)
            continue

        # Unknown task: still answer, so the host's future resolves instead of
        # hanging until its timeout.
        req_id = frame.get('id')
        if isinstance(req_id, str) and req_id:
            _emit_error(req_id, ERR_BAD_PARAMS, f'unsupported frame type {ftype!r}')


def _stop_workers(budget_sec: float = 3.5) -> bool:
    """Cancel and join every worker. True when none is left running.

    The host allows 5 s between `shutdown` and SIGTERM, so stay under it.
    """
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget_sec
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(s.thread is not None and s.thread.is_alive() for s in states)


def _self_test() -> int:
    """Start the bundled server and check it answers.

    Without a model, only that llama-server runs on this machine (`--version`);
    with $HY_MT3_MODEL_FILE or a model already in the cache, a line is also
    translated into French, Japanese and Chinese.
    """
    import ssl
    import subprocess
    report = {'ok': True, 'version': ADDON_VERSION, 'runtime': engine.runtime_version(),
              'openssl': ssl.OPENSSL_VERSION, 'server': str(engine.server_path().relative_to(engine.assets_dir())),
              'translations': {}}
    binary = engine.server_path()
    if sys.platform != 'win32' and not os.access(binary, os.X_OK):
        os.chmod(binary, binary.stat().st_mode | 0o755)
    run = subprocess.run([str(binary), '--version'], capture_output=True, text=True, timeout=60,
                         cwd=str(binary.parent), env=engine._child_env())
    report['server_version'] = (run.stdout + run.stderr).strip().splitlines()[-1:] or ['']
    report['ok'] = run.returncode == 0
    weights = _options()['model']
    if report['ok'] and models.present(weights):
        try:
            source = prompt.resolve('en')
            for code in ('fr', 'ja', 'zh'):
                answer = engine.complete(models.model_path(weights),
                                         prompt.build('The meeting moved to Thursday.', source, prompt.resolve(code)))
                report['translations'][code] = prompt.clean(answer, 'x')
                if not report['translations'][code]:
                    report['ok'] = False
        finally:
            engine.stop()
    # ASCII only: a Windows console's code page has no Japanese or Chinese.
    print(json.dumps(report), file=sys.__stdout__, flush=True)
    return 0 if report['ok'] else 1


def _on_terminate(signum, _frame):
    engine.stop()
    sys.exit(128 + signum)


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'hy-mt3-addon {ADDON_VERSION}')
        return 0
    logging.basicConfig(
        level=(_env('HY_MT3_ADDON_LOG_LEVEL') or 'INFO').upper(),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        stream=sys.stderr,
    )
    tls.configure_ca_bundle()
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('hy-mt3-addon %s on %s %s, python %s',
             ADDON_VERSION, platform.system(), platform.machine(), platform.python_version())
    try:
        signal.signal(signal.SIGTERM, _on_terminate)
    except (ValueError, OSError):
        pass

    _send_hello()
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
        rc = 1
    finally:
        _stop_workers()
        engine.stop()
    return rc


if __name__ == '__main__':
    sys.exit(main())
