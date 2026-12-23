"""The models' weights: fetched on first use, checked, kept in the host's model cache.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

spec.MODELS says where each comes from: Tencent's GGUF repositories on
Hugging Face, at a pinned revision. A model is fetched the first time a line
is translated with it, checked against its sha256, into the host's model
cache ($SUBTITLD_MODELS_DIR/hy-mt3/<model>). An interrupted download resumes.
$HF_ENDPOINT points it at a mirror; $HY_MT3_MODEL_FILE at a GGUF file that is
already on the disk, which is then used as it is.
"""

from __future__ import annotations

import hashlib
import logging
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from . import ADDON_ID, __version__, spec

log = logging.getLogger('hy_mt3_addon.models')

_CHUNK = 1 << 20
_VERIFIED = '.verified'


class Cancelled(Exception):
    """The request was cancelled."""


class DownloadError(Exception):
    """The weights could not be fetched or did not check out."""


def cache_root() -> Path:
    """$SUBTITLD_MODELS_DIR/<add-on id>."""
    base = (os.environ.get('SUBTITLD_MODELS_DIR') or '').strip()
    root = Path(os.path.expanduser(base)) if base else Path.home() / '.cache' / 'subtitld' / 'models'
    return root / ADDON_ID


def _user_file() -> str:
    return (os.environ.get(f'{spec.ENV_PREFIX}_MODEL_FILE') or '').strip()


def model_path(weights: spec.Weights) -> Path:
    """The GGUF file llama-server loads."""
    if _user_file():
        return Path(os.path.expanduser(_user_file()))
    return cache_root() / weights.dirname / weights.file


def present(weights: spec.Weights) -> bool:
    """True when the file is there at its size, checked once by sha256."""
    path = model_path(weights)
    if _user_file():
        return path.is_file()
    try:
        if (path.parent / _VERIFIED).read_text(encoding='utf-8').strip() != weights.revision:
            return False
    except OSError:
        return False
    return path.is_file() and path.stat().st_size == weights.size


def _sha256(path: Path, cancel: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(_CHUNK * 8):
            if cancel():
                raise Cancelled()
            digest.update(chunk)
    return digest.hexdigest()


def ensure(weights: spec.Weights, progress: Callable[[int, int], None], cancel: Callable[[], bool]) -> Path:
    """The model's file, downloaded first if it is missing. `progress(done, total)` is in bytes."""
    path = model_path(weights)
    if present(weights):
        return path
    if _user_file():
        raise DownloadError(f'{path} (${spec.ENV_PREFIX}_MODEL_FILE) does not exist')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (path.is_file() and path.stat().st_size == weights.size):
        endpoint = (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co').rstrip('/')
        url = f'{endpoint}/{weights.repo}/resolve/{weights.revision}/{weights.file}'
        log.info('fetching %s (%s bytes)', url, f'{weights.size:,}')
        _fetch(url, path, weights.size, progress, cancel)
    if _sha256(path, cancel) != weights.sha256:
        path.unlink()
        raise DownloadError(f'{weights.file} does not match its pinned sha256; the download was discarded.')
    (path.parent / _VERIFIED).write_text(weights.revision + '\n', encoding='utf-8')
    return path


def _fetch(url: str, dest: Path, size: int, progress: Callable[[int, int], None],
           cancel: Callable[[], bool]) -> None:
    part = dest.with_name(dest.name + '.part')
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        headers = {'User-Agent': f'subtitld-{ADDON_ID}-addon/{__version__}'}
        if have:
            headers['Range'] = f'bytes={have}-'
        request = urllib.request.Request(url, headers=headers)
        try:
            # tls.configure_ca_bundle() has set SSL_CERT_FILE for the frozen
            # Linux and macOS builds; elsewhere this is the system's own store.
            with urllib.request.urlopen(request, timeout=60, context=ssl.create_default_context()) as response:
                if have and response.status != 206:
                    have = 0  # the server ignored the range: start over
                progress(have, size)
                with part.open('ab' if have else 'wb') as out:
                    while chunk := response.read(_CHUNK):
                        if cancel():
                            raise Cancelled()
                        out.write(chunk)
                        have += len(chunk)
                        progress(have, size)
        except urllib.error.HTTPError as exc:
            raise DownloadError(f'{dest.name}: HTTP {exc.code} from {url}') from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise DownloadError(f'{dest.name}: {getattr(exc, "reason", exc)}') from exc
    got = part.stat().st_size
    if got != size:
        raise DownloadError(f'{dest.name}: got {got:,} bytes, expected {size:,}. Try again to resume.')
    os.replace(part, dest)
