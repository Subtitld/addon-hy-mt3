"""The request Hy-MT3 is given for a line: Tencent's prompt templates.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Hy-MT3 has no system prompt; each request is one user message, in one of the
templates of its README: the default one, "Terminology" (a few term
translations the line must use) and "Structured Data 2" (background
information, here the subtitles before and after the line). The neighbours
are labelled and the model is told to leave them out: given bare, as in the
README, the 1.8B model often translated the next subtitle too. Each template
comes in Chinese and in English: the Chinese one is used when the line is
translated to or from Chinese or Cantonese, as Tencent does, and the English
one between any other two languages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import spec


@dataclass(frozen=True)
class Language:
    code: str                         # its key in spec.LANGUAGES
    english: str                      # its name in the English prompts
    chinese: str                      # its name in the Chinese prompts


def resolve(tag: str) -> Language | None:
    """The language Subtitld's code `tag` (en-us, pt_BR, zh-Hant) is, or None when Hy-MT3 lacks it."""
    tag = str(tag or '').strip().replace('_', '-').lower()
    if not tag:
        return None
    tag = spec.ALIASES.get(tag, tag)
    if tag in spec.LANGUAGES:
        base = tag
    else:
        parts = tag.split('-')
        two = '-'.join(parts[:2])
        base = spec.ALIASES.get(two, two) if spec.ALIASES.get(two, two) in spec.LANGUAGES else None
        if base is None:
            base = spec.ALIASES.get(parts[0], parts[0])
            if base not in spec.LANGUAGES:
                return None
    english, chinese = spec.REGIONS.get(tag, spec.LANGUAGES[base])
    return Language(base, english, chinese)


def nothing_to_do(source_tag: str, target_tag: str) -> bool:
    """Whether a line in `source_tag` already is in `target_tag`.

    English is any English: from `en` to `en-us` nothing is translated, nor
    from `en-us` to `en`. Between two regions the model has names for (`en-gb`
    to `en-us`, `pt-pt` to `pt-br`) the line is translated.
    """
    source, target = resolve(source_tag), resolve(target_tag)
    if source is None or target is None or source.code != target.code:
        return False
    plain = any('-' not in str(tag).strip().replace('_', '-') for tag in (source_tag, target_tag))
    return plain or source == target


def _terms(glossary) -> list[tuple[str, str]]:
    """(the words in the line, their translation) for each glossary term with a translation."""
    pairs = []
    for hint in glossary or ():
        if not isinstance(hint, dict):
            continue
        source = str(hint.get('found') or hint.get('source') or '').strip()
        targets = [str(t).strip() for t in hint.get('targets') or () if str(t).strip()]
        if source and targets:
            pairs.append((source, targets[0]))
    return pairs


def _background(context, labels: tuple[str, str]) -> str:
    """The neighbouring subtitles, each on one line after its label."""
    if not isinstance(context, dict):
        return ''
    lines = [(label, ' '.join(str(context.get(key) or '').split()))
             for label, key in zip(labels, ('previous', 'next'))]
    return '\n'.join(f'{label}"{line}"' for label, line in lines if line)


def build(text: str, source: Language | None, target: Language, glossary=None, context=None) -> str:
    """The user message that asks Hy-MT3 for `text` in `target`."""
    chinese = target.code in spec.CHINESE or (source is not None and source.code in spec.CHINESE)
    terms = _terms(glossary)
    background = _background(context, ('上一条字幕：', '下一条字幕：') if chinese
                             else ('Previous subtitle: ', 'Next subtitle: '))
    parts = []
    if chinese:
        if terms:
            parts.append('参考下面的翻译：\n' + '\n'.join(f'{a} 翻译成 {b}' for a, b in terms))
        if background:
            parts.append(f'【背景信息】\n{background}')
            parts.append(f'请结合背景信息将以下文本翻译为{target.chinese}，只翻译【待翻译文本】，不要翻译背景信息，'
                         '注意只需要输出翻译后的结果，不要额外解释。')
            parts.append(f'【待翻译文本】\n{text}')
        else:
            parts.append(f'将以下文本翻译为{target.chinese}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}')
    else:
        if terms:
            parts.append('Reference the following translations:\n'
                         + '\n'.join(f'{a} translates to {b}' for a, b in terms))
        if background:
            parts.append(f'[Background Information]\n{background}')
            parts.append(f'Please translate the following text into {target.english}, taking the provided '
                         'background information into consideration. Translate ONLY the source text, never the '
                         'background information, and ONLY output the translated result without any '
                         'additional explanation.')
            parts.append(f'[Source Text]\n{text}')
        else:
            parts.append(f'Translate the following text into {target.english}. Note that you must ONLY output '
                         f'the translated result without any additional explanation:\n\n{text}')
    return '\n\n'.join(parts)


_SENTENCE_END = re.compile(r'[.!?…。！？؟।]+')


def says_too_much(translated: str, text: str) -> bool:
    """Whether a translation has more lines or sentences than its line: with
    context, the sign that a neighbouring subtitle was translated with it."""
    return (len(translated.splitlines()) > len(text.splitlines())
            or len(_SENTENCE_END.findall(translated)) > max(1, len(_SENTENCE_END.findall(text))))


def clean(output: str, text: str) -> str:
    """The translation, from what the model wrote: without a label it may echo or the
    line breaks the line did not have."""
    out = (output or '').strip()
    for label in ('[Source Text]', '【待翻译文本】', '[Translation]', '【译文】', 'Translation:', '译文：'):
        if out.startswith(label):
            out = out[len(label):].strip()
    if '\n' not in text:
        out = ' '.join(out.split())
    return out
