"""What this add-on runs: Tencent's Hy-MT3 translation models, through llama.cpp.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

ENV_PREFIX = 'HY_MT3'                 # options arrive as HY_MT3_<KEY>


@dataclass(frozen=True)
class Weights:
    """A model: one GGUF file, downloaded on first use into the host's model
    cache from `repo` at a pinned revision, checked by sha256."""
    key: str                          # the `model` option's value
    name: str                         # for messages
    repo: str
    revision: str
    file: str
    size: int
    sha256: str
    ram_gb: float                     # what the server takes with it loaded, for messages

    @property
    def files(self) -> tuple:
        return ((self.file, self.size, self.sha256),)

    @property
    def dirname(self) -> str:
        return self.file.rsplit('.', 1)[0]


REPO_1_8B = 'tencent/Hy-MT3-1.8B-GGUF'
REVISION_1_8B = '02969629feae5b30a9c084179517a5de188f8862'
REPO_7B = 'tencent/Hy-MT3-7B-GGUF'
REVISION_7B = '4447cb3fa166b0a9b7219fe942a7fa979ac46423'

MODELS = (
    Weights('1.8b-q4', 'Hy-MT3 1.8B (4-bit)', REPO_1_8B, REVISION_1_8B, 'Hy-MT3-1.8B-Q4_K_M.gguf',
            1348432160, 'bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942', 2.0),
    Weights('1.8b-q8', 'Hy-MT3 1.8B (8-bit)', REPO_1_8B, REVISION_1_8B, 'Hy-MT3-1.8B-Q8_0.gguf',
            1908528448, '03e246991a57d31fe01ac203331e032eabd327ffd0098e570411b811f6119af8', 2.6),
    Weights('7b-q4', 'Hy-MT3 7B (4-bit)', REPO_7B, REVISION_7B, 'Hy-MT3-7B-Q4_K_M.gguf',
            5145531232, 'e08a5098918c6615e1a84fbe714637237bfdc832e17761bdde4bb65878eb17c9', 6.2),
)
BY_KEY = {m.key: m for m in MODELS}
DEFAULT_MODEL = '1.8b-q4'

# Tencent's settings for the 1.8B and 7B models (their README). The seed is
# fixed, so a line translates the same way each time it is asked.
SAMPLING = {'temperature': 0.7, 'top_p': 0.6, 'top_k': 20, 'repeat_penalty': 1.05}
SEED = 42
# The model's own context is 8192 tokens; a subtitle line, its neighbours and
# a few glossary terms fit in far less, and a smaller context takes less memory.
CONTEXT = 4096
# A subtitle line's translation is short. Past this the model is rambling.
MAX_TOKENS = 512

# The 102 languages Hy-MT3 translates, by the code Subtitld uses (lowercased
# BCP-47, primary subtag unless a region or script changes the language),
# with the name the prompts give them: (English, Chinese).
LANGUAGES = {
    'zh': ('Chinese', '中文'),
    'zh-hant': ('Traditional Chinese', '繁体中文'),
    'yue': ('Cantonese', '粤语'),
    'en': ('English', '英语'),
    'fr': ('French', '法语'),
    'pt': ('Portuguese', '葡萄牙语'),
    'es': ('Spanish', '西班牙语'),
    'ja': ('Japanese', '日语'),
    'tr': ('Turkish', '土耳其语'),
    'ru': ('Russian', '俄语'),
    'ar': ('Arabic', '阿拉伯语'),
    'ko': ('Korean', '韩语'),
    'th': ('Thai', '泰语'),
    'it': ('Italian', '意大利语'),
    'de': ('German', '德语'),
    'vi': ('Vietnamese', '越南语'),
    'ms': ('Malay', '马来语'),
    'id': ('Indonesian', '印尼语'),
    'tl': ('Filipino', '菲律宾语'),
    'hi': ('Hindi', '印地语'),
    'pl': ('Polish', '波兰语'),
    'cs': ('Czech', '捷克语'),
    'nl': ('Dutch', '荷兰语'),
    'km': ('Khmer', '高棉语'),
    'my': ('Burmese', '缅甸语'),
    'fa': ('Persian', '波斯语'),
    'gu': ('Gujarati', '古吉拉特语'),
    'ur': ('Urdu', '乌尔都语'),
    'te': ('Telugu', '泰卢固语'),
    'mr': ('Marathi', '马拉地语'),
    'he': ('Hebrew', '希伯来语'),
    'bn': ('Bengali', '孟加拉语'),
    'ta': ('Tamil', '泰米尔语'),
    'uk': ('Ukrainian', '乌克兰语'),
    'bo': ('Tibetan', '藏语'),
    'mn-mong': ('Traditional Mongolian', '传统蒙古语'),
    'kk-arab': ('Kazakh (Arabic script)', '哈萨克语（阿拉伯字母）'),
    'ug': ('Uyghur', '维吾尔语'),
    'el': ('Greek', '希腊语'),
    'ro': ('Romanian', '罗马尼亚语'),
    'hu': ('Hungarian', '匈牙利语'),
    'bg': ('Bulgarian', '保加利亚语'),
    'sr': ('Serbian', '塞尔维亚语'),
    'hr': ('Croatian', '克罗地亚语'),
    'sk': ('Slovak', '斯洛伐克语'),
    'sl': ('Slovenian', '斯洛文尼亚语'),
    'sq': ('Albanian', '阿尔巴尼亚语'),
    'mk': ('Macedonian', '马其顿语'),
    'be': ('Belarusian', '白俄罗斯语'),
    'lt': ('Lithuanian', '立陶宛语'),
    'lv': ('Latvian', '拉脱维亚语'),
    'et': ('Estonian', '爱沙尼亚语'),
    'fi': ('Finnish', '芬兰语'),
    'sv': ('Swedish', '瑞典语'),
    'da': ('Danish', '丹麦语'),
    'nb': ('Norwegian', '挪威语'),
    'nn': ('Norwegian Nynorsk', '新挪威语'),
    'is': ('Icelandic', '冰岛语'),
    'ga': ('Irish', '爱尔兰语'),
    'gd': ('Scottish Gaelic', '苏格兰盖尔语'),
    'cy': ('Welsh', '威尔士语'),
    'ca': ('Catalan', '加泰罗尼亚语'),
    'gl': ('Galician', '加利西亚语'),
    'eu': ('Basque', '巴斯克语'),
    'af': ('Afrikaans', '南非荷兰语'),
    'lb': ('Luxembourgish', '卢森堡语'),
    'mt': ('Maltese', '马耳他语'),
    'eo': ('Esperanto', '世界语'),
    'yi': ('Yiddish', '意第绪语'),
    'hy': ('Armenian', '亚美尼亚语'),
    'ka': ('Georgian', '格鲁吉亚语'),
    'az': ('Azerbaijani', '阿塞拜疆语'),
    'uz': ('Uzbek', '乌兹别克语'),
    'ky': ('Kyrgyz', '吉尔吉斯语'),
    'tk': ('Turkmen', '土库曼语'),
    'tg': ('Tajik', '塔吉克语'),
    'tt': ('Tatar', '鞑靼语'),
    'ba': ('Bashkir', '巴什基尔语'),
    'ku': ('Kurdish', '库尔德语'),
    'ckb': ('Central Kurdish', '中库尔德语'),
    'ps': ('Pashto', '普什图语'),
    'ne': ('Nepali', '尼泊尔语'),
    'si': ('Sinhala', '僧伽罗语'),
    'pa': ('Punjabi', '旁遮普语'),
    'sd': ('Sindhi', '信德语'),
    'as': ('Assamese', '阿萨姆语'),
    'or': ('Odia', '奥里亚语'),
    'kn': ('Kannada', '卡纳达语'),
    'ml': ('Malayalam', '马拉雅拉姆语'),
    'sa': ('Sanskrit', '梵语'),
    'lo': ('Lao', '老挝语'),
    'jv': ('Javanese', '爪哇语'),
    'su': ('Sundanese', '巽他语'),
    'ceb': ('Cebuano', '宿务语'),
    'war': ('Waray', '瓦瑞语'),
    'sw': ('Swahili', '斯瓦希里语'),
    'am': ('Amharic', '阿姆哈拉语'),
    'so': ('Somali', '索马里语'),
    'mg': ('Malagasy', '马达加斯加语'),
    'ht': ('Haitian Creole', '海地克里奥尔语'),
    'kk': ('Kazakh', '哈萨克语'),
    'mn': ('Mongolian', '蒙古语'),
}

# Codes Subtitld may send for one of the languages above.
ALIASES = {
    'zh-tw': 'zh-hant', 'zh-hk': 'zh-hant', 'zh-mo': 'zh-hant', 'zh-tr': 'zh-hant',
    'zh-cn': 'zh', 'zh-sg': 'zh', 'zh-hans': 'zh',
    # Subtitld's own list has Mandarin as cmn-hans-cn, cmn-hans-hk and cmn-hant-tw.
    'cmn': 'zh', 'cmn-hans': 'zh', 'cmn-hant': 'zh-hant',
    'fil': 'tl', 'iw': 'he', 'no': 'nb', 'kk-cyrl': 'kk', 'mn-cyrl': 'mn',
    'zh-yue': 'yue', 'ms-my': 'ms', 'in': 'id', 'sr-latn': 'sr', 'sr-cyrl': 'sr',
}

# The Chinese prompts are used for a line to or from these.
CHINESE = ('zh', 'zh-hant', 'yue')

# Brazilian and European Portuguese, and the like, are one language to the
# model; a region is said in the prompt when Subtitld gives one that changes
# how the language is written.
REGIONS = {
    'pt-br': ('Brazilian Portuguese', '巴西葡萄牙语'),
    'pt-pt': ('European Portuguese', '欧洲葡萄牙语'),
    'es-419': ('Latin American Spanish', '拉丁美洲西班牙语'),
    'es-mx': ('Mexican Spanish', '墨西哥西班牙语'),
    'fr-ca': ('Canadian French', '加拿大法语'),
    'en-gb': ('British English', '英式英语'),
    'en-us': ('American English', '美式英语'),
}


def manifest_languages() -> list[str]:
    """The codes the manifest lists: the languages, and `cmn`, which is what
    Subtitld's language filter knows Chinese by."""
    return sorted([*LANGUAGES, 'cmn'])
