# Hy-MT3 add-on for Subtitld

Offline subtitle translation for [Subtitld](https://subtitld.org) with
Tencent's [Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3), a family of
translation models for 102 languages, run on the CPU by
[llama.cpp](https://github.com/ggml-org/llama.cpp). Nothing leaves the
machine once the model is downloaded. The add-on and the models are
Apache-2.0.

- Serves the `translate.text` task: pick **Hy-MT3** in the Translation
  panel's engine list.
- Follows the project's **glossary**: the terms in each line and their
  translations go into the model's terminology prompt.
- Reads the subtitles **around each line** (the one before and the one after)
  as background, so a line cut mid-sentence still reads right.

## Models

The model downloads once, the first time a line is translated with it, from
Tencent's repositories on Hugging Face at a pinned revision, checked by
sha256, into Subtitld's model folder. An interrupted download resumes.

| Setting | Download | Memory | |
|---|---|---|---|
| 1.8B, 4-bit (default) | 1.35 GB | about 2 GB | quickest |
| 1.8B, 8-bit | 1.91 GB | about 2.6 GB | a little closer to the original weights |
| 7B, 4-bit | 5.15 GB | about 6 GB | the best translations, several times slower |

## Languages

Chinese (Simplified and Traditional), Cantonese, English, French, Portuguese,
Spanish, Japanese, Turkish, Russian, Arabic, Korean, Thai, Italian, German,
Vietnamese, Malay, Indonesian, Filipino, Hindi, Polish, Czech, Dutch, Khmer,
Burmese, Persian, Gujarati, Urdu, Telugu, Marathi, Hebrew, Bengali, Tamil,
Ukrainian, Tibetan, Mongolian (Cyrillic and traditional script), Kazakh
(Cyrillic and Arabic script), Uyghur, Greek, Romanian, Hungarian, Bulgarian,
Serbian, Croatian, Slovak, Slovenian, Albanian, Macedonian, Belarusian,
Lithuanian, Latvian, Estonian, Finnish, Swedish, Danish, Norwegian (Bokmål and
Nynorsk), Icelandic, Irish, Scottish Gaelic, Welsh, Catalan, Galician, Basque,
Afrikaans, Luxembourgish, Maltese, Esperanto, Yiddish, Armenian, Georgian,
Azerbaijani, Uzbek, Kyrgyz, Turkmen, Tajik, Tatar, Bashkir, Kurdish, Central
Kurdish, Pashto, Nepali, Sinhala, Punjabi, Sindhi, Assamese, Odia, Kannada,
Malayalam, Sanskrit, Lao, Javanese, Sundanese, Cebuano, Waray, Swahili,
Amharic, Somali, Malagasy and Haitian Creole: 102 in all, any of them into
any other.

A region that changes how a language is written is passed on to the model
(Brazilian or European Portuguese, Latin American Spanish, Canadian French,
British or American English).

## Settings

| Setting | Default | |
|---|---|---|
| Model | 1.8B, 4-bit | see above |
| CPU threads | 0 | one per core, up to eight |

## How it runs the model

`tools/build_native.py` builds llama.cpp's server, `llama-server`, from
source at a pinned release (v1.2.0), for the CPU only, without its chat UI
and without HTTPS. On Windows there are two builds, one for any x86-64
processor and one for processors with AVX2, and the add-on picks the second
when it can.

The add-on starts `llama-server` on 127.0.0.1 with the first line and sends
each line to its chat endpoint in Tencent's prompt templates (`prompt.py`):
the Chinese ones when Chinese or Cantonese is involved, the English ones
otherwise, with Tencent's sampling settings and a fixed seed, so a line
translates the same way each time. It stops the server when it exits; on
Linux the server also dies with the add-on (the parent-death signal), and on
Windows with the job object it is assigned to. The add-on itself needs
nothing but Python's standard library.

## Building

Linux, in the AlmaLinux 8 container, so the archive runs on glibc 2.28 and
newer (needs Docker):

```bash
HY_MT3_MODEL_FILE=/path/to/Hy-MT3-1.8B-Q4_K_M.gguf tools/build_linux.sh
HY_MT3_MODEL_FILE=/path/to/Hy-MT3-1.8B-Q4_K_M.gguf tools/test_archive.sh almalinux:8
```

`HY_MT3_MODEL_FILE` is only for the tests: with it they translate for real,
without it those tests skip.

From source:

```bash
python tools/build_native.py              # Linux: tools/build_native_linux.sh
pip install -e '.[build,dev]'
pytest
pyinstaller pyinstaller.spec --noconfirm
dist/hy-mt3-addon/hy-mt3-addon --self-test
```

The release workflow builds, proves and publishes all four platforms on
a tag `v<version>` matching `manifest.json`; a manual run can build only some
platforms (`targets`). `tools/assemble_licences.py` fails the build when a
native file in the bundle has no notice.

## Haiku

llama-server and its libraries are built on Haiku: the release workflow does it
in an R1/beta6 virtual machine, checks that nothing needs a newer C++ runtime
than a stock install has, and tests the archive in a second, clean one. Haiku has no
PyInstaller: the add-on runs on HaikuPorts' Python 3.14, and the archive
carries llama-server where a run from source looks for it.

```bash
python3.14 tools/build_native.py --jobs 1
python3.14 tools/build_haiku.py
```

## Licence

The add-on is Apache-2.0, and so are Tencent's Hy-MT3 weights. llama.cpp and
ggml are MIT, with cpp-httplib and nlohmann/json (MIT), miniaudio (MIT-0
or public domain), Wuffs (MIT or Apache-2.0) and subprocess.h (Unlicense) compiled in.
Each archive carries `THIRD_PARTY_LICENSES/` with the licence of everything
frozen into it.
