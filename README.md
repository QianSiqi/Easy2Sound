# Easy2Sound

Easy2Sound is a UTAU-compatible singing synthesis toolkit with the native Easy2Sound Studio desktop editor, neural acoustic rendering, phoneme converters, and command-line tools.

The rendering engine and some model components are derived from [openhachimi/hifisampler](https://github.com/openhachimi/hifisampler) and its upstream projects. Easy2Sound is an independent project and is not affiliated with UTAU or the upstream authors.

## Features

- Native Rust desktop editor, Easy2Sound Studio
- Neural acoustic rendering for `.e2s` and multi-track `.mue2s` files
- UTAU voicebank rendering and audio, MIDI, E2S, and MUE2S import
- Selectable Chinese, Japanese, English, and IPA phonemers
- ONNX Runtime inference with DirectML support on Windows
- Rust command-line tools for E2S conversion and rendering

## Build from source

Install the Rust toolchain, GNU Make, and Python 3.10 or later. Windows builds use MSYS2 or another Make environment that provides `cp` and `mkdir`. From the repository's `src` directory, run `make`; the Makefile detects Windows, Linux, or macOS and chooses the binary suffix and launcher for that platform.

```sh
cd src
make
```

The build stages the application and available local assets under the repository-root `release` directory. On Windows, launch with `release/start_e2s_studio.bat`; on Linux and macOS, use `release/start_e2s_studio.sh`. Source checkouts can use the matching launcher in `src`.

## Release layout

```text
release/
├── e2s_studio[.exe]
├── ONNX Runtime shared library (when available)
├── Phonemers/       # Chinese, Japanese, English, and IPA converters
├── Resamplers/      # UTAU resampler
└── Singers/         # Local acoustic models containing model_meta.json
```

The Makefile builds the Studio, command-line tools, phonemers, and resampler. Acoustic models and the HiFi-GAN vocoder are managed separately in the release folder. It does not build Rust_hifire or create a UTAU singer folder. Rust_hifire is a standalone Cargo project in `src/Rust_hifire`; build it from that directory when needed. Studio lists acoustic models from `Singers` and also allows choosing a model folder manually. The phonemer selector lists executables from `Phonemers`.

`make clean` cleans Cargo build caches and preserves packaged singer and model folders.

## Command-line tools

- `read_e2s <input.e2s> [output.wav]`
- `read_mue2s <input.mue2s> [output.wav]`
- `ust2e2s <input.ust> [output.e2s]`
- `midi2e2s <input.mid> [output.e2s]`

## Upstream projects and licensing

- [openhachimi/hifisampler](https://github.com/openhachimi/hifisampler) — rendering engine and related components
- [openvpi/vocoders](https://github.com/openvpi/vocoders) — PC-NSF-HiFiGAN vocoder
- [UtaUtaUtau/straycat](https://github.com/UtaUtaUtau/straycat) — upstream resampler work
- [wolfgitpr/HubertFA](https://relatedrepos.com/gh/wolfgitpr/HubertFA) — forced alignment

Easy2Sound-authored code is licensed under MIT; see [LICENSE](LICENSE). Follow each upstream project's license and each voicebank or model's terms when using or redistributing third-party components.

## Other languages

- [简体中文](README.zh-CN.md)
- [日本語](README.ja.md)
