# Easy2Sound

Easy2Sound 是一套兼容 UTAU 的歌声合成工具，包含原生桌面编辑器 Easy2Sound Studio、声学模型渲染、音素转换器和命令行工具。

渲染引擎及部分模型组件基于 [openhachimi/hifisampler](https://github.com/openhachimi/hifisampler) 及其上游项目开发。本项目独立维护，与 UTAU 及上游作者没有隶属关系。

## 功能

- Rust 原生桌面编辑器 Easy2Sound Studio
- 使用声学模型渲染 `.e2s` 和多音轨 `.mue2s`
- 支持 UTAU 声库渲染，以及音频、MIDI、E2S 和 MUE2S 导入
- 可选择中文、日文、英语和 IPA phonemer
- 使用 ONNX Runtime 推理，Windows 支持 DirectML
- 提供 E2S 转换与渲染命令行工具

## 从源码构建

安装 Rust 工具链、GNU Make 和 Python 3.10 或更高版本。Windows 可使用提供 `cp`、`mkdir` 命令的 Make 环境（例如 MSYS2）。在仓库的 `src` 目录运行 `make`；Makefile 会检测 Windows、Linux 或 macOS，并选择对应的程序后缀和启动脚本。

```sh
make
```

构建程序和本地可用资源会整理到仓库根目录的 `release`。Windows 使用 `release/start_e2s_studio.bat` 启动；Linux 和 macOS 使用 `release/start_e2s_studio.sh`。源码目录下也有对应的启动脚本。

## Release 目录

```text
release/
├── e2s_studio[.exe]
├── ONNX Runtime 动态库（存在时复制）
├── Phonemers/       # 中文、日文、英语和 IPA 音素转换器
├── Resamplers/      # UTAU resampler
└── Singers/         # 含 model_meta.json 的本地声学模型
```

Makefile 构建 Studio、命令行工具、Phonemer 和 resampler。声学模型与 HiFi-GAN 声码器在 release 目录中单独管理；Makefile 不会编译 Rust_hifire，也不会创建 UTAU 声库目录。Rust_hifire 是独立 Cargo 项目，位于 `src/Rust_hifire`，需要时可在该目录单独构建。Studio 从 `Singers` 选择声学模型，也支持手动选择模型目录；Phonemer 选择器列出 `Phonemers` 中的程序。

`make clean` 只清理 Cargo 构建缓存，会保留打包的声库和模型目录。

## 命令行工具

- `read_e2s <input.e2s> [output.wav]`
- `read_mue2s <input.mue2s> [output.wav]`
- `ust2e2s <input.ust> [output.e2s]`
- `midi2e2s <input.mid> [output.e2s]`

## 上游项目与许可

- [openhachimi/hifisampler](https://github.com/openhachimi/hifisampler)：渲染引擎及相关组件
- [openvpi/vocoders](https://github.com/openvpi/vocoders)：PC-NSF-HiFiGAN 声码器
- [UtaUtaUtau/straycat](https://github.com/UtaUtaUtau/straycat)：上游 resampler 工作
- [wolfgitpr/HubertFA](https://relatedrepos.com/gh/wolfgitpr/HubertFA)：强制对齐

Easy2Sound 自研代码使用 MIT 许可证，详见 [LICENSE](LICENSE)。使用或再分发第三方组件、声库和模型时，请遵守各自的许可与发布条款。

## 其他语言

- [English](README.md)
- [日本語](README.ja.md)
