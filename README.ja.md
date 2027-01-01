# Easy2Sound

Easy2Sound は UTAU 互換の歌声合成ツールキットです。ネイティブデスクトップエディター Easy2Sound Studio、音響モデルによるレンダリング、音素変換器、コマンドラインツールを含みます。

レンダリングエンジンと一部のモデル関連コンポーネントは、[openhachimi/hifisampler](https://github.com/openhachimi/hifisampler) およびその上流プロジェクトを基にしています。本プロジェクトは独立しており、UTAU や上流プロジェクトの作者とは関係ありません。

## 主な機能

- Rust 製ネイティブデスクトップエディター Easy2Sound Studio
- 音響モデルによる `.e2s` とマルチトラック `.mue2s` のレンダリング
- UTAU 音源のレンダリング、音声・MIDI・E2S・MUE2S の読み込み
- 中国語、日本語、英語、IPA phonemer の選択
- ONNX Runtime 推論、Windows では DirectML に対応
- E2S 変換・レンダリング用コマンドラインツール

## ソースからのビルド

Rust ツールチェーン、GNU Make、Python 3.10 以降を用意してください。Windows では `cp` と `mkdir` を利用できる Make 環境（MSYS2 など）を使用します。リポジトリの `src` ディレクトリで `make` を実行すると、Makefile が Windows、Linux、macOS を判定し、実行ファイルの拡張子と起動スクリプトを選びます。

```sh
make
```

ビルドしたプログラムと利用可能なローカル素材はリポジトリのルートにある `release` にまとめられます。Windows では `release/start_e2s_studio.bat`、Linux と macOS では `release/start_e2s_studio.sh` から起動できます。ソースツリーにも各 OS 用の起動スクリプトがあります。

## Release の構成

```text
release/
├── e2s_studio[.exe]
├── ONNX Runtime 動的ライブラリ（存在する場合）
├── Phonemers/       # 中国語、日本語、英語、IPA の音素変換器
├── Resamplers/      # UTAU resampler
└── Singers/         # model_meta.json を含むローカル音響モデル
```

Makefile は Studio、コマンドラインツール、Phonemer、resampler をビルドします。音響モデルと HiFi-GAN vocoder は release フォルダーで個別に管理します。Rust_hifire のビルドや UTAU 音源フォルダーの作成は行いません。Rust_hifire は `src/Rust_hifire` にある独立した Cargo プロジェクトで、必要な場合はそのディレクトリから個別にビルドします。Studio は `Singers` の音響モデルを選択でき、モデルフォルダーの手動指定にも対応します。Phonemer 選択欄には `Phonemers` 内の実行ファイルが表示されます。

`make clean` は Cargo のビルドキャッシュを削除し、パッケージ済みの音源・モデルフォルダーは保持します。

## コマンドラインツール

- `read_e2s <input.e2s> [output.wav]`
- `read_mue2s <input.mue2s> [output.wav]`
- `ust2e2s <input.ust> [output.e2s]`
- `midi2e2s <input.mid> [output.e2s]`

## 上流プロジェクトとライセンス

- [openhachimi/hifisampler](https://github.com/openhachimi/hifisampler)：レンダリングエンジンと関連コンポーネント
- [openvpi/vocoders](https://github.com/openvpi/vocoders)：PC-NSF-HiFiGAN vocoder
- [UtaUtaUtau/straycat](https://github.com/UtaUtaUtau/straycat)：上流 resampler の開発
- [wolfgitpr/HubertFA](https://relatedrepos.com/gh/wolfgitpr/HubertFA)：強制アラインメント

Easy2Sound の自作コードは MIT ライセンスです。詳細は [LICENSE](LICENSE) を参照してください。第三者のコード、音源、モデルを使用・再配布する場合は、それぞれのライセンスと配布条件に従ってください。

## 他の言語

- [English](README.md)
- [简体中文](README.zh-CN.md)
