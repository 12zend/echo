# ADR-0001: 技術スタック

- 状態：承認
- 日付：2026-12-21
- 関連：T-0001, T-0002

## 背景

echo は、多数の現象モジュールを多数のエージェントが並列に開発し、CPU の基準実装と GPU の高速実装を持ち、映像制作パイプラインに出力する。言語とライブラリはこれらを支えなければならない。

## 決定（推奨案）

| 項目 | 選択 | 理由 |
|---|---|---|
| コア言語 | Rust（stable） | メモリ安全で並列開発の事故が少ない、crate 単位のモジュール境界、強い型（型付き単位）、cargo のテスト・ベンチ |
| CPU 並列 | rayon、SIMD（std::simd または wide） | |
| GPU 第一バックエンド | wgpu（WGSL コンピュート） | Windows／macOS／Linux 共通。ハードウェアレイトレーシングは利用可能になった範囲で使う |
| GPU 追加バックエンド | 必要に応じ Vulkan（レイクエリ）、CUDA/OptiX | GPU バックエンドはトレイトで抽象化し、後から追加できるようにする |
| 型付き単位 | 自前（`echo-core::units`）または uom | コンパイル時次元検査 |
| 疎格子 | NanoVDB 互換の自前構造 | GPU との共有 |
| 画像出力 | OpenEXR（多チャンネル・分光）、DNG | |
| シーン | 自前 TOML（`.echo.toml`）＋ OpenUSD サブセットの読込 | 制作パイプラインとの互換 |
| スクリプト | Python バインディング（PyO3）`echo-py` | 検証ノートブック、制作スクリプト |
| 音声 | WAV 出力 | |
| CI | `cargo xtask check`（fmt, clippy, test, golden, coverage）、ベンチ回帰 | |

## 検討した代替案

- **C++/CUDA**：既存の物理・レンダリング資産が多く最速を狙えるが、並列開発でのメモリ安全性の事故が増え、プラットフォームが NVIDIA に寄る。高速バックエンドの一つとして後から取り込む余地を残す。
- **Python＋JAX/Taichi/Warp**：開発は速いが、大規模な基準実装と決定論の管理、配布に課題がある。検証・プロトタイプ用途に限る。
- **既存レンダラーの拡張（Mitsuba 3 など）**：光輸送は成熟しているが、多物理の状態から光学特性を導くアーキテクチャ（光学ブリッジ、多重時間刻みの現象グラフ）を中心に据えにくい。比較対象（L4）として使う。

## 結果

- 良い点：モジュール境界が明確で、Haiku ワーカーに crate 単位で仕事を割り当てやすい。
- 悪い点：Rust の GPU レイトレーシング環境は C++/CUDA より未成熟。GPU バックエンドの抽象化でリスクを抑える。
- 制約：全ての物理量の受け渡しは型付き単位を通す。

## 承認時の実機確認（2026-12-21、T-0002）

| 項目 | 結果 |
|---|---|
| 環境 | macOS 27.0.1、Apple M6（統合 GPU）、rustc / cargo 1.99.0（stable） |
| wgpu | 31.0.1。`Instance::new(InstanceDescriptor::new_without_display_handle())` でヘッドレス初期化 |
| バックエンド | Metal（`IntegratedGpu`） |
| WGSL コンピュート | storage buffer の二乗カーネル（256 要素）を実行し、CPU 側で全要素一致を確認 |
| 主な機能フラグ | `SHADER_F16`、`SHADER_INT64`、`SUBGROUP`、`TIMESTAMP_QUERY`、`EXPERIMENTAL_RAY_QUERY`（ハードウェアレイクエリは実験的機能として利用可能） |

### 確定事項

- ワークスペースは `resolver = "3"`、`edition = "2024"`。依存のバージョンはルート `Cargo.toml` の `[workspace.dependencies]` で一元管理し、各 crate は `workspace = true` で参照する。
- `unsafe_code = "deny"` をワークスペース lint とする（例外はリード承認のうえ crate 単位で許可）。
- 型付き単位は自前実装（`echo-core::units`）とする。分光量の nm 単位など echo 固有の約束を型と doc に埋め込むため（T-0003）。
- GPU 依存（wgpu）は高速実装を始める段階で該当 crate にのみ追加する。P0 の基準実装は CPU のみで、wgpu をビルド依存に含めない。
- `echo-py`（PyO3）は P0 では空 crate とし、バインディング追加時に依存を加える。
