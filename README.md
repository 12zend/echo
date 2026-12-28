# echo — カメラ越しの現実を再現するレンダラー

> **echo** は、現実世界の物理・化学・生命・知覚現象を計算機上で動かし、その世界を **実在するカメラ（または人間の眼・マイク）がどう記録するか** までを再現するレンダラーである。

単なるパストレーサーではない。光が物体で跳ね返るだけでなく、空気が揺らぎ、水が蒸発し、火が煤を出し、皮膚の下で血が流れ、レンズの中で光が迷い、センサーの画素に光子が一つずつ落ちる——その全過程を因果の鎖としてつなぎ、最後の一枚の画像を得る。

---

## 1. 真の目標

1. **現実のクローンを計算機上で動かすこと。** 対象は `reference/glossary_v2.md`（以下「用語集」）に列挙された全現象。
2. **その世界を「実際にカメラからレンダリングする」こと。** シミュレーション結果を可視化するのではなく、光子がレンズを通りセンサーで電荷になるところまでを計算する。
3. **映像制作者が「もしこうだったら」を試せること。** 重力・光速・光の色・散乱の法則・摩擦などを変更できる。**既定値は常に現実と同じ。**

## 2. 最上位の原則（全エージェント共通）

| 優先順位 | 原則 |
|---|---|
| 1 | **現実の挙動の再現が最優先。** 見た目のための物理の改変は禁止（改変は「反事実パラメータ」として明示的に行う）。 |
| 2 | **観測までの因果を切らない。** 全ての現象は、カメラ画像・音声・または診断可視化のいずれかへの寄与経路を持つ。 |
| 3 | **可能な限り速く。** 重くなる妥協は許すが、高速化は常に追求する。高速化は「正しさを保ったまま」行う。 |
| 4 | **「綺麗」は診断信号である。** 現実に沿ったはずの結果が現実の写真のように綺麗でないなら、どこかを疑う。ただし綺麗さを目的にして物理を曲げてはならない。 |

## 3. ドキュメント地図

| ファイル | 内容 |
|---|---|
| [`AGENTS.md`](AGENTS.md) | エージェント向け作業規則（コミット規則を含む）。**作業前に必ず読む。** |
| [`docs/00_vision.md`](docs/00_vision.md) | 目的、「再現」の定義、スコープと非目標 |
| [`docs/01_architecture.md`](docs/01_architecture.md) | 全体アーキテクチャ、状態・現象モジュール・連成・光学ブリッジ |
| [`docs/02_light_transport_and_observer.md`](docs/02_light_transport_and_observer.md) | 分光・偏光・体積の光輸送、カメラ／眼／マイクの観測者モデル |
| [`docs/03_physics_domains.md`](docs/03_physics_domains.md) | 用語集の全31分野ごとのモジュール仕様 |
| [`docs/04_counterfactual_parameters.md`](docs/04_counterfactual_parameters.md) | 「もしも」パラメータ仕様（既定値＝現実） |
| [`docs/05_performance.md`](docs/05_performance.md) | 高速化戦略と性能予算 |
| [`docs/06_validation_and_realism.md`](docs/06_validation_and_realism.md) | 検証・妥当性確認、「綺麗でないとき疑う」の運用 |
| [`docs/07_demos.md`](docs/07_demos.md) | 宇宙デモをはじめとするデモシーン群 |
| [`docs/08_agent_orchestration.md`](docs/08_agent_orchestration.md) | Claude Opus 5.6 が Claude Haiku 5.5 を並列サブエージェントとして指揮する運用 |
| [`docs/09_roadmap.md`](docs/09_roadmap.md) | フェーズ、マイルストーン、終了条件 |
| [`docs/10_data_policy.md`](docs/10_data_policy.md) | 使うデータ・使わないデータ（地図データは不要）、ライセンス |
| [`docs/guides/ide.md`](docs/guides/ide.md) | ブロックで組むデスクトップアプリ echo-ide の使い方 |
| [`docs/adr/`](docs/adr/) | 設計判断記録（ADR） |
| [`coverage/`](coverage/) | 用語集の全用語に ID を振った進捗表（分野ごと） |
| [`templates/`](templates/) | 現象カード、タスクカード、違和感レポートのひな形 |
| [`tasks/`](tasks/) | ウェーブ単位のタスク一覧（最初は `wave-00.md`） |
| [`.claude/agents/`](.claude/agents/) | Haiku ワーカーのサブエージェント定義 |
| [`reference/glossary_v2.md`](reference/glossary_v2.md) | 元の用語集（変更しない） |

## 4. エージェントの始め方

1. `AGENTS.md` を読む。
2. 自分に割り当てられたタスクカード（`tasks/` 内）を読む。カードに列挙された文書だけを読めばよい。
3. 受け入れ条件を満たしたら、`AGENTS.md` のコミット規則に従って main に統合する。

## 5. 現在の状態

計画段階。リポジトリの初期化と基盤構築（フェーズ P0）から始める。最初のタスクは [`tasks/wave-00.md`](tasks/wave-00.md)。
