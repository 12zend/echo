### T-XXXX: <短いタイトル>

- 種類: implement | card | data | test | port | bench | docs
- ワーカー: echo-implementer | echo-card-writer | echo-verifier | lead
- 用語ID: PH-..
- 依存: T-.... （完了・統合済みであること）
- self-merge: allowed | lead-only
- 想定規模: 〜___ 行、1 モジュール内

**目的**
1〜2 文。

**担当パス（これ以外は変更しない）**
- `crates/echo-xxx/src/yyy.rs`
- `crates/echo-xxx/tests/yyy.rs`

**読むべき文書（これ以外は原則読まない）**
- `AGENTS.md`
- `docs/..` §..
- `cards/sXX/PH-..md`

**仕様**
- シグネチャ、入出力、単位、出典、注意点。

**受け入れ条件（機械的に判定できること）**
- [ ] `cargo test -p echo-xxx yyy` が通る
- [ ] 解析解 ... と相対誤差 1e-9 以内
- [ ] `cargo xtask check` が通る
- [ ] `coverage/sXX_*.md` の該当行の状態を ___ に更新

**中断条件**
AGENTS.md §3 に加えて: ...
