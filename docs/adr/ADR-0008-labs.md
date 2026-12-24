# ADR-0008: 現象実験室（lab）を「再現済み」の証拠の共通の形にする

- 状態: 承認（リード、2026-12-24）
- 関連: `docs/00_vision.md` §4、`docs/06_validation_and_realism.md` §1、`docs/04_counterfactual_parameters.md`

## 背景

用語を VERIFIED とする条件のうち、モデルの実装と試験（条件 2・3）は crate ごとに進んだが、観測への経路・反事実パラメータ・動作する場面（条件 4〜6）は用語ごとに確かめる仕組みがなく、389 語が IMPL のまま止まっていた。

## 決定

1. crate `echo-lab` に `Lab` を置く。`Lab` は用語 ID、読み込む反事実パラメータの ID、`ParamSet` から `LabOutput`（画像・曲線・音・検証・警告）を返す関数の組。
2. 各ドメイン crate は `src/labs/<module>.rs` に実験室を書き、`labs::labs()` で公開する。パラメータは `params/<crate>/<module>.toml`、ID は `<crate>.<module>.<name>`（物理定数は既存の `const.*` を使う）。
3. `echo_lab::verify::verify_labs` が次を機械的に確かめる：既定値での実行が成功し決定論的で有限、全ての検証に合格、用語ごとに検証が 1 つ以上、画像・曲線・音のどれかがある、挙げたパラメータを変えると観測結果が変わる。
4. 画像は `Camera`（分光から CIE 1931 を通した色）と `Diagnostic`（偽色・線画）を区別する。目に見える現象は `Camera` を優先する。
5. 検証（`Check`）の期待値は、実験室が呼ぶモデルのコードから得てはならない。根拠（式の導出・保存則・収束・出典）を `basis` に書く。
6. 用語を VERIFIED にできるのは、`Lab` があり、リードか別のワーカーが検証の独立性を査読したときだけ。`cargo xtask coverage --check` は、VERIFIED・DEMO の用語が `src/labs/` に無ければ失敗する。
7. 実行は `echo-cli lab list | verify | run <id> --out <dir> [--set <param>=<value>]`。既定から変えた値は `lab.json` に記録し、`counterfactual: true` とする。

## 限界

実験室は用語ごとの最小の場面で、現象どうしの連成と写真の比較（L6）は含まない。それらは `docs/07_demos.md` のデモで確かめる。
