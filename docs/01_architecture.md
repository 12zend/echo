# 01. アーキテクチャ

## 1. 全体像

```
┌──────────────────────────────────────────────────────────────────────┐
│ シナリオ層   scenes/*.echo.toml（＋OpenUSD サブセット読込、手続き生成）   │
└──────────────┬───────────────────────────────────────────────────────┘
               ▼
┌──────────────────────────┐     ┌──────────────────────────────────┐
│ 世界状態（World State）   │◀───▶│ パラメータレジストリ               │
│  多表現・SI 単位・時刻付き │     │  既定値＝現実／反事実の上書き       │
└──────────┬───────────────┘     └──────────────────────────────────┘
           ▲▼ 読み書き宣言
┌──────────────────────────────────────────────────────────────────────┐
│ 現象グラフ（Process Graph）                                            │
│  echo-mech / -continuum / -fluid / -thermo / -em / -chem / -atmos ...  │
│  スケジューラ（多重時間刻み・演算子分割）＋連成器（Coupler）              │
│  詳細度制御（観測駆動の誤差予算）                                       │
└──────────┬───────────────────────────────────────────────────────────┘
           ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 光学ブリッジ（echo-optmat）  状態 → 分光複素屈折率・BSDF・層構造・      │
│  体積散乱係数・位相関数・放射スペクトル・蛍光行列・屈折率場             │
└──────────┬───────────────────────────────────────────────────────────┘
           ▼                                   ▼
┌──────────────────────────────┐   ┌──────────────────────────────────┐
│ 光輸送（echo-light）          │   │ 音響輸送（echo-acoustics）        │
│  分光・偏光・体積・曲線光線・   │   │  波動＋幾何音響、物理音源         │
│  時間分解・相対論（任意）       │   │                                  │
└──────────┬───────────────────┘   └──────────────┬───────────────────┘
           ▼                                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 観測者（echo-observer）  カメラ：レンズ→シャッター→センサー→RAW/ISP      │
│                          眼：眼光学→網膜→順応→知覚 ／ マイク：振動板→電気 │
└──────────┬───────────────────────────────────────────────────────────┘
           ▼
   出力：分光 EXR／DNG（RAW）／ACES EXR／AOV／WAV／再現メタデータ
```

光輸送の結果は熱にも戻る（日射による加熱、放射冷却、レーザー加熱など）。すなわち光は描画の終点であると同時に、現象グラフへの入力でもある（閉ループ）。

## 2. 世界状態（World State）

### 2.1 単位と型

- 全ての物理量は `echo-core::units` の型付き量（例：`Length`, `Temperature`, `SpectralRadiance`）で表す。次元の不一致はコンパイル時に検出する。
- 分光量は `Spectrum` 型（サンプル波長と値の組、または区分関数）で表す。

### 2.2 座標と時間

- 宇宙スケール（天体間距離 ~10¹² m）から微視スケール（~10⁻⁹ m）までを扱うため、**階層座標**（銀河→恒星系→惑星→局所シーン）を用いる。各階層は親に対する `f64` の変換を持ち、描画・GPU 計算は **カメラ相対座標** に変換してから `f32` 化する。
- 時間は `f64` 秒の世界時刻と、各プロセスの局所時刻を持つ。地質・生態系のように遅い過程は **履歴生成（history baking）**：時間を早送りして事前に状態を作る。

### 2.3 状態の表現（多表現）

| 表現 | 用途 |
|---|---|
| 剛体・多関節体 | 古典力学、機構 |
| 三角形／四面体メッシュ（位相変化可） | 変形、破壊、布、皮膚 |
| 粒子（ラグランジュ） | 粒状体、SPH、MPM の粒子、噴霧、塵、エアロゾル |
| 疎ボクセル格子（VDB 型） | 流体、温度、化学種濃度、煙、雲、屈折率場 |
| 高さ場・スペクトル場 | 海面波、地形 |
| エージェント | 群れ、群集、交通、生態系 |
| 層構造記述子 | 表面の酸化膜、水膜、塗膜、埃、皮膚の層 |
| 場の解析表現 | 重力場、遠方の天体、大気の基本状態 |

各表現は **フィールド** の集合を持つ（例：粒子の `position`, `velocity`, `temperature`, `species[]`）。フィールドは名前・単位・所有プロセスで登録される。

## 3. 現象モジュール（Process）

全ての現象は `Process` トレイトを実装する。一つのプロセスは一つ以上の用語 ID を担当する。

```rust
pub trait Process: Send + Sync {
    fn id(&self) -> ProcessId;                 // 例: "fluid.incompressible_ns"
    fn terms(&self) -> &'static [TermId];      // 例: [PH_05_001, PH_05_002, ...]
    fn reads(&self) -> FieldSet;               // 読むフィールド
    fn writes(&self) -> FieldSet;              // 書くフィールド
    fn tiers(&self) -> &'static [Tier];        // 実装済みのティア
    fn params(&self) -> &'static [ParamId];    // 依存するパラメータ
    fn stable_dt(&self, view: &WorldView, tier: Tier) -> Seconds;
    fn step(&mut self, ctx: &mut StepCtx, dt: Seconds, tier: Tier) -> Result<StepReport>;
    fn diagnostics(&self) -> &'static [DiagnosticView]; // 診断可視化
}
```

- `reads/writes` の宣言からスケジューラが依存グラフを組む。宣言にないフィールドへのアクセスは実行時エラー（デバッグビルド）とする。これにより並列開発でモジュール間の暗黙の依存が生まれない。
- `StepReport` には保存量の収支（質量・エネルギー・運動量）を含め、連成器が全体の保存を監視する。

### 3.1 確定 API（T-0010、リード設計 2026-12-21）

上のスケッチを次のとおり確定する。実装は `crates/echo-core/src/state/` と `crates/echo-core/src/process.rs`。

**フィールドと状態ストア（`echo_core::state`）**

```rust
pub struct FieldId(pub &'static str);            // 例: "osc.position"。名前空間は "<process 名前空間>.<量>"
pub struct ProcessId(pub &'static str);          // 例: "mech.harmonic_oscillator"
pub type FieldSet = &'static [FieldId];

pub struct FieldSpec {
    pub id: FieldId,
    pub owner: ProcessId,       // 書く権利を持つ唯一のプロセス（宣言の起点）
    pub dim: DimSig,            // 次元の実行時表現 [i8; 7]（units の Dim から生成）
    pub len: usize,             // 要素数（スカラー場なら格子点数・粒子数）
}

pub struct StateStore { /* FieldId -> Box<dyn Any + Send + Sync>（中身は Vec<Quantity<D>>）*/ }
impl StateStore {
    pub fn register<D: Dimension>(&mut self, spec: FieldSpec, init: Vec<Quantity<D>>) -> Result<(), StateError>;
    pub fn get<D: Dimension>(&self, id: FieldId) -> Result<&[Quantity<D>], StateError>;
    pub fn get_mut<D: Dimension>(&mut self, id: FieldId) -> Result<&mut [Quantity<D>], StateError>;
    pub fn spec(&self, id: FieldId) -> Option<&FieldSpec>;
    pub fn time(&self) -> Time;                         // 世界時刻
}
```

- 値は `Vec<Quantity<D>>` を `Box<dyn Any>` に格納し、取り出しは `downcast` で行う（`unsafe` 不要）。次元違いの取り出しは `StateError::DimensionMismatch { expected, found }`（`DimSig` で表示）。
- 同名の二重登録、`owner` 以外による書き込み宣言は `register`／スケジューラ登録時にエラー。

**プロセス（`echo_core::process`）**

```rust
pub enum Tier { T0, T1, T2, T3 }
pub struct ParamId(pub &'static str);                // echo-params の ID（T-0005 で型付き取得 API を追加）
pub struct DiagnosticView { pub name: &'static str, pub field: FieldId }

pub struct WorldView<'a> { /* &StateStore と reads 宣言 */ }  // stable_dt 用の読み取り専用ビュー
pub struct StepCtx<'a>  { /* &mut StateStore、reads/writes 宣言、プロセス ID */ }
impl StepCtx<'_> {
    pub fn read<D: Dimension>(&self, id: FieldId) -> Result<&[Quantity<D>], StateError>;
    pub fn write<D: Dimension>(&mut self, id: FieldId) -> Result<&mut [Quantity<D>], StateError>;
    pub fn time(&self) -> Time;
}

pub trait Process: Send + Sync {
    fn id(&self) -> ProcessId;
    fn terms(&self) -> &'static [TermId];
    fn reads(&self) -> FieldSet;
    fn writes(&self) -> FieldSet;
    fn tiers(&self) -> &'static [Tier];
    fn params(&self) -> &'static [ParamId];
    fn stable_dt(&self, view: &WorldView, tier: Tier) -> Time;
    fn step(&mut self, ctx: &mut StepCtx, dt: Time, tier: Tier) -> Result<StepReport, ProcessError>;
    fn diagnostics(&self) -> &'static [DiagnosticView] { &[] }
}
```

- 宣言違反の検出：`StepCtx::read` は reads ∪ writes に、`write` は writes に無いフィールドで `StateError::Undeclared { process, field, access }` を返す。この検査は `cfg(debug_assertions)` で常時、リリースビルドでは省略可（省略時も結果は同一であること）。
- `write` は同時に一つのフィールドだけ可変借用できる（Rust の借用規則に任せる）。複数フィールドを同時に書く場合は `write2::<D1, D2>(a, b)` を用意する。

**保存量の収支（`StepReport`）**

```rust
pub enum Conserved { Mass, Energy, MomentumX, MomentumY, MomentumZ, AngularMomentumZ, Charge }
pub struct Budget {
    pub kind: Conserved,
    pub before: f64, pub after: f64,   // SI 値（kind ごとに次元が決まる：kg, J, kg m s^-1 …）
    pub external: f64,                 // 境界・外部ソースからの正味流入（同じ単位）
}
impl Budget { pub fn residual(&self) -> f64 { self.after - self.before - self.external } }
pub struct StepReport { pub budgets: Vec<Budget>, pub substeps: u32 }
```

- `Budget` の値は `kind` で次元が一意に決まるため生 `f64` で持つ（例外として許可）。生成・参照には `Budget::energy(before: Energy, after: Energy, external: Energy)` などの型付きコンストラクタと `kind` ごとの型付きアクセサを用意し、プロセス側は型付き量だけを扱う。
- 連成器は `residual` の相対値を監視する（閾値は後続タスクで決める）。

## 4. スケジューラ

- **多重時間刻み**：光（瞬時）、音響（~10⁻⁵ s）、流体（~10⁻³ s）、熱（~10⁻¹ s）、化学（反応により 10⁻⁹〜10³ s）、生物（秒〜日）、地質（年〜百万年）が混在する。各プロセスは自身の安定刻みで進み、同期点でデータを交換する。
- **演算子分割**：既定は Strang 分割。剛性の強い組（燃焼の化学と流れ、電池の電気化学と熱など）は陰的連成または緩和法を使う。
- **イベント**：衝突、着火、破断、相変化の開始、雷の放電開始などは事象として検出し、刻みを細かくする。
- **決定論**：並列実行でも結果が同一になるよう、リダクション順序と乱数ストリームを固定する。

## 5. 連成器（Coupler）

プロセス間のやり取りは標準化された交換量で行う。

| 交換量 | 例 |
|---|---|
| 力・応力・圧力 | 流体→構造（旗のはためき、フラッター）、風→波 |
| 熱流束・温度 | 炎→物体、日射→地表、汗の蒸発→皮膚 |
| 質量・化学種 | 蒸発・凝縮、燃焼生成物、腐食生成物 |
| 運動量 | 噴流、反動推進 |
| 電磁場・電流 | 雷→空気の加熱、渦電流→加熱 |
| 放射（光） | 光輸送→吸収熱（閉ループ） |
| 光学特性 | 全プロセス→光学ブリッジ |
| 音源 | 衝突・気泡・乱流・燃焼→音響輸送 |

異なる表現間（粒子⇄格子⇄メッシュ）の写像は保存的補間を用いる。

## 6. 光学ブリッジ（echo-optmat）

echo の中核。**見た目の全てを状態から物理的に導く** 層である。

入力（例）：組成、相（固体・液体・気体・非晶質）、温度、密度、表面粗さ（多スケール）、結晶粒、酸化膜・水膜・汚れの層の厚さ、粒径分布、気泡分布、電子密度（プラズマ）、励起状態の占有数、血液の酸素飽和度、メラニン量、繊維方向……

出力：

- 分光複素屈折率 n(λ)+ik(λ)（物質データベースまたはモデル：Sellmeier、Drude–Lorentz、混合則）
- 表面散乱：多層膜（薄膜干渉）＋微小面 BSDF（粗さは物理量から）、異方性、再帰反射
- 体積散乱：散乱・吸収係数のスペクトル、位相関数（Lorenz–Mie を粒径分布で積分、氷晶は光線追跡で事前計算）
- 表面下散乱：層ごとの係数（皮膚、大理石、牛乳、葉）
- 放射：Planck × 分光放射率（温度場から）、線放射（励起化学種・プラズマ）、化学発光、生物発光、チェレンコフ放射
- 蛍光・燐光：再放射行列と寿命
- 屈折率場：温度・密度・組成から（蜃気楼、陽炎、シンチレーション）
- 偏光特性：ミュラー行列、複屈折テンソル（光弾性を含む）

材料は **物質レシピ**（組成と微細構造の記述）として定義し、RGB で直接指定しない。外部アセットの RGB テクスチャを取り込む場合は分光アップサンプリングを使い、その材料に「非物理入力」フラグを付けて再現メタデータに記録する。

## 7. 光輸送・音響輸送・観測者

詳細は `docs/02_light_transport_and_observer.md`。音響輸送は `docs/03_physics_domains.md` §17。

## 8. 詳細度制御（観測駆動シミュレーション）

真の目標がカメラ画像なので、計算の細かさは **画像への寄与** で決める。

1. **誤差予算**：出力画像の各画素に許容誤差（例：相対放射輝度誤差 1%、または色差 ΔE₀₀ < 1）を割り当てる。
2. **重要度の逆伝播**：カメラから光路を逆にたどり、画素に寄与する空間領域・物体・媒質に重要度を与える。鏡や水面に映るもの、影を落とすもの、光源も含む。
3. **因果の重要度**：画面外でも画面内に影響する現象（上流の流れ、熱源、音源、潮汐の原因となる月）には、影響の大きさに応じた重要度を伝播する。
4. **ティア選択**：各領域で、誤差予算を満たす最も安いティアを選ぶ。ティア間の切り替えは保存量を保つ写像で行い、切り替えによるポッピングを時間的に平滑化する。

この仕組みが「全現象を扱いながら現実的な時間で描く」ための最大の高速化手段である（`docs/05_performance.md`）。

## 9. 二つのエンジン：基準と高速

| | 基準（reference） | 高速（fast） |
|---|---|---|
| 目的 | 正しさの定義 | 制作で使える速度 |
| 実行 | CPU、`f64`、決定論 | GPU 中心、`f32` 混在、近似・キャッシュ・サロゲート |
| 要件 | 解析解・測定値と一致 | 基準と許容誤差内で統計的に一致 |

高速実装の追加は、基準実装との一致テスト（`echo-validate` の conformance スイート）を同時に追加することが条件である。

## 10. 未解明現象（用語集 §29）

未解明の現象は「仮説切替」として実装する。例えば球電は複数の仮説モデル（化学燃焼説、マイクロ波空洞説など）を T0 で用意し、パラメータで選ぶ。既定は「最も支持された現象論モデル」または「発生させない」とし、カードに不確かさを明記する。ムペンバ効果のように条件依存が議論されるものは、他モジュールの組み合わせで **発生するかどうかを検証する対象** として扱う。

## 11. crate とセクションの対応

| crate | 主に担当する用語集の分野 |
|---|---|
| echo-core | §1 基礎概念、§30 シミュレーション要素、§31 区別（メタデータ） |
| echo-params | 反事実パラメータ（全分野） |
| echo-micro | §2 素粒子・原子核（観測に必要な範囲）|
| echo-mech | §3 古典力学、§25 トライボロジー |
| echo-continuum | §4 変形・材料・破壊・粒状体 |
| echo-fluid | §5 流体 |
| echo-thermo | §6 熱・統計物理・相転移 |
| echo-em | §7 電磁気、§21 プラズマ |
| echo-optmat / echo-light | §8 光学（材料側／輸送側） |
| echo-atmos | §9 大気・気象 |
| echo-hydro | §10 海洋・水圏・雪氷 |
| echo-chem | §11 化学、§12 燃焼、§24 電気化学 |
| echo-geo | §13 地球・地質 |
| echo-bio | §14 生物・細胞、§26 生態系 |
| echo-body | §15 人体 |
| echo-perception | §16 感覚・知覚（観測者としての眼・耳・脳） |
| echo-acoustics | §17 音響 |
| echo-cosmos | §18 宇宙・相対論 |
| echo-complex | §19 複雑系（エージェント・解析ツール） |
| echo-observer | §20 計測、§28 撮像装置 |
| echo-solidstate | §22 固体物理 |
| echo-soft | §23 ソフトマター |
| echo-everyday | §27 日常・調理（他モジュールの合成レシピ） |
| echo-hypotheses | §29 未解明現象 |

## 12. 1フレームのデータフロー

1. シナリオがパラメータ・初期状態・観測者を設定する。
2. 詳細度制御が前フレームの重要度から各領域のティアを決める。
3. スケジューラが現象グラフを露光時間分（＋必要な先行時間）進める。
4. 光学ブリッジが露光中の時刻サンプルに対して光学特性を構築する。
5. 光輸送が露光時間内の時刻・波長・偏光をサンプリングして放射輝度を求め、観測者に渡す。
6. 観測者が光子数→電荷→ノイズ→読み出し→RAW を生成する。
7. 重要度マップを更新し、出力と再現メタデータ（使ったモデル、ティア、非既定パラメータ、非物理入力）を書き出す。
