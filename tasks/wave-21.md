# wave 21 — 残りの現象を 3D の場面へ（5 体並列）

ユーザーの依頼（2026-12-27）：「render に"すべて"の現実世界の挙動を再現する。実装はリードが指示し、実行役は Claude Opus 5.6（エフォート中）のサブエージェント最大 5 体。リードは成果を render などにつなぐ」。

始めの状態：用語 1378 のうち、進捗表に「3D」とあるものは 202。進捗の数え方は coverage の備考の `3D:`。

## 共通の決まり（全カード）

**担当パス**：`crates/echo-phenomena/src/<担当>.rs` だけ。長くなるときは `src/<担当>/*.rs` を子モジュールにしてよい。ほかのファイル（`lib.rs`、`shapes.rs`、`stuff.rs`、`coverage/`、`params/`、`docs/`、ほかの crate）は変えない。直したい点や足りない部品は、最終報告に書く。

**手本**：`crates/echo-phenomena/src/ice.rs`（形）、`weather.rs`（煙・雲）、`flows.rs`（流れ）、`electric.rs`（光る物）。部品は `shapes.rs`（`Surf`）、`fields.rs`（`tabulate`、`cloud`）、`surfaces.rs`（`clear`、`matte`）、`stuff.rs`（自然の素材）、`places.rs`（`herd`：同じ形を多数）、`gallery.rs`（`View`、`Light`、`Setting`）。

**物理**
1. 計算は、まず分野の crate にある実装を使う（`grep -rn 'PH-xx-yyy' crates --include='*.rs'`）。無ければ担当ファイルの中に書く。
2. 形・大きさ・色・明るさは、式か測定値から決める。絵のためだけの形や乱数を使うときは、`about` に「〜は乱数」「〜は決まった形」と正直に書く。
3. 既定値は現実の値。出典を書く。照合していない値は `unverified` と書く。出典を作り話で書かない。
4. 目に見えない現象は、**それを目に見せる現実の道具や結果** の形で置く（例：放射線は霧箱の飛跡、音は砂や炎の列、応力は偏光）。そういう現実の姿が無い用語には項目を作らず、報告に「見える形が無い」と書く。説明図・文字・矢印を場面に置かない。
5. `terms` には、その項目が本当に計算して見せている用語だけを書く。数を増やすために関係の薄い用語を足さない。
6. 核・爆発は見た目だけ（AGENTS.md §5）。

**見た目**：目標は写真のように見えること。一色の面や何もない床は不可。自然の素材を使い、`SETTINGS` に置く場所を書く。`SETTINGS` に無い項目は、自分で周りを作る。絵を描いて `Read` で実際に見て、写真と違って見える所を直す。最低 2 回は見直す。

**動き**：時間で変わる現象は `duration` を入れ、`time` で形が連続して変わるようにする（連番の動画に使う）。

**重さ**：既定の入力で、`build` は 1 項目 10 秒以内（3 スレッド）、三角形は 200 万以下。

**計算機を分け合う**：ほかに 4 体が同時に動く。全コマンドの前に `export CARGO_BUILD_JOBS=3 RAYON_NUM_THREADS=3`。ワークスペース全体の検査（`cargo xtask check`、`--workspace`）は走らせない（リードがまとめて行う）。

**確認**
```bash
cargo run --release -p echo-phenomena --example gallery -- <出力フォルダ> 240 48 <id> <id:time=1.5>
cargo fmt -p echo-phenomena && cargo clippy --release -p echo-phenomena --all-targets -- -D warnings
ECHO_ENTRIES=<id,id,...> cargo test --release -p echo-phenomena --test catalogue
cargo test --release -p echo-phenomena --lib <担当>
```
担当ファイルに `#[cfg(test)] mod tests` を置き、項目の主な量（高さ、速さ、間隔、角度など）を、実装と独立に求めた値（解析解、保存則、文献の値）と比べる。

**コミット**：自分の worktree のブランチに、2〜4 項目ごと。形式は `feat(phenomena): ... [PH-..] [T-xxxx]`。末尾に `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`。main や int には触らない。push しない。

**止まらずに進む**：一つの項目がうまくいかないときは、2 通り試して駄目なら飛ばして次へ進み、報告に書く。全項目が終わるか、飛ばす理由がそろうまで続ける。

**最終報告**（600 字以内）：ブランチ名とコミット、項目ごとに `id: 用語 ID`、飛ばした用語と理由、写真と違って見える所、共有の部品への要望。

## カード

項目の名前と分け方は目安。よりよい形があれば変えてよいが、`id` はほかのカードの名前と重ねない。

### T-0480 `splash` — 液体（済んでいる項目は `phenomena.md` を見る）
- `crown_splash` 液滴の衝突と王冠（05-065、05-042）／`drop_merge` は同じ項目の時刻でもよい
- `boiling_pot` 鍋の沸騰、泡の核から膜まで（05-018、06-020、06-025、06-043）
- `leidenfrost` 熱い鉄板で浮く滴（05-064）
- `sink_vortex` 排水の渦（05-070、05-005）
- `honey_coil` 蜂蜜の折り返しと巻き（05-027、05-072）
- `rayleigh_taylor` 重い色水が指になって沈む（05-056）、`kelvin_helmholtz` 二層の巻き波（05-057、05-034）
- `viscous_fingers` ガラス板の間の指（05-059、05-047）
- `benard_cells` 温めた薄い油の六角の模様（05-058、05-061）
- `wine_tears` ワインの涙（05-063、05-061）、`coffee_ring` コーヒーの輪（05-062、05-019）
- `breaking_wave` 浜で巻いて砕ける波（05-038、05-010）、`fountain` 噴水と霧（05-053、05-043）
- `ink_in_water` 水に落ちたインク（05-025、05-026、06-005）、`jet_transition` 蛇口の滑らかな流れと乱れた流れ（05-002、05-004）
- `cornstarch` 振動板の上のとろみ水（05-074）、`propeller_cavitation` 羽根の先の泡（05-017）

### T-0481 `breakage` — 材料と破壊
- `broken_window` 球の当たったガラス（04-008、04-028、04-052）、`thermal_shock` 熱いコップに冷水（04-047）
- `necked_bar` 引いて切れた丸棒、くびれと杯形の破面（04-030、04-009、04-002、04-006）、`bent_spoon`
- `peeling_tape` はがれるテープ（04-018、04-017）、`torn_paper` 破れた紙（04-051）、`crumpled_paper` 丸めた紙の折り目（04-064）
- `rubber_band` 伸びて細くなるゴム（04-044、04-043）、`silly_putty` 流れて垂れる粘弾性（04-003、04-004、04-005）
- `brazil_nut` 振ると大きい粒が上がる（04-059、04-024）、`hopper_arch` 詰まった漏斗（04-025、04-057）
- `metal_grains` 腐食液で見えた金属の粒と双晶（04-035、04-033、04-034）、`damascus`/`pearlite` は任意
- `split_wood`・`chips` 削り屑（04-053、04-050）、`worn_step` すり減った石段（04-014、04-015）
- `cleaved_calcite` へき開（04-049）、`fatigue_surface` 疲労の縞の破面（04-010）、`shape_memory` 温めて戻る針金（04-040、04-041）
- `corroded_pipe` 腐食した管（04-016、11-051）、`swollen_gel` 水を吸って膨らむゲル（04-068）、`warped_board` 反った板（04-066、04-042）、`delaminated` 層のはがれ（04-069）

### T-0482 `sky` — 空の珍しい姿
- `sandstorm` 砂嵐の壁（09-051）、`supercell` 回る積乱雲（09-045、09-022 は除く）、`gust_front` 棚雲（09-043、09-044）、`hailstones` 雹の断面と地面の雹（09-046、09-047）
- `radiation_fog` 谷の朝霧と逆転層（09-022、09-011、06-056）、`kelvin_clouds` は `splash` と重なるので雲だけ任意、`mammatus` 任意
- `drifting_snow` 地吹雪（09-050）、`rime_tree` 樹氷（09-019、09-020、09-049）
- `sun_pillar` 太陽柱（08-114）、`crepuscular_rays` 薄明光線（08-111）、`green_flash` グリーンフラッシュ（08-110）、`belt_of_venus` 任意
- `noctilucent` 夜光雲（09-062）、`sprites` スプライト（09-063）、`airglow` 大気光（09-064）、`zodiacal_light` 黄道光（18-041）
- `earthshine` 地球照の三日月（08-116）、`solar_eclipse`・`lunar_eclipse` 日食と月食（18-052）、`volcanic_sunset` 任意
- `smog_city` 光化学スモッグ（09-058、09-037）、`cold_front` 前線の雲の列（09-031）

### T-0483 `terrain` — 大地と水辺
- `eruption` 噴火と噴煙（13-009、13-007、13-008）、`pyroclastic_flow` 火砕流（13-010）、`geyser` 間欠泉（13-026、13-027）
- `landslide` 地すべり（13-016）、`debris_flow` 土石流（13-017）、`rockfall` 落石（13-029）、`liquefaction` 液状化で傾いた建物と噴砂（13-018）
- `folded_strata` 褶曲した地層（13-003、13-015、13-036）、`fossil` 化石（13-038）、`tafoni` 風化した岩（13-012）
- `limestone_cave` 鍾乳洞（13-020、13-019、11-018）、`alluvial_fan`・`delta` 扇状地と三角州（13-034、10-019）
- `glacier` 氷河の流れと裂け目（10-015、10-016）、`ice_calving` 氷の崩落（10-037、10-038）、`sea_ice` 氷盤と圧力の尾根（10-012、10-013、10-014）、`permafrost_polygons` 凍土の多角形（10-018、10-036）
- `tsunami` 岸に着く津波（05-039）、`whirlpool` 渦潮（10-024、10-007）、`rogue_wave` 巨大波（10-025、10-009）、`rip_current` 離岸流（10-020、10-021）、`tide_flat` 干満（10-006）

### T-0484 `kitchen` — 家の中の化学と熱
- `frost_window` 窓の霜（05-024、05-023、06-023 済）、`cold_glass` 氷の入ったコップの結露（27-021、06-045、05-020、05-021）
- `fried_egg` 固まる卵（27-001）、`caramel` カラメル（27-005）、`bread_dough` 膨らむ生地と切った断面（27-008、14-036）、`deep_fry` 揚げ物の泡（27-009）、`cut_apple` 切り口の褐変（27-006）、`chocolate_bloom` 白くなったチョコ（27-011、11-057）
- `curled_paper` 反った紙（27-013）、`wet_cloth` 濡れた布（27-014、05-048）、`ink_stain`・`wicking` にじみ（27-016、05-047）、`dusty_shelf` 埃（27-019）、`moldy_bread` カビ（27-020、14-066）
- `salt_crystals` 食塩とミョウバンの結晶（11-020、11-062）、`copper_plating` めっき（11-053、11-013）、`chemical_garden` 任意、`precipitate` 沈殿（11-019）、`indicator` 指示薬の色と中和（11-014、11-015、11-041）
- `dissolving_sugar` 溶ける角砂糖ともや（11-016、11-017）、`fizzing_acid` 石灰と酸（11-007）、`thermochromic` 温度で変わる色（11-056）、`soap_clean` 洗浄（27-015、23-005）、`oil_water` 乳化と分離（23-006、23-007）

### T-0485 `mechanics` — 動き
- `spinning_top` こま（03-008、03-009、03-010、03-002）、`gyroscope` 任意、`spin_faster` 回る椅子（03-051、03-038）、`race_down_ramp` 坂を転がる輪と球（03-037、03-038、03-027）
- `coupled_pendulums` 連成振り子（03-046）、`swing_pumping` 任意、`driven_springs` 共振するばねの列（03-018、03-019、03-057、03-017）、`parametric` 上下に振る倒立振り子（03-047、03-036）
- `rotating_bucket` 回る水の放物面（03-031）、`foucault` 砂に描く振り子（03-032、03-037 除く）、`ballistic_trail` 連続写真の衝突（03-022、03-012、03-040）
- `water_rocket` 水ロケット（03-044、03-045）、`paper_plane` 揚力（03-029、05-050）、`curve_ball` 曲がる球と煙の線（05-051）、`falling_leaves` 落ち葉（05-089）、`waving_flag` 旗（05-080、05-009）、`ball_in_jet` 噴流に浮く球（05-052、05-050）、`vibrating_wire` 渦で震える線（05-079）
- `jump` 任意、`slip_ladder` 任意、`thread_spool` 任意、`gear_train` 歯車（03-039）、`ice_skater` 滑り（03-026、03-056）、`rock_on_slope` 静止摩擦（03-025）
- `hydroplaning` 水の上のタイヤ（25-011、25-012）、`brake_disc` 赤熱するブレーキ（25-009、25-006）、`roller_bearing` 接触（25-002、25-008）

### T-0486 `waves` — 見える波と音
- `guitar_string` 弦の振動（17-035、17-038、17-011）、`drum_head` 膜（17-036）、`rubens_tube` 炎の列（17-012、17-011）、`kundt_tube` 粉の縞（17-011、17-003、17-006）、`wine_glass` 共鳴で震えるグラス（17-012、17-023）、`tuning_fork_water` 水面をたたく音叉（17-023）、`speaker_membrane` 任意
- `ripple_tank` 水槽の回折と干渉（17-009、17-010、10-009）、`ripple_refraction` 浅瀬での屈折（17-008）
- `vapour_cone` 音速の飛行機の雲（17-026、05-014、05-015、05-012、05-016、06-040）、`schlieren_bullet` シュリーレンで見た弾の衝撃波（05-015）、`shock_diamonds` 噴流のひし形（05-053、05-016）、`doppler_ripples` 動く源の波紋（17-017）
- `sonoluminescence` 光る泡（17-047、17-022）、`acoustic_streaming` 煙の流れ（17-045）、`ultrasonic_fog` 超音波の霧（17-018、05-043）
- `seismic_surface` 地震波で揺れる地面（13-005、17-024）、`slinky` 縦波（17-001）、`edge_tone` 笛の口の煙（17-034）、`singing_sand` 任意、`water_hammer` 任意

### T-0487 `particles` — 放射線・プラズマ・固体
- `cloud_chamber` 霧箱：アルファ・ベータ・宇宙線・対生成（02-024、02-025、02-023、02-011、02-051、06-044、02-049、02-053）
- `electron_beam_ring` 磁場で曲がる電子の輪（07-034、21-005、02-006）、`crt_trace` 任意、`electron_diffraction` 電子の回折の輪（02-013、02-012、22-001）、`double_slit` 一粒ずつの干渉縞（02-014、02-013、20-005）
- `plasma_globe` プラズマ球（21-001、21-002、21-014）、`tokamak_glow` 磁場に閉じたプラズマ（21-012、21-006）、`z_pinch` 細く絞られた放電（21-010、21-011）、`solar_prominence` 紅炎と再結合（21-007、21-009、18-017）
- `radium_dial` 自発光の文字盤（02-023、08-057）、`fog_of_gammas` 任意、`reactor_decay_glow` 任意（見た目だけ）
- `crystal_shapes` 結晶の形：石英・蛍石・黄鉄鉱（22-001）、`colour_centres` 色中心（22-006）、`quasicrystal` 準結晶の面（22-016）、`opal` オパール（08-091 済、23-001）、`led_chip` 光る半導体（22-004、22-005）、`liquid_crystal` 偏光で見た液晶（23-013、06-053）、`perovskite_glow`・`exciton` 任意（22-008）、`ferroelectric_domains` 任意（22-010）、`magnetic_domains` 磁区の偏光像（07-059、08-072 除く）

### T-0488 `bench` — 光学の実験台
- `prism` 分散（08-038、08-008）、`newton_rings` ニュートンリング（08-105、08-030）、`speckle` スペックル（08-103）、`moire` モアレ（08-104）、`slit_diffraction` 回折と回折限界（08-050）、`optical_fibre` 曲げたファイバー（08-118、08-009）
- `water_stream_light` 任意、`lens_aberrations` レンズの像：球面・コマ・非点・色（08-041〜046）、`magnifier` 虫眼鏡の焦点（08-047、08-051）、`brewster` 偏光で消える反射（08-079）、`circular_polarizer`（08-036、08-037）
- `glow_stars` 燐光（08-062）、`fireflies` 蛍（08-064、14-037）、`dinoflagellates` 夜光虫の波（08-064、14-037）、`shg_crystal` 緑に変わるレーザー（08-069、08-070）、`supercontinuum` 任意（08-071）
- `optical_trap` 光ピンセットの粒（08-075、08-073）、`gold_film` 表面プラズモン（08-100）、`brushed_metal`・`hair_gloss` 異方性反射（08-083）、`twinkling_star` 星のまたたき（08-109、05-003 済）、`colour_bleeding` 色のうつり（08-085、08-088）
- `penumbra` 半影（08-087）、`sky_polarization` 偏光板で見た空（08-106）、`thermal_lens` 任意（08-119）、`two_photon` 任意（08-096）、`mirror_maze` 任意（08-005、08-006）

### T-0489 `living` — 生き物と体
- `opening_flower` 開く花（14-065）、`germination` 発芽（14-064）、`leaf_stomata` 葉の裏の気孔（14-061、14-060）、`wilted_plant` しおれ（14-062）、`photosynthesis_bubbles` 水草の泡（14-034）、`autumn_leaves` 紅葉（14-065、14-050 除く）、`mimosa` 任意
- `cell_division` 顕微鏡の分裂（14-024、14-041）、`bacteria_colony` コロニー（14-053、14-054）、`blood_smear` 赤血球（14-033、05-…は除く）、`osmosis_cells` しぼむ細胞（14-009、14-005）、`cilia` 繊毛の波（14-046）、`mycelium` 菌糸の輪（14-066）、`chemotaxis` 任意
- `chameleon` 体色の変化（14-068）、`jellyfish` 光るクラゲ（14-037、14-041 除く）、`lichen_symbiosis`・`coral` 共生（14-071）、`blood_clot` 任意
- `eye_closeup` 虹彩・瞳孔・まばたき・涙（16-004、15-027、15-028）、`sweating_skin` 汗（15-016、15-015）、`wrinkles` 指のしわと変形（15-042）、`scab` 傷の治り（15-033、14-032）、`hair` 髪（15-043、08-083）、`breath_in_cold` 白い息（15-013、05-020）、`sneeze` くしゃみの飛沫（15-026）、`walking_figure` 歩行の連続写真（15-007、15-006、15-003）、`veins` 透けて見える静脈（15-010）、`goosebumps` は済み

### T-0490 `cosmos` — 宇宙
- `spiral_galaxy`（18-024）、`galaxy_collision`（18-050）、`lensed_arcs` 暗黒物質のレンズ（18-025、18-005）、`cosmic_web` 任意（18-051）
- `star_forming_nebula`（18-014、18-016）、`supernova_remnant`（18-018、18-046）、`planetary_nebula` と白色矮星（18-044）、`nova` 新星（18-045）、`pulsar` パルサー（18-019、18-020）、`relativistic_jet`（18-023）、`kerr_hole` 回る穴（18-047）
- `sun_disc` 黒点・紅炎・周縁減光（18-017、18-015）、`solar_corona`（18-016、18-027）、`magnetosphere` 任意、`protoplanetary_disc`（18-043）、`tidal_moon` 潮汐で熱い衛星（18-004、18-034）、`ring_gaps` 共鳴の隙間（18-035）、`trojan_asteroids`・`three_body` 軌跡の長時間露光（18-036、18-037、18-002、18-003）
- `escaping_atmosphere`（18-042）、`redshift_field` 遠い銀河ほど赤い（18-012、18-011）、`relativistic_street` 光速に近い移動の眺め（18-009、18-008、18-010 済）、`water_ball_orbit` 無重力の水（18-055）、`seasons` 四季の影（18-054）、`free_fall_flame` は `burning`

### T-0491 `burning` — 火の広がりと爆風
- `match_strike` 着火（12-001、12-030、12-011）、`flame_front` 管を進む火炎（12-002）、`smoulder` くすぶる紙の縁（12-012、12-024、12-025）、`log_char` 炭のひび（12-024）、`microgravity_flame` 球の炎（12-019）、`fire_whirl` 火災旋風（12-020）
- `room_fire` 部屋の煙層とフラッシュオーバー（12-021、12-034）、`backdraft`（12-022）、`wildfire` 森の延焼（12-023、26-016 任意）、`burning_drip` 溶けて垂れる樹脂（12-036）、`candle_out` 消した後の煙と再着火（12-015、12-016、12-033）
- `blast_wave` 爆風の見え方（12-014、12-032、見た目だけ）、`dust_explosion`（11-055、11-024、見た目だけ）、`steel_wool` 燃える鉄綿（11-012、11-023）、`thermite_glow` 任意（見た目だけ）、`gas_stove_yellow` 不完全燃焼（12-028）、`flicker` ろうそくのゆらぎ（12-027）、`limelight` 任意

### T-0492 `currents` — 電気・電池・固体の光
- `static_hair`・`charged_balloon` 静電気（07-001、07-002、07-047、07-004）、`tesla_coil`（07-049、07-051、07-015）、`spark_gap`（07-051、07-005）、`van_de_graaff` 任意、`st_elmo` 先端の光（07-049）
- `induction_heating` 赤くなる鋼（07-036、07-013、07-038）、`eddy_brake` 銅管の中を落ちる磁石の連続写真（07-016）、`electromagnet` 任意（07-012 済）、`hysteresis` 任意、`paramagnetic_oxygen` 磁石につく液体酸素（07-020）、`floating_graphite`（07-021）
- `electrolysis` 水の電気分解（11-052、24-009）、`lead_tree`・`zinc_dendrites` 金属の枝（24-005、11-053）、`swollen_battery` 膨れた電池（24-006、24-007 は見た目だけ）、`potato_battery` 任意（11-027、24-001）
- `solar_panel`（07-057、22-004）、`led_strip` 任意、`vacuum_tube` 熱電子の真空管（07-053、07-056）、`thermocouple` 任意（06-034、06-033）、`peltier_frost` 冷えて霜のつく素子（06-035）、`glowing_resistor` 発熱する線（07-007、07-006）、`microwave_grape` 任意（07-037）、`er_fluid` 電場で並ぶ粒（07-070、07-003）、`piezo_lighter` 任意（07-043）、`fluorescent_lamp`（07-055 除く、07-052 済）、`triboluminescence` 任意

### T-0493 `complexity` — 複雑さと生態
- `double_pendulum` 長時間露光の軌跡（19-002、19-003）、`strange_attractor` 任意、`metronomes` そろうメトロノーム（19-008、19-032）、`snowflake` 雪の結晶（19-004、09-016、19-016）、`phase_separation` 二液の分離（19-012、06-051、06-052）、`percolation` しみ通る水（19-013）、`sandpile_avalanche`（19-030、19-015）
- `traffic_jam` 上から見た渋滞（19-011）、`crowd` 人の流れ（19-037）、`flocking_fish` 任意、`branching_river` 任意、`crack_network` 任意、`defects` 液晶の欠陥（19-034）、`random_walk`/`brownian` 顕微鏡の粒（06-015、19-019、06-001）、`hysteresis_ribbon` 任意（19-022、19-023）、`network_spread` 任意
- `algae_bloom`（26-014）、`forest_succession`（26-008、26-003）、`rotting_log`（26-007、26-005）、`dandelion_seeds`（26-010）、`bee_pollination`（26-009）、`migrating_geese`（26-011）、`invasive_vines` 任意（26-013）、`predator_prey` 任意（26-002）、`population_growth` 任意（26-001）
- `coagulation` 固まる乳（23-002、23-003、23-009）、`foam` 泡の山（05-046、23-005）、`micelles` 任意、`electrophoresis` ゲルの帯（23-014）

### T-0494 `globe` — 軌道から見た地球
- `hurricane` 熱帯低気圧（09-029）、`midlatitude_cyclone` 温帯低気圧（09-030、09-031）、`global_clouds` 大循環の雲の帯（09-040、09-042、09-008、09-003、09-002）、`monsoon` 任意、`open_cells` 海の上の雲の細胞（09-010）、`gravity_wave_clouds`（09-032、09-053）、`ship_tracks`（09-036、09-037）、`karman_islands` 島の後ろの雲の渦（05-010）
- `ocean_eddies` 植物プランクトンの渦（10-001、10-002、10-004）、`river_plume` 任意、`sea_ice_edge`（09-065、10-012）、`internal_waves_glint` 任意（05-034）、`enso` 海面水温は見えないので任意、`dust_plume` 海を渡る砂（09-051）、`night_lights` 任意、`limb_airglow` 縁の大気光（09-064）、`thunderstorm_flashes` 任意（09-024）、`ozone_limb` 青い縁（09-060）、`urban_heat_snow` 任意（09-057）、`seasonal_earth`（18-054）

### T-0500 `sounds` — 現象の音
担当ファイルは `crates/echo-phenomena/src/sounds.rs`（と `src/sounds/*.rs`）。`Voice`（1 m での音圧、Pa、48 kHz、置き場所）を現象ごとに作り、表 `SOUNDS` に足す。伝わり方（距離、空気、壁、頭、ドップラー）は `echo-cli` の `ears.rs` がするので入れない。録音や効果音の素材は使わず、物理から波形を計算する。大きさ（dB）を文献の代表値と比べる検査を置く。
- 雷鳴（09-027、稲妻の折れた道の各部から。遠いほど長く鳴る）、焚き火のはぜ、ガスバーナー、蛇口と滴（17-022：ミンナールトの泡）、海の波、雨、炭酸の泡、滝、砕ける波
- ドミノ、積み木、むちの先の衝撃波（17-026）、鎖、砂山、クラドニの板、弦・膜・笛・グラス（17-033〜039）、うなり（17-025）
- アークと火花、ネオン管のうなり、超音波で浮く玉（聞こえない）、竜巻と風（17-040、17-041）、飛行機、爆風、割れるガラス、足音、心音・呼吸・声（15-012、15-013、15-025）、虫と鳥、ブレーキ鳴き（25-010、17-042）、ハウリング（17-044）は任意
- その時点で目録にある項目だけを対象にする（`echo-cli phenomena` の一覧）。

## リードの仕事（T-0495〜）
- T-0495 `echo-cli render` に現像（にじみ、階調、明暗の圧縮、ざらつき除去）をつなぐ。**済**（`[photo]`）
- T-0496 `[[phenomenon]]` の時刻を進める連番の出力。**済**（`--play 始:終 --frames 枚数`）
- T-0497 カメラ：動きのぶれ（28-002）、ローリングシャッター（28-003）、周辺減光（28-007）、ブルーミング（28-005、`[sensor] blooming`・`smear`、**済**）、Studio のセンサーのざらつき。動きのぶれ・ローリングシャッター（`[motion]`）とざらつき、JPEG（28-011）は**済**。
- T-0498 見ている側（眼）の現像（§16）。**済**（`[eye]`）
- T-0499 音の出力（§17）。両耳までの伝わり方は**済**（`[ears]`、`echo-cli/src/ears.rs`）。声は `sounds.rs` の表に足していく（T-0500）。
- T-0501 測定器のモニター（`[[screen]]`）：目で見えない現象を、ラボの絵と曲線で場面に映す。**済**。全 1378 用語が「3D」か「画面」のどちらかで写る。
- 統合、coverage の更新、既知の誤り（ろうそくの炎の先の青：**済**）。
