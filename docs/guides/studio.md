# echo studio の使い方

起動: `cargo run --release -p echo-studio -- [モデル | プロジェクト]`。macOS のアプリにするには `crates/echo-studio/bundle.sh`。
画面なし: `echo-studio render <ファイル> --out a.png --size 1280x720 --spp 256`、変換の確認は `echo-studio report <モデル>`。

1. GLB / glTF / OBJ をウィンドウにドロップする。読み込み結果に、材質をどう変換したかが出る。
2. 大きさを確かめる。違うときは「配置」の mm / cm / inch / feet を押す。echo は実寸で計算する。
3. ハンドルか G（移動）R（回転）S（拡大）で置く。続けて X / Y / Z で軸を固定する。
4. 「実際の光」で echo の計算を見る。「レンダリング」で最後まで計算し、PNG か EXR に保存する。

**形式は GLB を勧める。** Blender の OBJ はガラスの透過を書き出さないので、名前から推定するしかない。

## 材質の変換

| ファイル | echo |
|---|---|
| 色（Kd, baseColor）と画像 | D65 の下で同じ色になる最も滑らかな反射スペクトル |
| 金属（metallic, Pm, Blender の illum 3） | 垂直反射率が元の色になる n, k（金・銀・銅は実測値を提案） |
| 粗さ（roughness, Pr） | GGX の α = 粗さ²。画像は平均値 |
| Ns | Blender 製なら書き出し式の逆、ほかは α = √(2/(Ns+2)) |
| 透過（transmission, illum 4/6/7/9, 名前） | 屈折する立体。開いた形状は厚さ 3 mm の板 |
| 透過色、KHR_materials_volume | 内部の吸収係数（Beer–Lambert） |
| 切り抜き（alpha, map_d） | 0.5 を境に、ある・ない |
| 発光 | 1.0 を 80 cd/m²（sRGB の基準白）とみなす |
| 点光源・スポット（glTF） | 同じ光度の半径 5 cm の球 |
| 滑らかな法線 | 形状の細分割 |

使わないもの: 塗装や樹脂のつや、法線マップ、バンプ、クリアコート、シーン、異方性、薄膜、焼き込みの陰（occlusion）、アニメーション（初期姿勢で読む）。
読めないもの: FBX、.blend、USD、Draco / meshopt 圧縮、KTX2。
