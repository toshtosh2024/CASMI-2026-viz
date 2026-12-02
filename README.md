# CASMI 2026 LC-MS/MS データ可視化

Kaggle コンペティション `enveda-CASMI26-molecule-id-mass-spectra`（LC-MS/MS スペクトルから分子構造 SMILES を予測・MRR@25 評価）のデータ特性を多角的に分析するための集計パイプラインおよび静的可視化サイト（GitHub Pages: `docs/`）です。

## 目的

チーム内で化学・ML の両面から以下を把握し、モデル改善や前処理・CV・候補再ランキングの仮説立案につなげることを目的としています。

1. **概要**: 11 種類の `ingest_lib` と `test(example)` の規模・1 構造あたりスペクトル本数・装置構成（`timsTOF` 比率等）
2. **構造の重なり**: `structures.parquet` の `metric_key` 基準でのライブラリ間重複・固有構造率・`enveda-np-examples` カバー率
3. **化学特性**: 単同位体質量（hidden test 範囲 157–1,159 Da, 中央値 348 Da との比較）、Van Krevelen 図（差分表示対応）、元素含有率、分子記述子（NP-likeness score 等）、23 種の部分構造 SMARTS
4. **化学空間**: Morgan FP (r2, 2048 bit) → TruncatedSVD → t-SNE による 2D 埋め込み
5. **最近傍類似度**: `enveda-180` / 公開ライブラリ / `train` 全体に対する最近傍最大 Tanimoto 類似度
6. **取得条件**: `adduct`（hidden test 10 種 + other）、イオン化モード、衝突エネルギー（単一 vs マージ）、ピーク数、`base_peak_intensity`、`precursor_error_ppm`、`Δm (Da)` vs `precursor_mz`
7. **スペクトル特性**: エントロピー、ピーク数、precursor 残存率・相対強度、ニュートラルロス（既知 24 種に名称付与）、低質量診断イオン、Mass Defect 2D 分布、CE 帯別推移
8. **同一構造のライブラリ間類似度**: `enveda-np-examples` vs 他ライブラリの同一 `metric_key`・同一イオン化モード間の cosine 類似度、`|ΔCE|` 依存性、`enveda-np-examples` の分子あたりスペクトル構成

## 公開方針（厳守）

このリポジトリおよび GitHub Pages は **public** です。コンペデータの個別レコードは一切出力・公開しません。

- **非公開（出力禁止）**: 個別のピーク列（`ms2_mzs`, `ms2_normalized_intensities`）、`normalized_smiles`、`inchikey`、`inchikey14`、`metric_key`、個別の分子式
- **公開対象**: ライブラリ別の集計値（件数・割合・ヒストグラム・分位点・行列）および識別子を持たない 2D 埋め込み座標（`x`, `y`, 所属ライブラリビットマスク, 質量, NP score, 環の数）のみ
- **自動検査**: `pipeline/build_eda.py` の最終段（Stage 9）で出力された全 JSON を読み直し、全キー・全文字列値が `structures.parquet` の `normalized_smiles` / `inchikey14` / `metric_key` と一致しないことを検証します。1 件でも一致した場合は生成した全 JSON を削除し、非ゼロ終了コードで停止します。

## ディレクトリ構成

```text
.
├── pyproject.toml                 # uv 依存・ruff・pytest 設定
├── pipeline/
│   ├── build_eda.py               # Kaggle CPU script kernel 用単一ファイル集計スクリプト
│   ├── kernel-metadata.json       # Kaggle API push 用メタデータ
│   └── synthetic.py               # テスト・ローカル確認用の合成データ生成（build_eda から非参照）
├── scripts/
│   └── make_sample_data.py        # 合成データで docs/data/*.json を生成するローカル確認用スクリプト
├── tests/
│   └── test_build_eda.py          # エンドツーエンド・プライバシー・t-SNE フォールバックの pytest
└── docs/                          # GitHub Pages ルート
    ├── .nojekyll
    ├── index.html
    ├── assets/
    │   ├── app.js
    │   └── style.css
    └── data/                      # 集計 JSON 置き場（実データは Kaggle 出力で置換）
```

## ローカル検証・プレビュー手順

前提: [uv](https://docs.astral.sh/uv/) がインストールされていること（Python 3.11+）。

```bash
# 1. テスト実行（4 ライブラリ・合成データ・privacy check・t-SNE フォールバック確認）
uv run pytest

# 2. Lint チェック
uv run ruff check .

# 3. 合成データで docs/data/*.json を生成してローカル確認
uv run python scripts/make_sample_data.py
python -m http.server -d docs 8000
# ブラウザで http://localhost:8000 を開く
```

## 実データでの再生成手順（Kaggle CPU Kernel → GitHub Pages）

1. Kaggle API で `pipeline/` を push して CPU kernel を実行します（`pipeline/kernel-metadata.json` にコンペデータ・処理済み `structures.parquet`・RDKit wheel データセットを設定済み。`build_eda.py` は引数なしで `/kaggle/input` を探索し `/kaggle/working/viz` へ出力します）。

```bash
kaggle kernels push -p pipeline
```

2. 実行完了後（目安: CPU 4 コアで 1.5 時間以内）、出力ディレクトリ（`viz/`）内の全 JSON ファイル（`meta.json`, `overview.json`, `overlap.json`, `chemistry.json`, `chemspace.json`, `neighbors.json`, `acquisition.json`, `spectra.json`, `crosslib.json`）をダウンロードします。

```bash
kaggle kernels output tosh17/casmi26-viz-eda -p /tmp/casmi26-viz-out
cp /tmp/casmi26-viz-out/viz/*.json docs/data/
```

3. 念のためローカルで `docs/data/` の合計サイズ（8 MB 以内）とブラウザ表示を確認し、GitHub へ push して GitHub Pages（Branch: `main`, Folder: `/docs`）を有効化します。
