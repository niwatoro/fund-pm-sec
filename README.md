# SECの実データで検証するファンド類似度

[Lakhani & Lakhani (2026), arXiv:2612.41277v1](https://arxiv.org/abs/2612.41277v1) の表19の米国投信326本を対象に、表6の検証用ファンドの順位比較を Python で再計算しました。合成データは使っていません。

## すぐに見る

- summary.csv に3四半期、2種類の正解、合計6行の結果があります。pm、corr、sharpe、warm_pm は正答率（%）です。
- fit2025/test/ranking.csv で left 列を FSELX などで絞ると他社ファンドの候補が表示されます。pm は潜在構成比の重なり（0〜1）です。truth は後日報告された資産配分の重複率（0〜1）で、check_2026Q1_stock.csv などにあります。後日の同日比較に使える相手はランキング全体の一部です。
- [walkthrough.ipynb](walkthrough.ipynb) でファンドを選び、結果を閲覧・検算できます。起動方法は下の「再実行」にあります。

## 何を計測したか

1本の基準ファンドに対し、別の運用会社の候補2本のうち、後日の保有比率が基準ファンドとより多く重なる方を上位にできたかを評価しました。正解が同率なら除外し、予測が同率なら0.5点です。基準ファンドごとに正答率を出して等ウェイトで平均します。保有銘柄を言い当てた割合や、リターンの予測精度とは異なります。

| 検証四半期 | 銘柄単位のペア数 | PM | リターン相関 | Sharpe法（ロング限定） | 論文表6のPM |
|---|---:|---:|---:|---:|---:|
| 2025年1〜3月 | 4,128 | 66.85% | 63.22% | 63.05% | 67.22% |
| 2025年4〜6月 | 3,623 | 66.54% | 62.83% | 62.74% | 66.66% |
| 2026年1〜3月 | 3,163 | 69.45% | 62.49% | 65.13% | 69.96% |

企業規模×業種の推定では、順に3,463、3,019、2,845ペアで70.53%、69.21%、71.85%でした。企業の分類方法と対象ペア数が原著と異なる参考値です。全体の順位正答率が高くても、上位少数の平均重複率で他の手法が上回る場合があります。metrics.csv の top3_pct、top5_pct、top10_pct で確認できます。

## 入力データ

| 保存先 | 判断日 | リターン | 学習・検証本数 | K | 後日の正解 |
|---|---|---|---|---|---|
| dec2024 | 2024年12月31日 | 2022年3月〜2024年8月 | 145・173 | 11 | 2025年1〜3月、4〜6月 |
| dec2025 | 2025年12月31日 | 2023年3月〜2025年8月 | 144・155 | 8 | 2026年1〜3月 |

- funds.csv は表19の全銘柄と運用会社単位の分割です。2022年のSECクラス名簿で326本を一意に照合しました。registry.csv に19本のETFも併記しています。残る QQQ はシリーズ名で照合しました。
- returns.csv はパーセントポイント単位の月次トータルリターン。1.5 は1.5%です。SEC N-PORT で締め切りまでに提出され報告期末から60日経過したものに限定し、提出日、受付番号の順で最後の値を使用しました。提出日を公開日の代理としました。欠損は補完せず、30カ月が揃ったものだけを使いました。missing.csv は欠損月数、filings.csv は各値の出所です。
- etfs.csv は表1の20本。すべてN-PORTの報告リターンを使っています。原著の市場価格ベースのETF系列と差が生じます。
- holdings.csv はN-PORTの EC、Long、CURRENCY_VALUE が正の行を抽出し、ファンド・報告日内で金額を正規化した値です。同じ四半期の重複開示は取得範囲で最後に提出されたものを採用しました。月末営業日と暦月末は別の日付として扱います。holdings_sources.csv から受付番号を追えます。
- stock は9桁の CUSIP 形式を確認し、連続したダミー番号などを除外しました。group はIWB・IWL・IWR・IWMの四半期末保有銘柄から規模を割り当て、SICからFama–French 49業種に変換しました。IWR を中型として優先します。米国以外の銘柄や分類不能の銘柄は未分類です。いずれも判別できた金額が80%以上のときに採用し、その範囲で比率を再正規化します。
- 業種は同年の第2四半期提出のN-PORT識別子から銘柄コード別に最多のティッカーを抽出し、SECのティッカー表からCIKを、前年第4四半期・当年第1四半期提出の財務データからSICを照合しました。欠けた場合にXBRLのファイル名にある一意の略号も利用しました。業種の対応表は industry_crosswalk.csv です。ティッカー変更、同名コード、分類時点の違いに伴う誤差があります。後日情報の利用は評価ラベル作成に限っています。

## 再実行

[uv](https://docs.astral.sh/uv/getting-started/installation/) をインストールし、リポジトリのルートで次のコマンドを実行します。`.python-version` で Python 3.12 を選び、`uv sync --locked` で `uv.lock` に記録したバージョンを `.venv` にインストールします。`uv run` がこの仮想環境を自動で使います。

```bash
uv sync --locked
uv run --locked python explore.py FSELX
uv run --locked python explore.py PRBLX --result fit2024
uv run --locked python verify.py
```

`verify.py` は学習・検証本数、締め切り、構成比の合計、行列の対称性、ペア数、順位正答率を確認し、`summary.csv` を再生成します。

### ノートブックを開く

JupyterLab と Python カーネルは任意の依存グループ `notebook` にまとめています。次のコマンドで追加インストールと起動ができます。

```bash
uv run --locked --group notebook jupyter lab walkthrough.ipynb
```

### 評価と学習

保存済みの学習標本を使い、検証用ファンドの推定から再実行する場合は以下を使います。出力は上書きされるので新しいコピーで実行してください。

```bash
uv run --locked python evaluate.py 2025 fit
uv run --locked python evaluate.py 2024 fit
```

学習から実行する場合は次のとおりです。通常の初期化と、学習時の最大尤度標本の近傍から始める感度分析を分けています。両方の判断年を指定できます。

```bash
uv run --locked python train.py 2025
uv run --locked python evaluate.py 2025 fit
uv run --locked python train.py 2025 --warm
uv run --locked python evaluate.py 2025 warm
```

学習と評価をまとめて行い、結果を新しいフォルダに保存するには、次のコマンドを実行します。

```bash
uv run --locked python run.py --data dec2025 --k 8 --paper --out rerun2025
```

データの再取得は任意です。fetch.py は curl と数GBのネットワーク転送を必要とします。SEC_USER_AGENT に実行者名と連絡先を設定し、SECのアクセス方針に従って新しいコピー上で `uv run --locked python fetch.py` を実行してください。アーカイブの一部はHTTP Rangeで取得するため、対応サーバー・ファイルシステムを使ってください。SECの更新により同梱データと差が生じることがあります。

### 依存関係を変更する場合

通常の依存は `uv add`、ノートブック用の依存は `uv add --group notebook` で追加します。`pyproject.toml` と `uv.lock` を一緒にコミットしてください。`uv lock --check` で両ファイルの整合性を確認できます。

## 推定上の注意

- モデルのKは原著の値に固定しました。ファンドごとに平均を引き、J−1次元の直交座標で計算します。潜在係数と残差精度にGibbs更新、構成比と分布パラメータにHamiltonian Monte Carloを用いた独自実装です。原著のR/NIMBLEと更新方法が異なります。
- 各期間で4チェーン、各20,000回、前半破棄、50回ごとに計800標本保存。検証では300の学習標本それぞれで8標本を使い、2,400回の重なりを平均しました。各期間の P1 などに共通の意味はありません。
- fit2024 と fit2025 が主結果です。warm2024 と warm2025 は感度分析です。初期値は学習用データだけで選び、後日の正答率で実行結果を選んでいません。各ディレクトリに diagnostics.json と test の比較結果があります。主結果の model.npz を同梱し、再計算できる検証用標本と感度分析のモデル本体は省略しました。
- 主結果の対数尤度の簡易 split R-hat は2024年末が1.026、2025年末が1.801でした。再初期化後は1.060、1.010です。一部の当てはめ値にもチェーン差があり、完全な収束は確認できません。再初期化と乱数の変更後、銘柄単位の正答率の変化は最大0.21ポイントでした。2回の順位の平均Spearman相関は約0.98ですが、首位は約17〜18%で変わりました。個別の順位や構成比の解釈には注意してください。
- 本検証は表6の順位比較が対象です。第5節の過去データによる重複率の回帰、過去の開示を用いた比較、全付録の再現は実施していません。

## 出典

- [論文 v1の本文と表1、2、6、19](https://arxiv.org/pdf/2612.41277v1)
- [SEC Form N-PORT Data Sets](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets)
- [SEC Investment Company Series and Class Information](https://www.sec.gov/data-research/sec-markets-data/investment-company-series-class-information)
- [SEC Financial Statement Data Sets](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets)
- [SEC Company Tickers](https://www.sec.gov/files/company_tickers.json)
- [Kenneth R. French, 49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html)
