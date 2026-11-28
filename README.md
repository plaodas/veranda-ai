# Veranda AI

> 知性を育てることを、資本の特権にしない。
>
> Growing intelligence should not be a privilege of capital.

家庭用 PC で小さな言語モデルをゼロから育て、その変化を記録するプロジェクトです。身近な計算資源と、出典をたどれる文章を使い、初期化から学習、観察までを自分で確かめられるようにします。

## 育成の記録

- **発芽（Phase 0A）** — 青空文庫の柳宗悦『工芸の道』一作品で、97,600 パラメータの Seed-S をランダム初期化し、CPU で 50 更新した。[実験計画](PLAN.md) · [実測と生成サンプル](EXPERIMENT.md)
- **根張り（Phase 0B）** — 同じ初期条件で発芽を再現し、中断・再開を確認して Step 5,000 まで育成した。[育成計画](PLAN_PHASE0B.md) · [実験結果](EXPERIMENT_PHASE0B.md) · [栽培日誌](GARDEN_DIARY.md)

- **Phase 1（初期化乱数と個体差）** — 初期化だけを変えた Seed-S 3 個体を各 5,000 更新まで育て、匿名で生成結果を比較した。[計画](PLAN_PHASE1.md) · [実験結果](EXPERIMENT_PHASE1.md) · [栽培日誌](GARDEN_DIARY_PHASE1.md) · [選抜記録](SELECTION_RESULT_PHASE1.md) · [研究報告 No.002](https://plao-das.com/lab/veranda-ai/reports/002.html)

## 自分の環境で育てる

検証環境は WSL2 Ubuntu 24.04 x86_64、CPython 3.12.3。依存ライブラリと青空文庫の原本の取得にネットワークを使います。準備後の学習と生成は CPU で動きます。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.lock
.venv/bin/python -m pip check
.venv/bin/python -m veranda.data

# 初めての育成と、保存した状態からの再開
.venv/bin/python -m veranda.rooting train --run runs/seed-s-local --steps 50 --seconds 120
.venv/bin/python -m veranda.rooting train --run runs/seed-s-local --resume --steps 100 --seconds 120

# 来歴の照合、最新の重みからの生成、自動テスト
.venv/bin/python -m veranda.rooting verify --run runs/seed-s-local
.venv/bin/python -m veranda.rooting generate --run runs/seed-s-local
.venv/bin/python -m unittest discover -s tests -v
```

`--steps` は通算の更新数、`--seconds` は今回の実行時間の上限です。観察点は `--observe 0,50,100` のように指定できます。[依存ロック](requirements.lock) のハッシュは配布物の同一性を示すものです。

### Phase 1 の再現

上の準備で学習資源を取得してから、新しい出力先で各個体を順に育てます。

```bash
for individual in seed-s-042 seed-s-043 seed-s-044; do
  .venv/bin/python -m veranda.phase1 --base runs/phase1-replay train "$individual" --steps 5000 --seconds 900
  .venv/bin/python -m veranda.phase1 --base runs/phase1-replay verify "$individual"
done
```

原本・前処理済み本文・訓練と検証のデータ・語彙の SHA-256 と分割情報を、既存実験の記録と照合します。取得日は内容の同一性判定から分け、実際の日時とマニフェストのハッシュを新規ランの共通実験定義の `data` に保存します。中断した個体は同じ出力先と個体 ID で、`train` に `--resume` を付けて再開します。

### 公開記録の検証とローカルの完全検証

```bash
.venv/bin/python -m veranda.phase1 verify-archive runs/seed-s-phase0b
for individual in seed-s-042 seed-s-043 seed-s-044; do
  .venv/bin/python -m veranda.phase1 verify-archive "runs/phase1/$individual"
done

# 上の準備で学習資源を取得したあとに実行
.venv/bin/python -m unittest discover -s tests -v
```

`verify-archive` は公開された設定と観察・生成ファイルのハッシュ、および親チェックポイントの連鎖を照合します。`verify` は、自分で育てたランの重みや Optimizer 状態まで照合します。テストのうち Phase 0B 原株の実ファイルを使う1件は、公開クローンではスキップされます。過去のランを重みまで完全検証するには、実験当時のコード・データ・重み・Optimizer 状態を保管するローカル環境を使います。過去の来歴は実験時のまま掲載しています。

## 公開範囲

育成・取得・前処理のコード、計画、栽培日誌、未加工の生成結果、学習資源とチェックポイントの来歴を公開しています。学習原文と前処理済み本文は、`python -m veranda.data` で公式配布元から取得・生成します。[学習資源の来歴](provenance/phase0a-data-manifest.json) には実験時の取得日、青空文庫の注意事項、SHA-256 を記録しました。

学習資源と依存モデルの権利関係を確認した個体の重みを、来歴を載せたモデルカードとともに公開します。[Seed-S Step 5,000 のモデルカード](model-cards/seed-s-phase0b-step-005000.md) に確認結果と公開状況を記録しています。Optimizer と中間状態はローカルで保管します。

## ライセンス

- **プログラムコード** — [MIT License](LICENSE)
- **公開するモデル重み、研究報告書、実験記録、栽培日誌、生成結果、独自作成グラフ** — [CC BY 4.0](LICENSES/CC-BY-4.0.txt)。プロジェクトが許諾できる権利の範囲内で適用し、権利が成立しないデータや生成結果に新たな権利を主張しません。

学習原文と第三者の著作物には本プロジェクトのライセンスを適用しません。再配布・商用利用や来歴の継承については [公開と再利用の方針](PUBLISHING.md) を参照してください。
