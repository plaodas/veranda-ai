# Veranda AI

> 知性を育てることを、資本の特権にしない。
>
> Growing intelligence should not be a privilege of capital.

家庭用 PC で小さな言語モデルをゼロから育て、その変化を記録するプロジェクトです。身近な計算資源と、出典をたどれる文章を使い、初期化から学習、観察までを自分で確かめられるようにします。

[Phase 0 の計画](PLAN.md) · [発芽の実験結果](EXPERIMENT.md)

Python 3.12 と Linux x86_64（WSL2 Ubuntu 24.04 で検証）で、次の手順を実行できます。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.lock
.venv/bin/python -m veranda.data
.venv/bin/python -m veranda.experiment train --output runs/seed-s-local --max-steps 50 --max-seconds 120
```

公式の学習資源は各自の環境で取得します。[発芽試験の学習資源の来歴](provenance/phase0a-data-manifest.json) に出典、取得日、SHA-256 を記録しました。
