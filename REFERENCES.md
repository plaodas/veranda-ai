# 参考資料とライセンス

| 一次資料 | 関連する設計・利用 |
| --- | --- |
| [Vaswani et al., Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) | スケールド・ドット積注意、複数ヘッド、因果マスクを実装の根拠にした |
| [Press & Wolf, Using the Output Embedding to Improve Language Models (2017)](https://aclanthology.org/E17-2025/) | 入力の文字埋め込みを出力射影でも共有した |
| [Loshchilov & Hutter, Decoupled Weight Decay Regularization (2019)](https://arxiv.org/abs/1711.05101) | PyTorch の AdamW を利用した |
| [karpathy/nanoGPT の model.py](https://github.com/karpathy/nanoGPT/blob/3adf61e/model.py)、[train.py](https://github.com/karpathy/nanoGPT/blob/3adf61e/train.py)、[MIT ライセンス](https://github.com/karpathy/nanoGPT/blob/3adf61e/LICENSE) | コミット `3adf61e` の事前正規化・因果注意・重み共有と、次トークン窓、定期評価の構成を参照した。Veranda AI のコードは独自実装 |
| [PyTorch ソースのライセンス](https://github.com/pytorch/pytorch/blob/main/LICENSE)、[CPU wheel](https://download.pytorch.org/whl/cpu/torch/) | BSD 3-Clause を中核とし、wheel 同梱の第三者告知も適用される。Transformer、AdamW、CPU テンソル処理に使用した |
| [safetensors のライセンス](https://github.com/safetensors/safetensors/blob/main/LICENSE)、[配布版](https://pypi.org/project/safetensors/0.8.0/) | Apache-2.0。CPU 重みの保存と読み込みに使用した |
| [NumPy のライセンス](https://numpy.org/doc/stable/license.html) | BSD 3-Clause。safetensors 0.8.0 の CPU 保存処理が利用する |
| [青空文庫の図書カード](https://www.aozora.gr.jp/cards/001520/card54957.html)、[取り扱い規準](https://www.aozora.gr.jp/guide/kijyunn.html)、[文化庁 Q&A](https://www.bunka.go.jp/seisaku/chosakuken/hokaisei/kantaiheiyo_chosakuken/1411890.html) | 公式 ZIP を使用した。日本での本文の保護期間、底本、電子化クレジット、注意事項、変更履歴は [学習資源の来歴](provenance/phase0a-data-manifest.json) を参照 |
| [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)、[PyTorch の再現性ノート](https://docs.pytorch.org/docs/stable/notes/randomness.html) | 実行環境の調査および、環境をまたいだ再現性の扱いに参照した |

直接使用するライブラリと推移依存の版および wheel の SHA-256 は [requirements.lock](requirements.lock) に記録した。各配布物のライセンスと第三者告知はその wheel 内のライセンス文書を参照。
