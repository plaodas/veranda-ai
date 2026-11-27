# Phase 0A 発芽 — 受入チェック

- [x] 公式の学習資源 ZIP と展開した原文をバイト単位で保存した。取得日・URL・原文の注意事項・SHA-256 を記録した。[来歴](provenance/phase0a-data-manifest.json)
- [x] 著者本文を保持し、ルビと組版注記を処理した。前処理の再現、訓練・検証の分離、訓練側限定の語彙、サンプル境界をテストした。[テスト結果](runs/seed-s-phase0a/verification.txt)
- [x] 依存と推移依存の wheel をバージョン・ハッシュ固定した。インストール済みの依存は `pip check` を通過した。[依存ロック](requirements.lock)
- [x] 外部重みを使わずに Seed-S を初期化した。同一シードと異なるシード、因果マスク、実装のパラメータ数を自動テストした。[設定](runs/seed-s-phase0a/run.json)
- [x] CPU で短時間学習し、50 更新で停止した。主要指標は既知文字 Validation Loss とし、全トークンの Loss、UNK 率、消費文字数、換算反復回数、CPU 時間、栽培経過日数を記録した。[実測](EXPERIMENT.md)
- [x] Step 0・中間・終了時に BOS 単独と固定プロンプトを固定 3 シードで生成した。生成の成否を品質で判定せず、生の出力と ID を保存した。[Step 0](runs/seed-s-phase0a/samples/step-000000.json) · [Step 50](runs/seed-s-phase0a/samples/step-000050.json)
- [x] 重み、設定、語彙とログを保存した。別ディレクトリへのコピーからオフラインで前後各 6 件を再生成し、元の JSON とバイト単位で照合した。[検証ログ](runs/seed-s-phase0a/verification.txt)
- [x] 時間・ステップ上限、SIGINT と SIGTERM による停止と、推論可能な重みの保存を確認した。[検証ログ](runs/seed-s-phase0a/verification.txt)

## Phase 0B 根張り

- [ ] Optimizer・乱数を含む完全な中断再開
- [ ] 原子的なチェックポイント確定・障害復旧
- [ ] 来歴の自動整合性検証
- [ ] 暗記評価と Seed-M/L の規模比較
- [ ] 本実験の条件確定とレビュー
