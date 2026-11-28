"""Assemble the Phase 1 comparison, records, figures and technical review archive."""

from collections import Counter
import csv
from html import escape
from itertools import combinations
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from veranda import checkpoint as cp
from veranda.data import Vocabulary
from veranda.phase1.metrics import PANELS, TERMS, divergence, summarize
from veranda.phase1.selection import fenced
from veranda.phase1.training import ADDITIONAL, BASELINE, INDIVIDUALS, OBSERVATIONS, TARGET, verify


ROOT = Path("runs/phase1")
DATA = Path("data")
SELECTION_RESULT = Path("SELECTION_RESULT_PHASE1.md")
SPLITS = {"both": None, "bos": "", "prompt": "民藝"}
COLORS = ("#276b99", "#a44325", "#35734c")


def group_scored(samples, scores, prompt, panel):
    pairs = [(s, m) for s, m in zip(samples, scores, strict=True)
             if (prompt is None or s["prompt"] == prompt)
             and (panel == "all" or (s["seed"] in ADDITIONAL) == (panel == "additional"))]
    return zip(*pairs, strict=True)


def collect():
    vocab = Vocabulary.load(DATA / "processed" / "vocab.json")
    runs, rows, probes = {}, [], []
    for individual in INDIVIDUALS:
        chain = verify(ROOT, individual, DATA)
        steps = {}
        expected = set(OBSERVATIONS)
        for folder, checkpoint, sha in chain:
            step = checkpoint["step"]
            if step not in expected:
                continue
            observation = cp.read(folder / "observation.json")
            samples = cp.read(folder / "samples.json")
            expected_samples = {(p, seed) for p in ("", "民藝") for seed in (*range(2026, 2029), *ADDITIONAL)}
            if (len(samples) != 30 or {(s["prompt"], s["seed"]) for s in samples} != expected_samples
                    or any(len(s["continuation"]) != 120 or len(s["generated_ids"]) != 120 for s in samples)
                    or any((s["prompt"], s["seed"]) != (m["prompt"], m["seed"])
                           for s, m in zip(samples, observation["sample_metrics"], strict=True))):
                raise ValueError(f"Unexpected sample set at {individual} step {step}")
            steps[step] = {"observation": observation, "samples": samples, "checkpoint_sha256": sha}
            for split, prompt in SPLITS.items():
                for panel in PANELS:
                    sample_rows, score_rows = group_scored(samples, observation["sample_metrics"], prompt, panel)
                    aggregate = summarize(sample_rows, score_rows, vocab)
                    rows.append({
                        "individual": individual, "step": step, "input": split, "panel": panel,
                        "train_loss": observation["metrics"]["train"]["loss_all"],
                        "validation_known_loss": observation["metrics"]["validation"]["loss_known"],
                        "validation_all_loss": observation["metrics"]["validation"]["loss_all"],
                        "validation_unk_rate": observation["metrics"]["validation"]["unk_rate"],
                        "training_seconds": observation["training_seconds"],
                        "batch_prefix_sha256": observation["batch_prefix_sha256"],
                        **aggregate,
                    })
            probes.extend({"individual": individual, "step": step, **item} for item in observation["probes"])
        if set(steps) != expected:
            raise ValueError(f"Missing planned observations: {individual}")
        runs[individual] = steps
    for step in OBSERVATIONS:
        if len({run[step]["observation"]["batch_prefix_sha256"] for run in runs.values()}) != 1:
            raise ValueError(f"Batch prefix does not agree across individuals at {step}")
    distances = []
    for left, right in combinations(INDIVIDUALS, 2):
        table = {(row["individual"], row["step"], row["panel"], row["input"]): row for row in rows
                 if row["individual"] in (left, right)}
        for step in OBSERVATIONS:
            for panel in PANELS:
                for split in SPLITS:
                    def counts(individual):
                        return table[individual, step, panel, split]["vocabulary_frequencies"]
                    distances.append({"left": left, "right": right, "step": step, "panel": panel,
                                      "input": split, "js_divergence_bits": divergence(counts(left), counts(right))})
    return runs, rows, probes, distances


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def chart(path, title, y_label, series, invert=False, include_zero=True):
    width, height = 840, 420
    left, right, top, bottom = 88, 795, 94, 350
    values = [number for _, _, numbers in series for number in numbers]
    lower = 0 if include_zero else min(values) * 0.95
    upper = max(values) * 1.06 or 1
    transform_x = lambda i: left + i * (right - left) / (len(OBSERVATIONS) - 1)
    def transform_y(num):
        fraction = (num - lower) / (upper - lower)
        return top + fraction * (bottom - top) if invert else bottom - fraction * (bottom - top)
    def label(x, y, value, size=13, align="middle", color="#242d36"):
        return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" '
                f'fill="{color}">{escape(str(value))}</text>')
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
             f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="#fbfbf8"/>',
             '<g font-family="system-ui, sans-serif">', label(30, 34, title, 23, "start"),
             label(30, 64, y_label, 13, "start")]
    for i in range(5):
        tick = lower + (upper - lower) * i / 4
        y = transform_y(tick)
        parts.extend([f'<path d="M{left} {y}H{right}" stroke="#d8dbd8"/>', label(left - 10, y + 4, f"{tick:.3g}", align="end")])
    for i, step in enumerate(OBSERVATIONS):
        parts.append(label(transform_x(i), bottom + 23, f"{step:,}"))
    parts.append(label((left + right) / 2, height - 16, "Step · evenly spaced observations"))
    for i, (name, color, numbers) in enumerate(series):
        coordinates = [(transform_x(n), transform_y(y)) for n, y in enumerate(numbers)]
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in coordinates)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        parts.extend(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>' for x, y in coordinates)
        parts.append(label(280 + 150 * i, 64, name, color=color))
    path.write_text("\n".join(parts + ["</g></svg>"]) + "\n", encoding="utf-8")


def make_figures(rows, probes, distances):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    overall = {(r["individual"], r["step"]): r for r in rows if r["input"] == "both" and r["panel"] == "all"}
    for filename, key, title in (("training-loss.svg", "train_loss", "Training loss"),
                                 ("validation-loss.svg", "validation_known_loss", "Known-character validation loss")):
        chart(folder / filename, title, "Cross-entropy (nats)",
              [(name, c, [overall[name, s][key] for s in OBSERVATIONS])
               for name, c in zip(INDIVIDUALS, COLORS, strict=True)])
    for term, filename in (("藝", "gei-frequency.svg"), ("工藝", "kogei-frequency.svg")):
        chart(folder / filename, f"{term} in generated continuations", "Occurrences per 1,000 characters",
              [(name, c, [overall[name, s]["term_counts"][term]["per_1000_characters"] for s in OBSERVATIONS])
               for name, c in zip(INDIVIDUALS, COLORS, strict=True)])
    table = {(r["individual"], r["step"]): r["characters"][0]["rank"] for r in probes
             if r["context"] == "工" and r["term"] == "藝"}
    chart(folder / "gei-rank-after-ko.svg", "Next-character rank of 藝 after 工", "Rank (1 is highest)",
          [(name, c, [table[name, s] for s in OBSERVATIONS]) for name, c in zip(INDIVIDUALS, COLORS, strict=True)],
          invert=True, include_zero=False)
    table = {(r["left"], r["right"], r["step"]): r["js_divergence_bits"] for r in distances
             if r["input"] == "both" and r["panel"] == "all"}
    chart(folder / "frequency-divergence.svg", "Pairwise character-frequency divergence", "Jensen–Shannon divergence (bits)",
          [(f"{a[-3:]} / {b[-3:]}", c, [table[a, b, s] for s in OBSERVATIONS])
           for (a, b), c in zip(combinations(INDIVIDUALS, 2), COLORS, strict=True)])


def legacy_comparison(runs):
    prior_run = cp.read(BASELINE / "run.json")
    individual = next(iter(INDIVIDUALS))
    records = []
    for step in (0, 50):
        path = f"step-{step:06d}"
        old = BASELINE / path
        new = ROOT / individual / path
        legacy = cp.read(old / "samples.json")
        samples = [x for x in runs[individual][step]["samples"] if x["seed"] not in ADDITIONAL]
        old_observation = cp.read(old / "observation.json")
        observation = runs[individual][step]["observation"]
        old_sha = cp.read(old / "checkpoint.json")["files"]["model.safetensors"]
        new_sha = cp.read(new / "checkpoint.json")["files"]["model.safetensors"]
        records.append({
            "step": step, "phase0b_weights_sha256": old_sha, "phase1_weights_sha256": new_sha,
            "weights_equal": old_sha == new_sha, "loss_equal": observation["metrics"] == old_observation["metrics"],
            "eval_offsets_equal": observation["evaluation_start_offsets"] == old_observation["evaluation_start_offsets"],
            "legacy_samples_equal": samples == legacy,
        })
    result = {"reference": prior_run["individual_id"], "comparison": individual, "observations": records}
    cp.atomic_json(ROOT / "legacy-reproduction.json", result)
    return result


def selection_notes():
    if not SELECTION_RESULT.is_file():
        return []
    record = SELECTION_RESULT.read_text(encoding="utf-8")
    notes = record.split("## 3. 最終選抜\n", 1)[1].split("\n## 印象に残った生成の全文\n", 1)[0]
    return ["", "## 育種家の選抜結果", "", notes.strip(), "",
            "[開票結果、評価表と原文のままの生成全文](SELECTION_RESULT_PHASE1.md)", ""]


def outcomes(runs, rows, probes, distances, replication):
    overall = {(r["individual"], r["step"]): r for r in rows if r["input"] == "both" and r["panel"] == "all"}
    old = {(r["individual"], r["step"], r["panel"]): r for r in rows if r["input"] == "both"}
    probe_lookup = {(r["individual"], r["step"], r["context"], r["term"]): r for r in probes}
    lines = [
        "# Phase 1｜初期化乱数による個体差の観察",
        "",
        "共通データ・学習窓の順序・評価窓・生成条件を固定し、初期化だけを変えた 3 個体の探索実験。"
        "Phase 0B は原株として別扱い。人間による選抜はブラインド資料で実施した。",
        "",
        "[計画](PLAN_PHASE1.md) · [栽培日誌](GARDEN_DIARY_PHASE1.md) · "
        "[検証ログ](runs/phase1/verification.txt) · [再現照合](runs/phase1/legacy-reproduction.json)",
        "",
        "## 育成と再現",
        "",
        "| 個体 | 実測パラメータ | 累積学習秒 | セッションの壁時計秒合計 | 最終 Step |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, steps in runs.items():
        obs = steps[TARGET]["observation"]
        sessions = [cp.read(p) for p in (ROOT / name).glob("session-*.json")]
        seconds = sum(s["session_elapsed_seconds"] for s in sessions)
        n = cp.read(ROOT / name / "run.json")["parameter_count"]
        lines.append(f"| {name} | {n:,} | {obs['training_seconds']:.3f} | {seconds:.3f} | {obs['step']:,} |")
    lines.extend([
        "",
        "各個体で指定の 8 点すべてを保存。全観察点の消費済みバッチ連鎖ハッシュが一致した。"
        "壁時計値には評価・生成・保存が含まれ、CPU の状態やセッション境界の影響を受ける。",
        "Seed 42 の本ランは原株との照合で Step 50 を挟んだ。別の連続実行を Step 5,000 まで行い、"
        "セッション境界を挟んだ本ランと全観察点の重み・学習状態・固定窓 Loss・生成が一致することを確認した。",
        "",
        "| Seed 42 と Phase 0B 原株 | 重み SHA-256 | 固定窓 Loss | 旧6件の生成 |",
        "| --- | --- | --- | --- |",
    ])
    for record in replication["observations"]:
        verdict = lambda k: "一致" if record[k] else "差異あり"
        lines.append(f"| Step {record['step']} | {verdict('weights_equal')} | {verdict('loss_equal')} | {verdict('legacy_samples_equal')} |")
    if any(not all(x[k] for k in ("weights_equal", "loss_equal", "legacy_samples_equal"))
           for x in replication["observations"]):
        lines.append("\n原株との相違がある。再現の範囲・原因は検証ログに記録する。")
    lines.extend([
        "",
        "## 最終観察（Step 5,000、各30件）",
        "",
        "| 個体 | Training Loss | Validation Loss 既知／全 | 異なり文字率 | 異なり2文字窓率 | 最長一致（訓練／全文） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in runs:
        row = overall[name, TARGET]
        overlap = row["overlap"]
        lines.append(f"| {name} | {row['train_loss']:.4f} | {row['validation_known_loss']:.4f}／{row['validation_all_loss']:.4f} "
                     f"| {row['mean_distinct_char_ratio']:.2%} | {row['mean_distinct_bigram_ratio']:.2%} "
                     f"| {overlap['train_overlap']['maximum_longest_match']}／{overlap['corpus_overlap']['maximum_longest_match']} |")
    lines.extend([
        "",
        "Phase 0B と同じ固定検証窓で既知対象 4,026／4,096、UNK 率 1.709%。検証は同一作品の「挿絵について」に限られる。"
        "以下は生成の続きだけを計数し、提示順や人間の好みは個体比較に含めていない。",
        "",
        "| 最終ステップの回数 | " + " | ".join(TERMS) + " |",
        "| --- | " + " | ".join(["---:"] * len(TERMS)) + " |",
    ])
    for name in runs:
        row = overall[name, TARGET]
        lines.append(f"| {name} | " + " | ".join(str(row["term_counts"][term]["count"]) for term in TERMS) + " |")
    lines.extend([
        "",
        "## 「藝」の出現と出力分布",
        "",
        "下の系列は順に Step 0／50／100／200／500／1,000／2,000／5,000。"
        "原株で観察された形は、50 または 100 で出現し、200 と 500 の両方でゼロ、1,000 で再出現。",
        "",
        "| 個体 | 従来6件 | 原株と同じ形 | 追加24件 | 原株と同じ形 |",
        "| --- | --- | --- | --- | --- |",
    ])
    def pattern(values):
        return "該当" if (values[1] or values[2]) and values[3:5] == [0, 0] and values[5] else "該当せず"
    for name in runs:
        counts = [[old[name, i, panel]["term_counts"]["藝"]["count"] for i in OBSERVATIONS]
                  for panel in ("legacy", "additional")]
        lines.append(f"| {name} | {'／'.join(map(str, counts[0]))} | {pattern(counts[0])} "
                     f"| {'／'.join(map(str, counts[1]))} | {pattern(counts[1])} |")
    lines.extend([
        "",
        "| 固定文脈「工」の次文字「藝」 | Step 200（確率／順位） | Step 500（確率／順位） | Step 5,000（確率／順位） |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name in runs:
        points = [probe_lookup[name, step, "工", "藝"]["characters"][0] for step in (200, 500, TARGET)]
        lines.append(f"| {name} | " + " | ".join(f"{p['probability']:.6%}／{p['rank']}" for p in points) + " |")
    final_divergence = [x for x in distances if x["step"] == TARGET and x["input"] == "both" and x["panel"] == "all"]
    lines.extend([
        "",
        "最終ステップの文字頻度分布の Jensen–Shannon ダイバージェンス（bits）は "
        + "、".join(f"{x['left'][-3:]}–{x['right'][-3:]} が {x['js_divergence_bits']:.5f}" for x in final_divergence) + "。",
        "有限個の生成で観測されない文字でも、固定文脈で出力確率を持ち得る。確率・順位は指定文脈での値。"
        "語の条件付き確率、文字種構成、入力別・生成セット別の集計は比較ファイルに保存した。",
        *selection_notes(),
        "",
        "## 比較資料",
        "",
        "- [比較 JSON](runs/phase1/comparison.json) · [要約 CSV](runs/phase1/comparison.csv) · "
        "[固定文脈の確率と順位](runs/phase1/token-probes.json)",
        "- [Training Loss](runs/phase1/figures/training-loss.svg) · [Validation Loss](runs/phase1/figures/validation-loss.svg) · "
        "[「藝」の頻度](runs/phase1/figures/gei-frequency.svg) · [「工藝」の頻度](runs/phase1/figures/kogei-frequency.svg) · "
        "[「工」の後の「藝」の順位](runs/phase1/figures/gei-rank-after-ko.svg) · "
        "[個体間の文字頻度分布差](runs/phase1/figures/frequency-divergence.svg)",
        "",
        "## 制約と未確認事項",
        "",
        "3 個体、一作品、固定の生成条件による探索結果。今回の観察は新しい作品への汎化、人格や思想、意味理解、"
        "Loss と育種家の好みの相関を確定しない。"
        "検証では一時保存の中断を模擬し、実機の電源断・別バージョンの PyTorch・GPU の再現性は未試験。",
        "",
        "## ローカルでの再現",
        "",
        "既存の Phase 0B と一致するローカル学習資源を使う。新規の出力先を指定し、各個体を順次育成する。",
        "",
        "```bash",
        "for individual in seed-s-042 seed-s-043 seed-s-044; do",
        "  .venv/bin/python -m veranda.phase1 --base runs/phase1-replay train \"$individual\" --seconds 900",
        "  .venv/bin/python -m veranda.phase1 --base runs/phase1-replay verify \"$individual\"",
        "done",
        "```",
        "",
        "停止した個体は同じ出力先で `train` に `--resume` を追加する。既存成果物の出力先は `runs/phase1/`。",
        "",
    ])
    Path("EXPERIMENT_PHASE1.md").write_text("\n".join(lines), encoding="utf-8")


def garden(runs):
    lines = ["# Veranda AI — Phase 1 栽培日誌", "",
             "個体名を伏せた選抜の完了後に読む資料。旧 6 件の続きは全件掲載し、追加 24 件は各点の JSON に保存した。"]
    lines.extend(selection_notes())
    for name, steps in runs.items():
        lines.extend(["", f"## {name}", ""])
        for step, record in steps.items():
            obs = record["observation"]
            path = ROOT / name / f"step-{step:06d}" / "samples.json"
            kinds = Counter()
            for score in obs["sample_metrics"]:
                kinds.update(score["kinds"])
            matches = [s["train_overlap"]["longest_match"] for s in obs["sample_metrics"]]
            lines.extend([
                f"### Step {step:,}", "",
                f"累積 {obs['training_seconds']:.3f} 秒、{obs['training_characters']:,} 教師文字、"
                f"{obs['dataset_equivalent_repetitions']:.4f} 周。Training Loss "
                f"{obs['metrics']['train']['loss_all']:.4f}、既知 Validation Loss "
                f"{obs['metrics']['validation']['loss_known']:.4f}。訓練本文との最長一致は {min(matches)}〜{max(matches)} 文字。",
                "",
                "生成30件の各文字種の比率（漢字／ひらがな／カタカナ） "
                + "／".join(f"{kinds[key] / kinds.total():.2%}" for key in ("kanji", "hiragana", "katakana")) + "。",
                "",
                f"[追加24件を含む全30件の未加工生成]({path.as_posix()})", "",
            ])
            for sample in record["samples"]:
                if sample["seed"] in ADDITIONAL:
                    continue
                prompt = sample["prompt"] or "BOS 単独"
                lines.extend([f"**{prompt}・生成シード {sample['seed']}**", "", fenced(sample["continuation"])])
            lines.extend(["- 育種家の観察コメント　＿＿＿＿", ""])
    Path("GARDEN_DIARY_PHASE1.md").write_text("\n".join(lines), encoding="utf-8")


def archive_report():
    destination = Path("review/veranda-phase1-chatgpt-review.zip")
    files = [Path(name) for name in ("PLAN_PHASE1.md", "EXPERIMENT_PHASE1.md", "GARDEN_DIARY_PHASE1.md",
                                    "CHECKLIST_PHASE1.md", "requirements.lock", "data/manifest.json",
                                    "scripts/phase1_report.py", "tests/test_phase1.py")]
    if SELECTION_RESULT.is_file():
        files.append(SELECTION_RESULT)
    files.extend(sorted(Path("veranda").glob("*.py")))
    files.extend(sorted(Path("veranda/phase1").glob("*.py")))
    files.extend(sorted(path for path in ROOT.glob("*") if path.is_file() and path.name != ".lock"))
    files.extend(sorted((ROOT / "figures").glob("*.svg")))
    for name in INDIVIDUALS:
        files.extend(sorted(p for p in (ROOT / name).rglob("*.json") if p.name != "training.json"))
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        archive.writestr("REVIEW_REQUEST.txt", "Veranda AI Phase 1 の技術レビュー。初期化以外の条件統制、再開、指標と解釈を確認してください。選抜記録がある場合は、人間の評価と最終選抜、ChatGPT との対話の経緯が定量結果と区別して記録されているかも確認してください。\n")
        for path in files:
            archive.write(path, path.as_posix())
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert all(archive.read(path.as_posix()) == path.read_bytes() for path in files)
        assert not any("selection-key" in name or "BLIND_SELECTION" in name or name.endswith(".safetensors")
                       for name in archive.namelist())


def main():
    runs, rows, probes, distances = collect()
    cp.atomic_json(ROOT / "comparison.json", {"observations": rows, "pairwise_frequency_divergence": distances})
    cp.atomic_json(ROOT / "token-probes.json", probes)
    write_csv(ROOT / "comparison.csv", [{
        **{key: row[key] for key in ("individual", "step", "input", "panel", "samples", "characters", "train_loss",
                                    "validation_known_loss", "validation_all_loss", "validation_unk_rate", "training_seconds",
                                    "mean_distinct_char_ratio", "mean_distinct_bigram_ratio", "duplicate_continuations")},
        **{key: row["term_counts"][key]["count"] for key in TERMS},
        **{f"kind_{key}": item["count"] for key, item in row["kinds"].items()},
    } for row in rows])
    make_figures(rows, probes, distances)
    outcomes(runs, rows, probes, distances, legacy_comparison(runs))
    garden(runs)
    archive_report()


if __name__ == "__main__":
    main()
