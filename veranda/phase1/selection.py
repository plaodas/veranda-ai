"""Generate an anonymous selection form with a separately stored key."""

import hashlib
from pathlib import Path
import random
import re
import secrets

from .. import checkpoint as cp
from ..data import digest
from .training import ADDITIONAL, INDIVIDUALS, TARGET, verify


def fenced(text):
    count = max((len(group) for group in re.findall(r"`+", text)), default=0)
    fence = "`" * max(4, count + 1)
    return f"{fence}text\n{text}\n{fence}\n"


def blind_document(panels):
    parts = [
        "# Veranda AI — ブラインド選抜",
        "どの個体も同じ条件で生成しています。各候補の6件を読んだら、先に直感で気に入った候補と理由を記入してください。同率・選抜なし・評価不能も選べます。",
        "生成条件は温度 0.8、top-k 20、続き 120 文字。各入力の試行1〜3は、候補間で対応します。",
    ]
    for label, samples in panels.items():
        parts.append(f"## 候補 {label}")
        for sample in samples:
            test = ADDITIONAL.index(sample["seed"]) + 1
            prompt = "開始トークンのみ" if not sample["prompt"] else f"「{sample['prompt']}」"
            parts.append(f"### {prompt} ／ 試行 {test}\n\n{fenced(sample['continuation'])}")
    parts.extend([
        "## 1. 最初の印象",
        "- 直感で気に入った候補（A／B／C、複数同率、選抜なし、評価不能）　＿＿＿＿\n"
        "- 理由（自由記述）　＿＿＿＿",
        "## 2. 個別評価",
        "1〜5（1＝低い、5＝高い）または「評価不能」を記入してください。",
        "| 評価項目 | A | B | C |\n| --- | --- | --- | --- |\n"
        "| 面白さ |  |  |  |\n| 言葉の響き |  |  |  |\n| 意外性 |  |  |  |\n"
        "| 続きを読みたい |  |  |  |\n| 今後も育てたい |  |  |  |",
        "## 3. 最終選抜",
        "- 選抜結果（A／B／C、複数同率、選抜なし、評価不能）　＿＿＿＿\n- 観察コメント　＿＿＿＿",
    ])
    return "\n\n".join(parts) + "\n"


def create(base, data):
    destination = base / "selection" / "BLIND_SELECTION.md"
    key_path = base / "private" / "selection-key.json"
    with cp.lock(base):
        if destination.exists():
            if not key_path.is_file():
                raise ValueError("The existing selection form has no saved key")
            return
        if key_path.exists():
            key = cp.read(key_path)
        else:
            seed = secrets.randbits(128)
            order = list(INDIVIDUALS)
            random.Random(seed).shuffle(order)
            key = {"shuffle_seed": seed, "assignment": dict(zip("ABC", order, strict=True))}
        panels, sources = {}, {}
        for label, individual in key["assignment"].items():
            chain = verify(base, individual, data)
            folder, meta, checkpoint = chain[-1]
            if meta["step"] != TARGET:
                raise ValueError("Selection requires all individuals at Step 5000")
            samples_path = folder / "samples.json"
            selected = [s for s in cp.read(samples_path) if s["seed"] in ADDITIONAL[:3]]
            expected = {(p, s) for p in ("", "民藝") for s in ADDITIONAL[:3]}
            if len(selected) != 6 or {(s["prompt"], s["seed"]) for s in selected} != expected:
                raise ValueError("Selection sample conditions do not match the plan")
            panels[label] = selected
            sources[label] = {"checkpoint_sha256": checkpoint, "samples_sha256": digest(samples_path)}
        document = blind_document(panels)
        if any(identifier in document for identifier in INDIVIDUALS) or "Loss" in document:
            raise ValueError("Blind selection form exposes an identifier")
        key_path.parent.mkdir(mode=0o700, exist_ok=True)
        cp.atomic_json(key_path, {**key, "sources": sources,
                                 "blank_form_sha256": hashlib.sha256(document.encode()).hexdigest()})
        destination.parent.mkdir(exist_ok=True)
        with destination.open("x", encoding="utf-8") as file:
            file.write(document)
