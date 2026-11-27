"""Prepare the official Aozora Bunko edition of Kōgei no michi."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile


CARD = "https://www.aozora.gr.jp/cards/001520/card54957.html"
ZIP_NAME = "54957_ruby_54016.zip"
ZIP_URL = f"https://www.aozora.gr.jp/cards/001520/files/{ZIP_NAME}"
ZIP_SHA256 = "5e813379dbb82f5a05408b29420893e5d7c82a75269a5e1187ecbf184927d412"
TEXT_NAME = "kogeino_michi.txt"
BOS, UNK = 0, 1

START = "［＃３字下げ］新版の序［＃「新版の序」は大見出し］"
END = "底本：「工藝の道」講談社学術文庫、講談社"
RUBY = re.compile(r"(?:｜([^《》｜\n]+))?《([^《》\n]+)》")
GAIJI = re.compile(r"※［＃([^］\n]+)］")
FIGURE = re.compile(r"^［＃「.*」のキャプション付きの図（fig54957_\d+\.png、横\d+×縦\d+）入る］$")
NOTE = re.compile(r"［＃([^［］\n]+)］")
HEADING = re.compile(r"［＃「.+」は[大中小]見出し］")
LAYOUT = re.compile(
    r"(?:ここから)?[１２３４５６７８９０]+字下げ|"
    r"地から[１２３４５６７８９０]+字上げ|"
    r"「.*」(?:は[大中小]見出し|は縦中横|に傍点)|"
    r"窓中見出し(?:終わり)?|キャプション(?:終わり)?|横組み(?:終わり)?|"
    r"改ページ|地付き|ページの左右中央|ここで字下げ終わり|"
    r"ここから改行天付き、折り返して２字下げ|２段階小さな文字|小さな文字終わり|"
    r"「「羅州盤」」は底本では「「羅州盤」」」"
)
JIS_GAIJI = {
    "「金＋圭」、第3水準1-93-14": "銈",
    "「彳＋低のつくり」、第3水準1-84-31": "彽",
    "「りっしんべん＋敖」、第4水準2-12-67": "慠",
}
ROMAN = ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Vocabulary:
    def __init__(self, characters):
        if not characters or characters != sorted(set(characters)) or any(len(c) != 1 for c in characters):
            raise ValueError("Expected sorted, unique Unicode characters")
        self.characters = characters
        self.ids = {char: index for index, char in enumerate(characters, start=2)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    def __len__(self):
        return len(self.characters) + 2

    def encode(self, text):
        return [self.ids.get(char, UNK) for char in text]

    def decode(self, ids):
        if any(index < 2 or index >= len(self) for index in ids):
            raise ValueError("Expected IDs of ordinary characters")
        return "".join(self.characters[index - 2] for index in ids)

    def save(self, path):
        write_json(path, {"reserved": {"BOS": BOS, "UNK": UNK}, "characters": self.characters})

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["reserved"] != {"BOS": BOS, "UNK": UNK}:
            raise ValueError("Unexpected reserved token IDs")
        return cls(data["characters"])


def clean_line(line, counts):
    if FIGURE.fullmatch(line):
        counts["figure_instructions"] += 1
        return None

    def replace_gaiji(match):
        label = match[1]
        if label in JIS_GAIJI:
            counts["jis_gaiji"] += 1
            return JIS_GAIJI[label]
        roman = re.fullmatch(r"ローマ数字(\d+)、[\d-]+", label)
        if roman and 1 <= int(roman[1]) <= 26:
            counts["roman_gaiji"] += 1
            tens, ones = divmod(int(roman[1]), 10)
            return "X" * tens + ROMAN[ones]
        counts["unresolved_gaiji"] += 1
        return "※"

    def remove_note(match):
        if not LAYOUT.fullmatch(match[1]):
            raise ValueError(f"Unclassified Aozora annotation: {match[0]}")
        counts["editor_notes"] += 1
        return ""

    def remove_ruby(match):
        counts["ruby"] += 1
        counts["ruby_start_markers"] += match[1] is not None
        return match[1] or ""

    cleaned = RUBY.sub(remove_ruby, NOTE.sub(remove_note, GAIJI.sub(replace_gaiji, line)))
    if re.search(r"[《》｜]|［＃", cleaned):
        raise ValueError(f"Unclassified Aozora markup: {line}")
    return cleaned if cleaned or not line else None


def preprocess(text):
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines.count(START) != 1 or lines.count(END) != 1:
        raise ValueError("Unexpected bounds for the official edition")
    start, end = lines.index(START), lines.index(END)
    if start >= end:
        raise ValueError("Edition boundaries out of order")
    counts = Counter()
    sections = []
    section = []
    for number, line in enumerate(lines[start:end], start=start + 1):
        if HEADING.search(line) and section:
            sections.append(section)
            section = []
        try:
            cleaned = clean_line(line, counts)
        except ValueError as error:
            raise ValueError(f"Source line {number}: {error}") from error
        if cleaned is not None:
            section.append(cleaned + "\n")
    if section:
        sections.append(section)
    return ["".join(section) for section in sections], {
        "first_raw_line": start + 1,
        "last_raw_line": end,
        "removed_header_lines": start,
        "removed_footer_lines": len(lines) - end - (not lines[-1]),
        **{key: counts[key] for key in (
            "figure_instructions", "jis_gaiji", "roman_gaiji", "unresolved_gaiji",
            "editor_notes", "ruby", "ruby_start_markers",
        )},
    }


def split_sections(sections):
    lengths = [len(section) for section in sections]
    total = sum(lengths)
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    if len(sections) < 2:
        raise ValueError("Need two annotated sections for train/validation")
    index = min(range(1, len(sections)), key=lambda i: (abs(10 * boundaries[i] - 9 * total), i))
    return index, boundaries


def stats(path, decoded=None):
    result = {"bytes": path.stat().st_size, "sha256": digest(path)}
    if decoded is not None:
        result.update(characters=len(decoded), unique_characters=len(set(decoded)))
    return result


def prepare(root, retrieved_at=None):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / ZIP_NAME
    manifest_path = root / "manifest.json"
    if not archive.exists():
        with urlopen(ZIP_URL, timeout=60) as response:
            payload = response.read()
        if sha256(payload).hexdigest() != ZIP_SHA256:
            raise ValueError("Official source ZIP differs from the Phase 0A edition")
        retrieved_at = datetime.now().astimezone().isoformat(timespec="seconds")
        archive.write_bytes(payload)
    elif manifest_path.exists() and retrieved_at is None:
        retrieved_at = json.loads(manifest_path.read_text(encoding="utf-8"))["source"]["retrieved_at"]
    if not retrieved_at or datetime.fromisoformat(retrieved_at).utcoffset() is None:
        raise ValueError("Provide --retrieved-at with time zone for a pre-existing official ZIP")
    if digest(archive) != ZIP_SHA256:
        raise ValueError("Official source ZIP differs from the Phase 0A edition")
    with ZipFile(archive) as zipped:
        original = zipped.read(TEXT_NAME)
        image_count = sum(name.endswith(".png") for name in zipped.namelist())
    decoded = original.decode("shift_jis", errors="strict")
    sections, counts = preprocess(decoded)
    index, offsets = split_sections(sections)
    text = "".join(sections)
    boundary = offsets[index]
    train, validation = text[:boundary], text[boundary:]
    vocab = Vocabulary.from_text(train)

    raw_text = raw / TEXT_NAME
    raw_text.write_bytes(original)
    processed = root / "processed"
    processed.mkdir(exist_ok=True)
    files = {f"raw/{ZIP_NAME}": stats(archive), f"raw/{TEXT_NAME}": stats(raw_text, decoded)}
    for name, contents in (("corpus.txt", text), ("train.txt", train), ("validation.txt", validation)):
        path = processed / name
        path.write_text(contents, encoding="utf-8", newline="\n")
        files[f"processed/{name}"] = stats(path, contents)
    vocab_path = processed / "vocab.json"
    vocab.save(vocab_path)
    files["processed/vocab.json"] = stats(vocab_path)
    write_json(manifest_path, {
        "schema": 1,
        "source": {
            "card_url": CARD, "zip_url": ZIP_URL, "retrieved_at": retrieved_at,
            "title": "工芸の道", "edition_title": "工藝の道", "author": "柳 宗悦",
            "author_died": "1961-05-03", "transcription": "新字新仮名",
            "publisher": "講談社学術文庫、講談社", "first_edition": "2005-09-10",
            "input_edition": "2011-07-20 第3刷", "proofreading_edition": "2009-12-18 第2刷",
            "input": "Nana ohbe", "proofreader": "仙酔ゑびす",
            "created_and_listed_update": "2014-07-25", "encoding": "Shift_JIS",
            "credit": "青空文庫作成ファイル（入力・校正・制作はボランティア）",
            "notice": "この作品には、今日からみれば、不適切と受け取られる可能性のある表現がみられます。その旨をここに記載した上で、そのままの形で作品を公開します。（青空文庫）",
            "terms_url": "https://www.aozora.gr.jp/guide/kijyunn.html",
            "rights_basis": "日本で柳宗悦による本文の著作権保護期間が2011年末に満了。2018年の延長対象外。",
            "rights_reference_url": "https://www.bunka.go.jp/seisaku/chosakuken/hokaisei/kantaiheiyo_chosakuken/1411890.html",
            "illustrations_preserved_in_zip": image_count,
        },
        "preprocessing": {"version": 1, "code_sha256": digest(Path(__file__)), **counts},
        "split": {
            "method": "annotated heading nearest to 90% of text length; earlier on ties",
            "unit": "Unicode code point, zero-based half-open ranges",
            "train_range": [0, boundary], "validation_range": [boundary, len(text)],
            "validation_ratio": len(validation) / len(text),
            "validation_first_heading": sections[index].split("\n", 1)[0],
            "train_section_offsets": offsets[:index + 1],
            "validation_section_offsets": [offset - boundary for offset in offsets[index:]],
        },
        "vocabulary_size_with_reserved": len(vocab),
        "files": files,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--retrieved-at", help="Actual ISO timestamp for a pre-downloaded official ZIP")
    args = parser.parse_args()
    prepare(args.data, args.retrieved_at)
