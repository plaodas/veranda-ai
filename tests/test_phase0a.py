import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from zipfile import ZipFile

from safetensors.torch import load_file
import torch

from veranda.data import BOS, END, START, TEXT_NAME, UNK, ZIP_NAME, Vocabulary, digest, prepare, preprocess
from veranda.experiment import (
    GenerationConfig, TrainingConfig, Windows, evaluate, generate, generate_saved, train,
)
from veranda.model import ModelConfig, SeedModel


DATA = Path(__file__).resolve().parent.parent / "data"


class DataTests(unittest.TestCase):
    def test_raw_and_derived_files_are_reproducible(self):
        manifest = json.loads((DATA / "manifest.json").read_text())
        with ZipFile(DATA / "raw" / ZIP_NAME) as archive:
            self.assertEqual(archive.read(TEXT_NAME), (DATA / "raw" / TEXT_NAME).read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw").mkdir()
            shutil.copyfile(DATA / "raw" / ZIP_NAME, root / "raw" / ZIP_NAME)
            prepare(root, manifest["source"]["retrieved_at"])
            self.assertEqual((root / "manifest.json").read_bytes(), (DATA / "manifest.json").read_bytes())
            for name, info in manifest["files"].items():
                self.assertEqual(digest(root / name), info["sha256"])

    def test_preprocess_removes_annotations_and_retains_author_text(self):
        source = "\r\n".join((
            "青空文庫の凡例", START, "　私は｜工藝《こうげい》と※［＃「金＋圭」、第3水準1-93-14］を記す。",
            "［＃「※［＃ローマ数字13、303-16］」のキャプション付きの図（fig54957_013.png、横240×縦260）入る］",
            "［＃キャプション］※［＃ローマ数字13、303-16］挿絵［＃キャプション終わり］",
            "　（著者自身の注）", END, "底本情報",
        ))
        sections, counts = preprocess(source)
        self.assertEqual(sections, ["新版の序\n　私は工藝と銈を記す。\nXIII挿絵\n　（著者自身の注）\n"])
        self.assertEqual(counts["ruby"], 1)
        self.assertEqual(counts["figure_instructions"], 1)

    def test_unclassified_annotation_reports_source_line(self):
        with self.assertRaisesRegex(ValueError, "Source line 2"):
            preprocess(START + "\n［＃未分類］\n" + END)

    def test_split_covers_text_and_vocabulary_is_train_only(self):
        manifest = json.loads((DATA / "manifest.json").read_text())
        processed = DATA / "processed"
        train_text = (processed / "train.txt").read_text()
        validation_text = (processed / "validation.txt").read_text()
        self.assertEqual(train_text + validation_text, (processed / "corpus.txt").read_text())
        self.assertEqual(manifest["split"]["validation_range"], [len(train_text), len(train_text + validation_text)])
        vocab = Vocabulary.load(processed / "vocab.json")
        self.assertEqual(set(vocab.characters), set(train_text))
        char = next(iter(set(validation_text) - set(train_text)))
        self.assertEqual(vocab.encode(char), [UNK])
        self.assertEqual(vocab.decode(vocab.encode("民藝")), "民藝")

    def test_windows_keep_the_next_character_in_each_section(self):
        text = "あいうえおかきくけこ"
        vocab = Vocabulary.from_text(text)
        windows = Windows(text, [0, 5, 10], vocab, context=3)
        self.assertEqual(windows.starts, [0, 1, 5, 6])
        self.assertEqual(windows.evaluation_starts(3), [0, 1, 6])
        self.assertEqual(windows.window(1), vocab.encode("いうえお"))
        self.assertEqual(windows.window(6), vocab.encode("きくけこ"))
        batch = windows.training_batch(random.Random(1), size=2)
        self.assertEqual(tuple(batch.shape), (2, 4))
        self.assertEqual(batch[0, 0].item(), BOS)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)

    def test_seed_initialization_and_parameter_count(self):
        config = ModelConfig(vocab_size=1890)
        torch.manual_seed(42)
        first = SeedModel(config)
        torch.manual_seed(42)
        second = SeedModel(config)
        torch.manual_seed(43)
        different = SeedModel(config)
        for left, right in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(left, right))
        self.assertFalse(torch.equal(first.tokens.weight, different.tokens.weight))
        self.assertEqual(sum(p.numel() for p in first.parameters()), 97600)

    def test_attention_is_causal(self):
        model = SeedModel(ModelConfig(vocab_size=8))
        inputs = torch.tensor([[0, 2, 3, 4], [0, 2, 3, 5]])
        logits = model(inputs)
        torch.testing.assert_close(logits[0, :-1], logits[1, :-1])

    def test_validation_loss_counts_only_known_targets_in_primary_metric(self):
        model = SeedModel(ModelConfig(vocab_size=3, context=2))
        vocab = Vocabulary.from_text("甲")
        windows = Windows("甲乙甲", [0, 3], vocab, context=2)
        metrics = evaluate(model, windows, [0], batch_size=1)
        self.assertEqual(metrics["target_count"], 2)
        self.assertEqual(metrics["known_target_count"], 1)
        self.assertEqual(metrics["unk_rate"], 0.5)
        logits = model(torch.tensor([[2, UNK]]))
        self.assertAlmostEqual(metrics["loss_known"], -logits[0, 1].log_softmax(dim=-1)[2].item())

    def test_generation_repeats_for_all_three_seeds(self):
        vocab = Vocabulary.from_text("民藝甲乙丙")
        model = SeedModel(ModelConfig(vocab_size=len(vocab)))
        config = replace(GenerationConfig(), new_characters=5)
        state = torch.get_rng_state()
        first = generate(model, vocab, config, ("", "民藝"))
        self.assertEqual(first, generate(model, vocab, config, ("", "民藝")))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual([sample["seed"] for sample in first], [2026, 2027, 2028] * 2)
        for sample in first:
            self.assertEqual(len(sample["continuation"]), 5)
            self.assertEqual(sample["continuation"], vocab.decode(sample["generated_ids"]))

    def test_train_saves_step_zero_and_final_then_generate_with_bundle_only(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / "run"
            config = replace(TrainingConfig(), max_steps=1, evaluation_windows=2)
            generation = replace(GenerationConfig(), new_characters=5)
            train(DATA, output, config, generation, lambda: None)
            rows = [json.loads(line) for line in (output / "observations.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in rows], [0, 1])
            self.assertEqual(rows[1]["training_characters"], 512)
            self.assertEqual(rows[1]["parent_weights_sha256"], rows[0]["weights_sha256"])
            self.assertNotEqual(rows[0]["weights_sha256"], rows[1]["weights_sha256"])
            result = json.loads((output / "result.json").read_text())
            self.assertEqual(result["stop_reason"], "max_steps")
            expected = json.loads((output / rows[1]["samples_file"]).read_text())
            bundle = Path(tmp) / "bundle"
            bundle.mkdir()
            for name in ("run.json", "vocab.json", rows[1]["weights_file"]):
                shutil.copyfile(output / name, bundle / name)
            checkpoint = bundle / rows[1]["weights_file"]
            self.assertEqual(digest(checkpoint), rows[1]["weights_sha256"])
            self.assertIn("tokens.weight", load_file(checkpoint))
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                generate_saved(checkpoint, prompt=None)
            self.assertEqual(json.loads(stdout.getvalue()), expected)

    def test_time_limit_saves_step_zero(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / "limited"
            config = replace(TrainingConfig(), max_seconds=0.000001, evaluation_windows=1)
            train(DATA, output, config, replace(GenerationConfig(), new_characters=1), lambda: None)
            result = json.loads((output / "result.json").read_text())
            self.assertEqual((result["stop_reason"], result["steps"]), ("max_seconds", 0))
            self.assertTrue((output / "step-000000.safetensors").is_file())


if __name__ == "__main__":
    unittest.main()
