from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

from veranda import checkpoint as cp
from veranda.data import digest
from veranda.experiment import TrainingConfig
from veranda.phase1.metrics import character_kind, divergence, occurrences, token_probe
from veranda.phase1.publication import verify_archive
from veranda.phase1.selection import blind_document
from veranda.phase1.training import (BASELINE, INDIVIDUALS, draw, initialize, inputs,
                                     run_training, verify)


DATA = Path(__file__).resolve().parent.parent / "data"
FIRST = next(iter(INDIVIDUALS))


class Phase1Tests(unittest.TestCase):
    def test_batch_order_matches_the_legacy_tensor(self):
        _, _, _, _, _, windows = inputs(DATA)
        previous, current = random.Random(42), random.Random(42)
        train = windows["train"]
        for _ in range(50):
            expected = train.training_batch(previous, 8).tolist()
            actual = [train.window(offset, bos=bos) for offset, bos in draw(train, current, 8)]
            self.assertEqual(expected, actual)

    def test_initialization_only_uses_the_designated_seed(self):
        _, _, config, _, _, _ = inputs(DATA)
        before = torch.get_rng_state()
        first = initialize(config, 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(first.tokens.weight, initialize(config, 42).tokens.weight))
        models = [initialize(config, seed).tokens.weight for seed in INDIVIDUALS.values()]
        for i in range(len(models)):
            for j in range(i):
                self.assertFalse(torch.equal(models[i], models[j]))

    def test_metrics_and_probe(self):
        self.assertEqual([character_kind(x) for x in "あｱ藝Ａ３ 。々"],
                         ["hiragana", "katakana", "kanji", "latin", "digit",
                          "space", "punctuation_symbol", "other"])
        self.assertEqual(occurrences("あああ", "ああ"), 2)
        self.assertEqual(divergence([1, 2], [2, 4]), 0)
        self.assertEqual(divergence([1, 0], [0, 1]), 1)
        logits = torch.tensor([100.0, 200.0, 2.0, 2.0, 1.0])
        row = token_probe(logits, 4, 0.8, 2)
        self.assertEqual(row["rank"], 3)
        self.assertAlmostEqual(row["probability"], 1 / (1 + 2 * 2.718281828), places=8)
        self.assertEqual(row["sampling_probability"], 0.0)
        self.assertFalse(row["in_top_k"])

    def test_blind_form_does_not_show_generation_seeds(self):
        panels = {"A": [{"prompt": "民藝", "seed": 2029, "continuation": "そのまま"}]}
        form = blind_document(panels)
        self.assertNotIn("2029", form)
        self.assertIn("そのまま", form)
        self.assertLess(form.index("最初の印象"), form.index("個別評価"))

    def test_resume_recovery_and_observation_do_not_change_training(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            regular, restart = root / "continuous", root / "interrupted"
            run_training(DATA, regular, FIRST, steps=50, observe=(30,))
            checks = iter([None] * 17 + ["SIGTERM"])
            session = run_training(DATA, restart, FIRST, steps=50, stopping=lambda: next(checks))
            self.assertEqual((session["step"], session["reason"]), (17, "SIGTERM"))
            pending = restart / FIRST / ".pending-test"
            pending.mkdir()
            (pending / "model.safetensors").write_bytes(b"unfinished")
            subprocess.run([sys.executable, "-B", "-m", "veranda.phase1", "--base", str(restart),
                            "train", FIRST, "--steps", "50", "--resume"], check=True, capture_output=True)
            left, right = (verify(base, FIRST, DATA)[-1][0] for base in (regular, restart))
            for name in ("model.safetensors", "training.safetensors", "training.json", "samples.json"):
                self.assertEqual(digest(left / name), digest(right / name))
            obs = [cp.read(path / "observation.json") for path in (left, right)]
            for key in ("metrics", "batch_prefix_sha256", "probes"):
                self.assertEqual(obs[0][key], obs[1][key])
            self.assertGreater(obs[1]["training_seconds"], session["training_seconds"])
            table = restart / "batches.json"
            clean = root / "clean-batches.json"
            shutil.copyfile(table, clean)
            table.write_text(table.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "batch table differs"):
                verify(restart, FIRST, DATA)
            shutil.copyfile(clean, table)
            weights = right / "model.safetensors"
            weights.write_bytes(weights.read_bytes() + b"bad")
            with self.assertRaisesRegex(ValueError, "Checkpoint hash mismatch"):
                verify(restart, FIRST, DATA)

    def test_fresh_acquisition_preserves_content_identity_and_records_date(self):
        with TemporaryDirectory() as temp:
            data = Path(temp) / "data"
            shutil.copytree(DATA, data)
            path = data / "manifest.json"
            manifest = cp.read(path)
            recorded = "2026-11-29T01:02:03+09:00"
            manifest["source"]["retrieved_at"] = recorded
            cp.write(path, manifest)
            source, *_ = inputs(data)
            self.assertEqual(source["retrieved_at"], recorded)
            self.assertEqual(source["manifest_sha256"], digest(path))
            manifest["split"]["validation_first_heading"] += "改変"
            cp.write(path, manifest)
            with self.assertRaisesRegex(ValueError, "vocabulary, and split"):
                inputs(data)

    def test_published_checkpoint_records_are_verifiable(self):
        self.assertEqual(len(verify_archive(BASELINE)), 8)
        for individual in INDIVIDUALS:
            records = verify_archive(DATA.parent / "runs" / "phase1" / individual)
            self.assertEqual([record["step"] for record in records], [0, 50, 100, 200, 500, 1000, 2000, 5000])

    def test_public_verification_detects_tampering_without_weights(self):
        with TemporaryDirectory() as temp:
            public = Path(temp) / "archive"
            shutil.copytree(BASELINE, public, ignore=shutil.ignore_patterns("*.safetensors", "training.json", ".lock"))
            self.assertEqual(len(verify_archive(public)), 8)
            sample = public / "step-000000" / "samples.json"
            sample.write_bytes(sample.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Archived file hash mismatch"):
                verify_archive(public)

    @unittest.skipUnless(any(BASELINE.glob("step-*/model.safetensors")), "private Phase 0B weights are unavailable")
    def test_legacy_reference_is_verified_without_writing_to_it(self):
        prior = cp.read(BASELINE / "run.json")
        self.assertEqual(TrainingConfig().batch_size, prior["training"]["batch_size"])
        self.assertEqual(len(cp.verified_chain(BASELINE, digest(BASELINE / "run.json"))), 8)


if __name__ == "__main__":
    unittest.main()
