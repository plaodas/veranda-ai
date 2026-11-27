import contextlib
import io
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from veranda import checkpoint as cp
from veranda.overlap import TrainingOverlap, reference_windows
from veranda.rooting import generate_checkpoint, run_training, verify_run


DATA = Path(__file__).resolve().parent.parent / "data"


class OverlapTests(unittest.TestCase):
    def test_exact_metrics_and_duplicate_windows(self):
        scorer = TrainingOverlap("前あいうえおかきくけこ後")
        result = scorer.score("もしあいうえおかきくけなら")
        self.assertEqual(result["longest_match"], 9)
        self.assertEqual(result["matching_windows"], 2)
        self.assertEqual(result["eight_char_ratio"], 2 / 6)
        self.assertEqual(scorer.score("あい")["longest_match"], 2)
        self.assertIsNone(scorer.score("あい")["eight_char_ratio"])
        self.assertEqual(scorer.score("")["longest_match"], 0)
        self.assertEqual(TrainingOverlap("あ" * 9).score("あ" * 10)["matching_windows"], 3)

    def test_longest_match_against_brute_force(self):
        rng = random.Random(42)
        for _ in range(24):
            train = "".join(rng.choices("あいう", k=24))
            query = "".join(rng.choices("あいう", k=14))
            expected = max(
                len(query[start:end])
                for start in range(len(query) + 1)
                for end in range(start, len(query) + 1)
                if query[start:end] in train
            )
            self.assertEqual(TrainingOverlap(train).score(query)["longest_match"], expected)

    def test_real_text_windows_respect_section_boundaries(self):
        result = reference_windows("あいうえお甲乙丙丁戊", [0, 5, 10], width=4, count=8)
        self.assertEqual([entry["offset"] for entry in result], [0, 1, 5, 6])


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_to(self, root, step, resume=False, *, seconds=120, stopping=lambda: None):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_training(DATA, root, step, seconds, (0, 50), resume, stopping)

    def test_continuous_and_interrupted_50_updates_match(self):
        continuous, interrupted = self.root / "continuous", self.root / "interrupted"
        self.run_to(continuous, 50)
        checks = iter([None] * 17 + ["SIGTERM"])
        stopped = self.run_to(interrupted, 50, stopping=lambda: next(checks))
        self.assertEqual((stopped["step"], stopped["reason"]), (17, "SIGTERM"))
        self.run_to(interrupted, 50, resume=True)
        before, after = (root / "step-000050" for root in (continuous, interrupted))
        for name in ("model.safetensors", "training.safetensors", "training.json", "samples.json"):
            self.assertEqual((before / name).read_bytes(), (after / name).read_bytes(), name)
        observations = [cp.read(root / "observation.json") for root in (before, after)]
        for key in ("metrics", "training_characters", "overlaps", "reference_sha256"):
            self.assertEqual(observations[0][key], observations[1][key], key)
        self.assertGreater(observations[1]["training_seconds"], stopped["training_seconds"])
        self.assertEqual(generate_checkpoint(interrupted, DATA, 50), cp.read(after / "samples.json"))

    def test_incomplete_staging_is_ignored_and_resume_uses_last_commit(self):
        root = self.root / "interrupted"
        self.run_to(root, 2)
        staging = root / ".pending-unfinished"
        staging.mkdir()
        (staging / "model.safetensors").write_bytes(b"incomplete")
        self.assertEqual([meta["step"] for _, meta, _ in verify_run(root, DATA)], [0, 2])
        report = self.run_to(root, 3, resume=True)
        self.assertEqual(report["initial_step"], 2)
        self.assertEqual([meta["step"] for _, meta, _ in verify_run(root, DATA)], [0, 2, 3])
        self.assertEqual((staging / "model.safetensors").read_bytes(), b"incomplete")

    def test_committed_tampering_is_detected(self):
        root = self.root / "tampered"
        self.run_to(root, 1)
        original = (root / "step-000001" / "training.safetensors").read_bytes()
        path = root / "step-000001" / "training.safetensors"
        path.write_bytes(original + b"x")
        with self.assertRaisesRegex(ValueError, "Checkpoint hash mismatch"):
            verify_run(root, DATA)
        with self.assertRaisesRegex(ValueError, "Checkpoint hash mismatch"):
            self.run_to(root, 2, resume=True)
        self.assertFalse((root / "step-000002").exists())

    def test_run_lock_and_time_limit(self):
        root = self.root / "limited"
        root.mkdir()
        with cp.lock(root):
            with self.assertRaisesRegex(ValueError, "already open"):
                self.run_to(root, 50)
        result = self.run_to(root, 50, seconds=0.000001)
        self.assertEqual((result["step"], result["reason"]), (0, "max_seconds"))
        self.assertEqual(verify_run(root, DATA)[-1][1]["step"], 0)


if __name__ == "__main__":
    unittest.main()
