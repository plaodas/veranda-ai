"""Train Seed-S on CPU or generate from a saved Phase 0A snapshot."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import distributions
import json
import math
from pathlib import Path
import platform
import random
import resource
import signal
import statistics
import subprocess
from time import monotonic, process_time

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from .data import BOS, TEXT_NAME, UNK, ZIP_NAME, Vocabulary, digest, write_json
from .model import ModelConfig, SeedModel


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int = 50
    max_seconds: float = 120
    observe_every: int = 10
    threads: int = 3
    batch_size: int = 8
    evaluation_windows: int = 64
    seed: int = 42
    learning_rate: float = 3e-4
    betas: tuple = (0.9, 0.95)
    epsilon: float = 1e-8
    weight_decay: float = 0.01
    clip_norm: float = 1.0


@dataclass(frozen=True)
class GenerationConfig:
    prompt: str = "民藝"
    seeds: tuple = (2026, 2027, 2028)
    temperature: float = 0.8
    top_k: int = 20
    new_characters: int = 120


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Windows:
    def __init__(self, text, offsets, vocabulary, context):
        if not offsets or offsets[0] != 0 or offsets[-1] != len(text):
            raise ValueError("Section offsets must cover this split exactly")
        if any(left >= right for left, right in zip(offsets, offsets[1:])):
            raise ValueError("Section offsets must be increasing")
        self.tokens = vocabulary.encode(text)
        self.context = context
        self.starts = [
            start
            for left, right in zip(offsets, offsets[1:])
            for start in range(left, right - context)
        ]
        self.paragraphs = []
        for left, right in zip(offsets, offsets[1:]):
            start = left
            for line in text[left:right].splitlines(keepends=True):
                if line.strip() and start + context <= right:
                    self.paragraphs.append(start)
                start += len(line)
        if not self.starts:
            raise ValueError("No complete next-character windows for this split")

    def window(self, start, bos=False):
        end = start + self.context + (not bos)
        tokens = self.tokens[start:end]
        return [BOS, *tokens] if bos else tokens

    def training_batch(self, rng, size):
        if not self.paragraphs:
            raise ValueError("No paragraph has enough following text for a BOS window")
        rows = [self.window(rng.choice(self.paragraphs), bos=True)]
        rows.extend(self.window(rng.choice(self.starts)) for _ in range(size - 1))
        return torch.tensor(rows, dtype=torch.long)

    def evaluation_starts(self, limit):
        size = min(limit, len(self.starts))
        if size == 1:
            return [self.starts[0]]
        last = len(self.starts) - 1
        return [self.starts[index * last // (size - 1)] for index in range(size)]


@torch.inference_mode()
def evaluate(model, windows, starts, batch_size):
    model.eval()
    all_loss = known_loss = known_count = total = 0
    for offset in range(0, len(starts), batch_size):
        rows = torch.tensor([windows.window(start) for start in starts[offset:offset + batch_size]])
        logits = model(rows[:, :-1])
        targets = rows[:, 1:].reshape(-1)
        losses = F.cross_entropy(logits.flatten(0, 1), targets, reduction="none")
        known = targets != UNK
        all_loss += losses.sum().item()
        known_loss += losses[known].sum().item()
        known_count += known.sum().item()
        total += targets.numel()
    return {
        "loss_all": all_loss / total,
        "loss_known": known_loss / known_count if known_count else None,
        "unk_rate": (total - known_count) / total,
        "target_count": total,
        "known_target_count": known_count,
    }


@torch.inference_mode()
def generate(model, vocabulary, config, prompts):
    model.eval()
    results = []
    k = min(config.top_k, len(vocabulary.characters))
    for prompt in prompts:
        prompt_ids = [BOS, *vocabulary.encode(prompt)]
        for seed in config.seeds:
            rng = torch.Generator(device="cpu").manual_seed(seed)
            ids = prompt_ids.copy()
            for _ in range(config.new_characters):
                tokens = torch.tensor([ids[-model.config.context:]])
                scores = model(tokens)[0, -1, 2:] / config.temperature
                values, indices = scores.topk(k)
                choice = torch.multinomial(values.softmax(dim=-1), 1, generator=rng).item()
                ids.append(indices[choice].item() + 2)
            continuation = ids[len(prompt_ids):]
            results.append({
                "prompt": prompt, "prompt_ids": prompt_ids, "seed": seed,
                "temperature": config.temperature, "top_k": k,
                "continuation": vocabulary.decode(continuation), "generated_ids": continuation,
            })
    return results


def code_provenance():
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    paths = sorted((root / "veranda").glob("*.py")) + [root / "requirements.lock"]
    return {"git_head": head, "file_sha256": {str(path.relative_to(root)): digest(path) for path in paths}}


def environment(threads):
    cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    cpu = next(
        (line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name")),
        platform.machine(),
    )
    return {
        "os": platform.freedesktop_os_release().get("PRETTY_NAME", platform.system()),
        "kernel": platform.release(), "machine": platform.machine(), "cpu": cpu, "device": "cpu",
        "dtype": "float32", "threads": threads, "python": platform.python_version(),
        "libraries": dict(sorted((package.metadata["Name"], package.version) for package in distributions())),
    }


def memory():
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    rss = next(int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS:"))
    return {
        "cpu_rss_bytes": rss * 1024,
        "cpu_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "gpu_memory_bytes": None,
    }


def train(data, output, config, generation, stopping):
    start_time = monotonic()
    started = datetime.now().astimezone()
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    manifest = read_json(data / "manifest.json")
    processed = data / "processed"
    vocabulary = Vocabulary.load(processed / "vocab.json")
    if UNK in vocabulary.encode(generation.prompt):
        raise ValueError("Fixed observation prompt must be in the training vocabulary")
    texts = {name: (processed / f"{name}.txt").read_text(encoding="utf-8") for name in ("train", "validation")}
    model_config = ModelConfig(vocab_size=len(vocabulary))
    windows = {
        name: Windows(text, manifest["split"][f"{name}_section_offsets"], vocabulary, model_config.context)
        for name, text in texts.items()
    }
    evaluation_starts = {name: split.evaluation_starts(config.evaluation_windows) for name, split in windows.items()}
    model = SeedModel(model_config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, betas=config.betas, eps=config.epsilon,
        weight_decay=config.weight_decay, foreach=False, fused=False,
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "samples").mkdir()
    vocabulary.save(output / "vocab.json")
    run_path = output / "run.json"
    write_json(run_path, {
        "schema": 1, "individual_id": output.name, "individual_type": "Seed-S",
        "started_at": started.isoformat(timespec="microseconds"),
        "model": asdict(model_config),
        "parameter_count": sum(tensor.numel() for tensor in model.parameters() if tensor.requires_grad),
        "initialization": {"linear_and_embedding": "normal(mean=0, std=0.02)", "layer_norm": "scale=1, bias=0", "seed": config.seed},
        "training": asdict(config), "generation": asdict(generation),
        "evaluation_start_offsets": evaluation_starts,
        "data_manifest_sha256": digest(data / "manifest.json"),
        "data_sha256": {
            name: digest(data / name) for name in (
                f"raw/{ZIP_NAME}", f"raw/{TEXT_NAME}", "processed/corpus.txt",
                "processed/train.txt", "processed/validation.txt", "processed/vocab.json",
            )
        },
        "code": code_provenance(), "environment": environment(config.threads),
    })
    run_hash = digest(run_path)
    vocabulary_size = (output / "vocab.json").stat().st_size
    step = 0
    durations = []
    last_observed = -1
    parent_hash = None
    train_characters = len(texts["train"])
    batch_characters = config.batch_size * model_config.context

    def observe(log):
        nonlocal last_observed, parent_hash
        name = f"step-{step:06}"
        path = output / f"{name}.safetensors"
        metrics = {key: evaluate(model, split, evaluation_starts[key], config.batch_size) for key, split in windows.items()}
        samples_path = output / "samples" / f"{name}.json"
        write_json(samples_path, generate(model, vocabulary, generation, ("", generation.prompt)))
        save_file(model.state_dict(), path)
        elapsed = monotonic() - start_time
        checkpoint_hash = digest(path)
        row = {
            "individual_id": output.name, "step": step, "training_characters": step * batch_characters,
            "dataset_equivalent_repetitions": step * batch_characters / train_characters,
            "training_seconds": sum(durations), "elapsed_seconds": elapsed,
            "cpu_process_seconds": process_time(),
            "cultivation_elapsed_days": (datetime.now().astimezone() - started).total_seconds() / 86400,
            "observed_at": datetime.now().astimezone().isoformat(timespec="microseconds"),
            **memory(), "metrics": metrics,
            "weights_file": path.name, "weights_sha256": checkpoint_hash, "parent_weights_sha256": parent_hash,
            "weights_bytes": path.stat().st_size,
            "inference_bundle_bytes": path.stat().st_size + run_path.stat().st_size + vocabulary_size,
            "samples_file": str(samples_path.relative_to(output)), "samples_sha256": digest(samples_path),
            "run_sha256": run_hash,
        }
        log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        log.flush()
        last_observed, parent_hash = step, checkpoint_hash
        known = metrics["validation"]["loss_known"]
        print(f"step {step}: train {metrics['train']['loss_all']:.4f}, validation known "
              f"{known if known is not None else 'n/a'}", flush=True)

    with (output / "observations.jsonl").open("x", encoding="utf-8") as log:
        observe(log)
        while not stopping() and step < config.max_steps and monotonic() - start_time < config.max_seconds:
            update_start = monotonic()
            model.train()
            batch = windows["train"].training_batch(rng, config.batch_size)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite optimization loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
            optimizer.step()
            durations.append(monotonic() - update_start)
            step += 1
            if step % config.observe_every == 0:
                observe(log)
        if step != last_observed:
            observe(log)

    steady = durations[5:]
    seconds = sum(steady)
    result = {
        "stop_reason": stopping() or ("max_steps" if step == config.max_steps else "max_seconds"),
        "steps": step, "elapsed_seconds": monotonic() - start_time,
        "training_seconds": sum(durations), "updates_seconds": durations,
        "warmup_updates": min(5, step), "steady_updates": len(steady),
        "steady_median_update_seconds": statistics.median(steady) if steady else None,
        "steady_characters_per_second": len(steady) * batch_characters / seconds if seconds else None,
        "cpu_process_seconds": process_time(),
    }
    write_json(output / "result.json", result)


def generate_saved(checkpoint, prompt):
    run = read_json(checkpoint.parent / "run.json")
    torch.set_num_threads(run["training"]["threads"])
    vocabulary = Vocabulary.load(checkpoint.parent / "vocab.json")
    model = SeedModel(ModelConfig(**run["model"]))
    model.load_state_dict(load_file(checkpoint, device="cpu"))
    config = GenerationConfig(**run["generation"])
    prompts = ("", config.prompt) if prompt is None else (prompt,)
    print(json.dumps(generate(model, vocabulary, config, prompts), ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("data"))
    training.add_argument("--output", type=Path, required=True)
    defaults = TrainingConfig()
    training.add_argument("--max-steps", type=int, default=defaults.max_steps)
    training.add_argument("--max-seconds", type=float, default=defaults.max_seconds)
    generation = commands.add_parser("generate")
    generation.add_argument("--checkpoint", type=Path, required=True)
    generation.add_argument("--prompt")
    args = parser.parse_args()
    if args.command == "generate":
        generate_saved(args.checkpoint, args.prompt)
        return
    if args.max_steps < 1 or not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("Training limits must be positive and finite")
    received = None

    def request_stop(number, _frame):
        nonlocal received
        received = signal.Signals(number).name

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    train(
        args.data, args.output, TrainingConfig(max_steps=args.max_steps, max_seconds=args.max_seconds),
        GenerationConfig(), lambda: received,
    )


if __name__ == "__main__":
    main()
