"""Train, resume, verify, and sample a Phase 0B Seed-S run."""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import random
import signal
from time import monotonic, process_time, time_ns

from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from . import checkpoint as cp
from .data import Vocabulary, digest
from .experiment import (
    GenerationConfig, TrainingConfig, Windows, code_provenance,
    environment, evaluate, generate, memory,
)
from .model import ModelConfig, SeedModel
from .overlap import TrainingOverlap, reference_windows

OBSERVATIONS = (0, 50, 100, 200, 500, 1000, 2000, 5000)


def data_provenance(data):
    manifest_path = data / "manifest.json"
    manifest = cp.read(manifest_path)
    hashes = {}
    for name, details in sorted(manifest["files"].items()):
        hashes[name] = digest(data / name)
        if hashes[name] != details["sha256"]:
            raise ValueError(f"Data hash mismatch: {name}")
    return manifest, {"manifest_sha256": digest(manifest_path), "files": hashes}


def setup_run(root, config, generation, model, data, resume):
    path = root / "run.json"
    training = asdict(config)
    for field in ("max_steps", "max_seconds", "observe_every"):
        del training[field]
    shared = json.loads(json.dumps({
        "schema": 1,
        "individual_id": root.name,
        "model": asdict(model.config),
        "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training": training,
        "generation": asdict(generation),
        "initialization": "Phase 0A Seed-S; normal(mean=0,std=0.02) and LayerNorm defaults",
        "data": data,
        "environment": environment(config.threads),
    }))
    code = code_provenance()
    if path.exists():
        if not resume:
            raise ValueError("Run already exists; use --resume")
        saved = cp.read(path)
        if any(saved.get(key) != value for key, value in shared.items()):
            raise ValueError("Run data, training configuration, or environment differs")
        if saved["code"]["file_sha256"] != code["file_sha256"]:
            raise ValueError("Run source or dependency lock differs")
        return saved
    if any(root.glob("step-*")) or resume:
        raise ValueError("Missing run.json; an initial session must create the run")
    saved = {**shared, "started_at": datetime.now().astimezone().isoformat(), "code": code}
    cp.atomic_json(path, saved)
    return saved


def verify_run(root, data):
    with cp.lock(root):
        _, source = data_provenance(data)
        run_path = root / "run.json"
        run = cp.read(run_path)
        if run["data"] != source:
            raise ValueError("Run data hashes differ")
        if run["code"]["file_sha256"] != code_provenance()["file_sha256"]:
            raise ValueError("Run source or dependency lock differs")
        chain = cp.verified_chain(root, digest(run_path))
        if not chain:
            raise ValueError("No committed checkpoint")
        return chain


def run_training(data, root, max_steps, max_seconds, observe, resume=False, stopping=lambda: None):
    start = monotonic()
    cpu_start = process_time()
    root.mkdir(parents=True, exist_ok=True)
    with cp.lock(root):
        return _train(data, root, max_steps, max_seconds, observe, resume, stopping, start, cpu_start)


def _train(data, root, max_steps, max_seconds, observe, resume, stopping, start, cpu_start):
    config, generation = TrainingConfig(), GenerationConfig()
    manifest, source = data_provenance(data)
    processed = data / "processed"
    vocabulary = Vocabulary.load(processed / "vocab.json")
    model_config = ModelConfig(vocab_size=len(vocabulary))
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    model = SeedModel(model_config)
    saved = setup_run(root, config, generation, model, source, resume)
    run_hash = digest(root / "run.json")
    chain = cp.verified_chain(root, run_hash)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, betas=config.betas, eps=config.epsilon,
        weight_decay=config.weight_decay, foreach=False, fused=False,
    )
    progress = {"step": 0, "training_characters": 0, "training_seconds": 0.0}
    parent = None
    if chain:
        path, last, parent = chain[-1]
        if max_steps < last["step"]:
            raise ValueError("Target step precedes latest checkpoint")
        cp.restore(path, model, optimizer, rng)
        progress = {key: last[key] for key in progress}

    texts = {name: (processed / f"{name}.txt").read_text(encoding="utf-8") for name in ("train", "validation")}
    offsets = {name: manifest["split"][f"{name}_section_offsets"] for name in texts}
    windows = {name: Windows(text, offsets[name], vocabulary, model_config.context) for name, text in texts.items()}
    fixed = {name: split.evaluation_starts(config.evaluation_windows) for name, split in windows.items()}
    overlap = TrainingOverlap(texts["train"])
    reference_path = root / "overlap_reference.json"
    references = {
        name: [
            {"offset": ref["offset"], **overlap.score(ref["text"])}
            for ref in reference_windows(text, offsets[name], width=generation.new_characters)
        ]
        for name, text in texts.items()
    }
    if reference_path.exists():
        if cp.read(reference_path) != references:
            raise ValueError("Real-text overlap reference differs")
    else:
        cp.atomic_json(reference_path, references)
    reference_sha = digest(reference_path)

    initial_step = last_saved = progress["step"]
    started = datetime.fromisoformat(saved["started_at"])
    observations = set(observe)
    observed = []
    batch_characters = config.batch_size * model_config.context

    def save():
        nonlocal parent, last_saved
        observation_start = monotonic()
        metrics = {
            name: evaluate(model, split, fixed[name], config.batch_size)
            for name, split in windows.items()
        }
        samples = generate(model, vocabulary, generation, ("", generation.prompt))
        overlaps = [
            {"prompt": s["prompt"], "seed": s["seed"], **overlap.score(s["continuation"])}
            for s in samples
        ]
        now = datetime.now().astimezone()
        observation = {
            **progress, "metrics": metrics, "evaluation_start_offsets": fixed,
            "overlaps": overlaps, "reference_sha256": reference_sha,
            "dataset_equivalent_repetitions": progress["training_characters"] / len(texts["train"]),
            "observed_at": now.isoformat(),
            "cultivation_elapsed_days": (now - started).total_seconds() / 86400,
            "session_elapsed_seconds": monotonic() - start,
            "session_cpu_process_seconds": process_time() - cpu_start,
            **memory(),
        }
        parent = cp.publish(root, run_hash, parent, progress, model, optimizer, rng, observation, samples)
        last_saved = progress["step"]
        observed.append({"step": last_saved, "seconds": monotonic() - observation_start})
        print(f"step {last_saved}: train {metrics['train']['loss_all']:.4f}, "
              f"validation known {metrics['validation']['loss_known']:.4f}", flush=True)

    if not chain:
        save()
    reason = None
    while True:
        reason = stopping()
        if reason:
            break
        if progress["step"] >= max_steps:
            reason = "max_steps"
            break
        if monotonic() - start >= max_seconds:
            reason = "max_seconds"
            break
        update_start = monotonic()
        model.train()
        batch = windows["train"].training_batch(rng, config.batch_size)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite optimization loss at step {progress['step'] + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
        optimizer.step()
        progress["step"] += 1
        progress["training_characters"] += batch_characters
        progress["training_seconds"] += monotonic() - update_start
        if progress["step"] in observations:
            save()
    if progress["step"] != last_saved:
        save()
    report = {
        "initial_step": initial_step, **progress, "reason": reason, "checkpoint_sha256": parent,
        "max_steps": max_steps, "max_seconds": max_seconds, "observation_steps": sorted(observations),
        "session_elapsed_seconds": monotonic() - start, "observation_durations": observed,
        "session_cpu_process_seconds": process_time() - cpu_start,
    }
    cp.atomic_json(root / f"session-{time_ns()}.json", report)
    return report


def generate_checkpoint(root, data, step):
    chain = verify_run(root, data)
    path = chain[-1][0] if step is None else next(
        (path for path, metadata, _ in chain if metadata["step"] == step), None,
    )
    if path is None:
        raise ValueError(f"No checkpoint at step {step}")
    run = cp.read(root / "run.json")
    vocabulary = Vocabulary.load(data / "processed" / "vocab.json")
    config = GenerationConfig(**run["generation"])
    torch.set_num_threads(run["training"]["threads"])
    model = SeedModel(ModelConfig(**run["model"]))
    model.load_state_dict(load_file(path / "model.safetensors", device="cpu"))
    return generate(model, vocabulary, config, ("", config.prompt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "verify", "generate"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--run", type=Path, required=True)
        if name == "train":
            command.add_argument("--steps", type=int, required=True)
            command.add_argument("--seconds", type=float, required=True)
            command.add_argument("--observe", default=",".join(map(str, OBSERVATIONS)))
            command.add_argument("--resume", action="store_true")
        if name == "generate":
            command.add_argument("--step", type=int)
    args = parser.parse_args()
    if args.command == "verify":
        chain = verify_run(args.run, args.data)
        print(f"Verified {len(chain)} checkpoints through step {chain[-1][1]['step']}: {chain[-1][2]}")
        return
    if args.command == "generate":
        print(json.dumps(generate_checkpoint(args.run, args.data, args.step), ensure_ascii=False, indent=2))
        return
    try:
        observe = {int(step) for step in args.observe.split(",")} if args.observe else set()
    except ValueError:
        parser.error("--observe expects comma-separated non-negative steps")
    if any(step < 0 for step in observe) or args.steps < 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Training requires non-negative steps and a positive finite time limit")
    received = None

    def request_stop(number, _frame):
        nonlocal received
        received = signal.Signals(number).name

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    report = run_training(args.data, args.run, args.steps, args.seconds, observe, args.resume, lambda: received)
    print(f"Stopped at step {report['step']} ({report['reason']})", flush=True)


if __name__ == "__main__":
    main()
