"""CPU-only Phase 1 runs. Phase 0 files are read-only inputs."""

from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
from time import monotonic, process_time, time_ns

import torch
from torch.nn import functional as F

from .. import checkpoint as cp
from ..data import Vocabulary, digest
from ..experiment import (GenerationConfig, TrainingConfig, Windows, code_provenance,
                          environment, evaluate, generate, memory)
from ..model import ModelConfig, SeedModel
from ..overlap import TrainingOverlap, reference_windows
from ..rooting import OBSERVATIONS, data_provenance
from .metrics import probe, score_sample


INDIVIDUALS = {"seed-s-042": 42, "seed-s-043": 43, "seed-s-044": 44}
SAMPLER_SEED, TORCH_SEED = 42, 31415
ADDITIONAL = tuple(range(2029, 2041))
TARGET = 5000
INITIAL_HASH = hashlib.sha256(b"").hexdigest()
PROJECT = Path(__file__).resolve().parents[2]
BASELINE = PROJECT / "runs" / "seed-s-phase0b"
ARCHIVED_MANIFEST = PROJECT / "provenance" / "phase0a-data-manifest.json"


def draw(windows, rng, size):
    return [[rng.choice(windows.paragraphs), True], *[[rng.choice(windows.starts), False] for _ in range(size - 1)]]


def batch_hash(parent, step, batch):
    message = json.dumps([step, batch], separators=(",", ":")).encode()
    return hashlib.sha256(bytes.fromhex(parent) + message).hexdigest()


def make_table(windows, size, steps=TARGET):
    rng = random.Random(SAMPLER_SEED)
    parent = INITIAL_HASH
    rows = []
    for step in range(1, steps + 1):
        batch = draw(windows, rng, size)
        parent = batch_hash(parent, step, batch)
        rows.append({"step": step, "batch": batch, "prefix_sha256": parent})
    return rows


def phase1_code():
    code = code_provenance()
    for file in sorted(Path(__file__).parent.glob("*.py")):
        code["file_sha256"][f"veranda/phase1/{file.name}"] = digest(file)
    return code


def setup(base, source, windows, offsets, config, generation):
    path = base / "experiment.json"
    table_path = base / "batches.json"
    settings = asdict(config)
    for field in ("max_steps", "max_seconds", "observe_every", "seed"):
        del settings[field]
    definition = json.loads(json.dumps({
        "schema": 1, "data": source, "individuals": INDIVIDUALS,
        "training": settings, "generation": asdict(generation), "additional_seeds": ADDITIONAL,
        "observation_steps": OBSERVATIONS, "evaluation_offsets": offsets,
        "environment": environment(config.threads),
        "randomness": {"training_python": SAMPLER_SEED, "training_torch_cpu": TORCH_SEED,
                       "evaluation": "fixed windows; no random draws",
                       "generation": "separate CPU generator per prompt and seed"},
        "code_sha256": phase1_code()["file_sha256"],
    }))
    with cp.lock(base):
        if path.exists():
            frozen = cp.read(path)
            if (any(frozen[key] != value for key, value in definition.items())
                    or digest(table_path) != frozen["batch_table_sha256"]):
                raise ValueError("Phase 1 common definition or batch table differs")
        else:
            cp.atomic_json(table_path, make_table(windows, config.batch_size))
            frozen = {**definition, "batch_table_sha256": digest(table_path)}
            cp.atomic_json(path, frozen)
    return frozen, cp.read(table_path)


def initialize(model_config, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return SeedModel(model_config)


def checked_chain(base, root, experiment, table):
    run_path = root / "run.json"
    run = cp.read(run_path)
    if run["phase1_definition_sha256"] != digest(base / "experiment.json"):
        raise ValueError("Run references a different common definition")
    chain = cp.verified_chain(root, digest(run_path))
    for folder, meta, _ in chain:
        step = meta["step"]
        expected = table[step - 1]["prefix_sha256"] if step else INITIAL_HASH
        obs = cp.read(folder / "observation.json")
        if (meta["batch_prefix_sha256"] != expected or obs["batch_prefix_sha256"] != expected
                or obs["batch_table_sha256"] != experiment["batch_table_sha256"]
                or meta["training_characters"] != step * 8 * run["model"]["context"]):
            raise ValueError(f"Batch provenance mismatch at step {step}")
    return chain


def phase1_data(data):
    manifest, source = data_provenance(data)
    baseline = cp.read(BASELINE / "run.json")["data"]
    if digest(ARCHIVED_MANIFEST) != baseline["manifest_sha256"]:
        raise ValueError("Archived data manifest differs from the Phase 0B record")
    archived = cp.read(ARCHIVED_MANIFEST)
    if (source["files"] != baseline["files"]
            or any(manifest[name] != archived[name] for name in ("split", "vocabulary_size_with_reserved"))):
        raise ValueError("Phase 1 requires the Phase 0B data, vocabulary, and split")
    retrieved_at = manifest["source"]["retrieved_at"]
    if datetime.fromisoformat(retrieved_at).utcoffset() is None:
        raise ValueError("The dataset retrieval time must include a time zone")
    return manifest, {**source, "retrieved_at": retrieved_at}


def inputs(data):
    manifest, source = phase1_data(data)
    processed = data / "processed"
    vocabulary = Vocabulary.load(processed / "vocab.json")
    model = ModelConfig(vocab_size=len(vocabulary))
    texts = {name: (processed / f"{name}.txt").read_text() for name in ("train", "validation")}
    sections = {name: manifest["split"][f"{name}_section_offsets"] for name in texts}
    windows = {name: Windows(text, sections[name], vocabulary, model.context) for name, text in texts.items()}
    return source, vocabulary, model, texts, sections, windows


def run_training(data, base, individual, steps=TARGET, seconds=900, resume=False,
                 observe=OBSERVATIONS, stopping=lambda: None):
    start, cpu_start = monotonic(), process_time()
    config, generation = TrainingConfig(), GenerationConfig()
    source, vocab, model_config, texts, sections, windows = inputs(data)
    base.mkdir(parents=True, exist_ok=True)
    fixed = {name: split.evaluation_starts(config.evaluation_windows) for name, split in windows.items()}
    experiment, table = setup(base, source, windows["train"], fixed, config, generation)
    root = base / individual
    root.mkdir(exist_ok=True)

    with cp.lock(root):
        torch.set_num_threads(config.threads)
        torch.random.default_generator.manual_seed(TORCH_SEED)
        model = initialize(model_config, INDIVIDUALS[individual])
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, betas=config.betas,
                                      eps=config.epsilon, weight_decay=config.weight_decay, foreach=False, fused=False)
        rng = random.Random(SAMPLER_SEED)
        run_path = root / "run.json"
        run = {
            "schema": 1, "individual_id": individual, "initialization_seed": INDIVIDUALS[individual],
            "initialization": "normal(mean=0,std=0.02) and LayerNorm defaults",
            "parent_individual": None, "model": asdict(model_config),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "phase1_definition_sha256": digest(base / "experiment.json"),
            "batch_table_sha256": experiment["batch_table_sha256"],
        }
        if run_path.exists():
            if not resume:
                raise ValueError("Run already exists; use --resume")
            saved = cp.read(run_path)
            if any(saved[key] != val for key, val in run.items()):
                raise ValueError("Individual configuration differs")
        elif resume:
            raise ValueError("Run missing; cannot resume")
        else:
            saved = {**run, "started_at": datetime.now().astimezone().isoformat(), "git_head": phase1_code()["git_head"]}
            cp.atomic_json(run_path, saved)
        run_hash = digest(run_path)
        chain = checked_chain(base, root, experiment, table)
        progress = {"step": 0, "training_characters": 0, "training_seconds": 0.0,
                    "batch_prefix_sha256": INITIAL_HASH}
        parent = None
        if chain:
            folder, last, parent = chain[-1]
            if steps < last["step"]:
                raise ValueError("Target precedes the latest checkpoint")
            cp.restore(folder, model, optimizer, rng)
            progress = {key: last[key] for key in progress}
        return cultivate(root, run_hash, saved, steps, seconds, set(observe), stopping, start, cpu_start,
                         config, generation, model, optimizer, rng, vocab, windows, fixed, texts,
                         sections, experiment, table, progress, parent)


def cultivate(root, run_hash, saved, steps, seconds, observe, stopping, start, cpu_start,
              config, generation, model, optimizer, rng, vocab, windows, fixed, texts,
              sections, experiment, table, progress, parent):
    training = TrainingOverlap(texts["train"])
    corpus = TrainingOverlap(texts["train"] + texts["validation"])
    reference_path = root / "overlap_reference.json"
    references = {
        name: [{"offset": ref["offset"], **training.score(ref["text"])}
               for ref in reference_windows(text, sections[name], width=generation.new_characters)]
        for name, text in texts.items()
    }
    if reference_path.exists():
        if cp.read(reference_path) != references:
            raise ValueError("Real-text controls differ")
    else:
        cp.atomic_json(reference_path, references)
    reference_sha = digest(reference_path)
    initial = last_saved = progress["step"]
    started = datetime.fromisoformat(saved["started_at"])
    observations = []
    prompts = ("", generation.prompt)

    def save():
        nonlocal last_saved, parent
        observed_at = datetime.now().astimezone()
        tick = monotonic()
        metrics = {name: evaluate(model, split, fixed[name], config.batch_size) for name, split in windows.items()}
        samples = generate(model, vocab, generation, prompts)
        samples.extend(generate(model, vocab, replace(generation, seeds=ADDITIONAL), prompts))
        measured = [score_sample(sample, training, corpus) for sample in samples]
        observation = {
            **progress, "metrics": metrics, "evaluation_start_offsets": fixed,
            "reference_sha256": reference_sha, "batch_table_sha256": experiment["batch_table_sha256"],
            "dataset_equivalent_repetitions": progress["training_characters"] / len(texts["train"]),
            "observed_at": observed_at.isoformat(),
            "cultivation_elapsed_days": (observed_at - started).total_seconds() / 86400,
            "session_elapsed_seconds": monotonic() - start,
            "session_cpu_process_seconds": process_time() - cpu_start,
            "sample_metrics": measured, "probes": probe(model, vocab, generation), **memory(),
        }
        parent = cp.publish(root, run_hash, parent, progress, model, optimizer, rng, observation, samples)
        last_saved = progress["step"]
        observations.append({"step": last_saved, "seconds": monotonic() - tick})

    if parent is None:
        save()
    while True:
        reason = stopping()
        if reason:
            break
        if progress["step"] >= steps:
            reason = "max_steps"
            break
        if monotonic() - start >= seconds:
            reason = "max_seconds"
            break
        tick = monotonic()
        step = progress["step"] + 1
        positions = draw(windows["train"], rng, config.batch_size)
        actual_hash = batch_hash(progress["batch_prefix_sha256"], step, positions)
        if table[step - 1] != {"step": step, "batch": positions, "prefix_sha256": actual_hash}:
            raise ValueError(f"Batch order mismatch at step {step}")
        batch = torch.tensor([windows["train"].window(offset, bos=bos) for offset, bos in positions], dtype=torch.long)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite optimization loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, error_if_nonfinite=True)
        optimizer.step()
        progress.update(step=step, batch_prefix_sha256=actual_hash)
        progress["training_characters"] += batch[:, 1:].numel()
        progress["training_seconds"] += monotonic() - tick
        if step in observe:
            save()
    if progress["step"] != last_saved:
        save()
    result = {
        **progress, "reason": reason, "initial_step": initial, "max_steps": steps, "max_seconds": seconds,
        "observation_steps": sorted(observe), "checkpoint_sha256": parent, "observations": observations,
        "session_elapsed_seconds": monotonic() - start, "session_cpu_process_seconds": process_time() - cpu_start,
    }
    cp.atomic_json(root / f"session-{time_ns()}.json", result)
    return result


def verify(base, individual, data):
    experiment = cp.read(base / "experiment.json")
    _, source = phase1_data(data)
    if (experiment["data"] != source or experiment["code_sha256"] != phase1_code()["file_sha256"]
            or digest(base / "batches.json") != experiment["batch_table_sha256"]):
        raise ValueError("Data, code, or common batch table differs")
    root = base / individual
    with cp.lock(root):
        chain = checked_chain(base, root, experiment, cp.read(base / "batches.json"))
        if not chain:
            raise ValueError("No committed checkpoint")
        return chain
