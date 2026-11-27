"""Local Phase 0B checkpoint storage and verification."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from safetensors.torch import load_file, save_file
import torch

from .data import digest


CONTENTS = {
    "model.safetensors", "training.safetensors", "training.json",
    "observation.json", "samples.json",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    fd, filename = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    os.close(fd)
    temporary = Path(filename)
    try:
        write(temporary, value)
        sync(temporary)
        temporary.replace(path)
        sync(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def lock(root):
    with (root / ".lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Run is already open: {root}") from error
        yield


def verified_chain(root, run_sha):
    snapshots = []
    parent = None
    previous_step = -1
    for path in sorted(root.glob("step-*"), key=lambda name: name.name):
        match = re.fullmatch(r"step-(\d{6,})", path.name)
        if not match or not path.is_dir():
            raise ValueError(f"Unexpected checkpoint path: {path}")
        snapshots.append((int(match[1]), path))
    chain = []
    reference_sha = digest(root / "overlap_reference.json") if snapshots else None
    for step, path in sorted(snapshots):
        manifest_path = path / "checkpoint.json"
        metadata = read(manifest_path)
        if (metadata["schema"] != 1 or metadata["step"] != step
                or path.name != f"step-{step:06d}" or step <= previous_step
                or (not chain and step != 0)
                or metadata["parent_sha256"] != parent or metadata["run_sha256"] != run_sha):
            raise ValueError(f"Checkpoint lineage mismatch: {path}")
        if set(metadata["files"]) != CONTENTS:
            raise ValueError(f"Checkpoint file list mismatch: {path}")
        for name, expected in sorted(metadata["files"].items()):
            file = path / name
            if not file.is_file() or digest(file) != expected:
                raise ValueError(f"Checkpoint hash mismatch: {file}")
        observation = read(path / "observation.json")
        if (reference_sha != observation["reference_sha256"]
                or any(observation[key] != metadata[key] for key in ("step", "training_characters", "training_seconds"))):
            raise ValueError(f"Checkpoint observation mismatch: {path}")
        parent = digest(manifest_path)
        previous_step = step
        chain.append((path, metadata, parent))
    return chain


def store_training(path, optimizer, rng):
    state = optimizer.state_dict()
    tensors = {"torch_rng": torch.get_rng_state()}
    scalars = {}
    for index, values in state["state"].items():
        scalars[index] = {}
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                tensors[f"adamw.{index}.{name}"] = value
            else:
                scalars[index][name] = value
    save_file(tensors, path / "training.safetensors")
    write(path / "training.json", {
        "optimizer_scalars": scalars, "param_groups": state["param_groups"],
        "python_random": rng.getstate(),
    })


def restore(path, model, optimizer, rng):
    model.load_state_dict(load_file(path / "model.safetensors", device="cpu"))
    metadata = read(path / "training.json")
    tensors = load_file(path / "training.safetensors", device="cpu")
    torch_rng = tensors.pop("torch_rng")
    states = {int(index): values for index, values in metadata["optimizer_scalars"].items()}
    for key, value in tensors.items():
        _, index, name = key.split(".", 2)
        states.setdefault(int(index), {})[name] = value
    optimizer.load_state_dict({"state": states, "param_groups": metadata["param_groups"]})
    version, values, gauss = metadata["python_random"]
    rng.setstate((version, tuple(values), gauss))
    torch.set_rng_state(torch_rng)


def publish(root, run_sha, parent, progress, model, optimizer, rng, observation, samples):
    destination = root / f"step-{progress['step']:06d}"
    if destination.exists():
        raise FileExistsError(destination)
    staging = Path(tempfile.mkdtemp(prefix=".pending-", dir=root))
    try:
        save_file(model.state_dict(), staging / "model.safetensors")
        store_training(staging, optimizer, rng)
        write(staging / "observation.json", observation)
        write(staging / "samples.json", samples)
        metadata = {
            "schema": 1, "run_sha256": run_sha, "parent_sha256": parent, **progress,
            "files": {name: digest(staging / name) for name in sorted(CONTENTS)},
        }
        write(staging / "checkpoint.json", metadata)
        for file in staging.iterdir():
            sync(file)
        sync(staging)
        staging.rename(destination)
        sync(root)
        return digest(destination / "checkpoint.json")
    finally:
        if staging.exists():
            shutil.rmtree(staging)
