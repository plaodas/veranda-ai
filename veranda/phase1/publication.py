"""Read-only verification of checkpoint records published without weight files."""

from .. import checkpoint as cp
from ..data import digest
from .training import INITIAL_HASH


def verify_archive(root):
    run_path = root / "run.json"
    run_hash = digest(run_path)
    run = cp.read(run_path)
    reference_sha = digest(root / "overlap_reference.json")
    phase1_sha = run.get("phase1_definition_sha256")
    if phase1_sha is not None:
        definition = root.parent / "experiment.json"
        table = root.parent / "batches.json"
        if digest(definition) != phase1_sha:
            raise ValueError("Archived common definition differs")
        table_sha = run["batch_table_sha256"]
        if table_sha != cp.read(definition)["batch_table_sha256"] or digest(table) != table_sha:
            raise ValueError("Archived batch table differs")
        batches = cp.read(table)
    chain, parent = [], None
    for folder in sorted(root.glob("step-*"), key=lambda p: int(p.name.removeprefix("step-"))):
        checkpoint = folder / "checkpoint.json"
        metadata = cp.read(checkpoint)
        step = metadata["step"]
        if (metadata["schema"] != 1 or folder.name != f"step-{step:06d}"
                or (chain and step <= chain[-1]["step"]) or (not chain and step != 0)
                or metadata["run_sha256"] != run_hash or metadata["parent_sha256"] != parent
                or set(metadata["files"]) != cp.CONTENTS):
            raise ValueError(f"Archived checkpoint lineage mismatch: {folder}")
        for name in ("observation.json", "samples.json"):
            if digest(folder / name) != metadata["files"][name]:
                raise ValueError(f"Archived file hash mismatch: {folder / name}")
        observation = cp.read(folder / "observation.json")
        if (observation["reference_sha256"] != reference_sha
                or any(observation[key] != metadata[key] for key in ("step", "training_seconds", "training_characters"))):
            raise ValueError(f"Archived observation mismatch: {folder}")
        if phase1_sha is not None:
            if not 0 <= step <= len(batches):
                raise ValueError(f"Archived step outside the batch table: {folder}")
            prefix = batches[step - 1]["prefix_sha256"] if step else INITIAL_HASH
            if (observation["batch_table_sha256"] != table_sha
                    or any(item["batch_prefix_sha256"] != prefix for item in (metadata, observation))):
                raise ValueError(f"Archived batch provenance mismatch: {folder}")
        parent = digest(checkpoint)
        chain.append(metadata)
    if not chain:
        raise ValueError("No published checkpoint records")
    return chain
