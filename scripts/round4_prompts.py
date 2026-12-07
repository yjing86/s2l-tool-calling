"""Validate cached Round 4 prompts without loading a model or using a GPU."""

import json
from pathlib import Path

from evaluate_experiment import BASE_REVISION, digest_json, fingerprint, row_reader
from round2_holdout import pinned_versions, require, verify_preparation

ROOT = Path(__file__).resolve().parents[1]
# Byte-for-byte original receipt from the Round 2 holdout prediction archive.
V2_PREPARE_SHA256 = "71574a74410a2822cd770e78227d53ff7d4d7bfb044f32bfe5d0865784ac50fe"


def preparation_protocol(v2_folder, model=None):
    receipt = v2_folder / "prepare.json"
    require(fingerprint(receipt) == V2_PREPARE_SHA256, "Original v2 prepare.json differs")
    original = json.loads(receipt.read_text())
    protocol = json.loads((ROOT / "results/turnstile-single-call.json").read_text())[
        "internal_generation_protocol"
    ]
    files = {
        "tokenizer.json": protocol["tokenizer_sha256"],
        "chat_template.jinja": protocol["template_sha256"],
    }
    if model is not None:
        for name, digest in files.items():
            require(
                fingerprint(model / name) == digest,
                f"Model {name} differs from the archived protocol",
            )
    require(
        fingerprint(ROOT / "scripts/evaluate_experiment.py") == protocol["script_sha256"],
        "Evaluation script differs from the archived protocol",
    )
    return {
        "source_sha256": {"evaluate_experiment.py": protocol["script_sha256"]},
        "target_files_sha256": files,
        "preparation_versions": pinned_versions(original["prepare_versions"]),
        "template_kwargs": original["template_kwargs"],
    }


def verify_cache(folder, split_file, dataset_sha, protocol, *, expected_prompts=None):
    require(fingerprint(split_file) == dataset_sha, f"Dataset differs: {split_file}")
    rows = row_reader(split_file)
    ids = [str(row["id"]) for row in rows]
    require(rows and len(set(ids)) == len(rows), f"Empty or duplicate request IDs: {split_file}")
    digest = verify_preparation(folder, dict(protocol, reserve_sha256=dataset_sha), ids)
    require(
        expected_prompts is None or expected_prompts == digest,
        f"Registered prompts differ: {folder}",
    )
    meta = json.loads((folder / "prepare.json").read_text())
    require(meta["model_revision"] == BASE_REVISION, f"Prompt model revision differs: {folder}")
    # This mirrors the evaluator's row binding and its generation context check.
    for row, prompt in zip(rows, row_reader(folder / "prompts.jsonl"), strict=True):
        require(
            prompt["id"] == row["id"] and prompt["row_sha256"] == digest_json(row),
            f"Prompt bound to a different request: {row['id']}",
        )
        require(
            0 < len(prompt["prompt_token_ids"]) <= 4096 - 512, f"Invalid prompt length: {row['id']}"
        )
    return digest
