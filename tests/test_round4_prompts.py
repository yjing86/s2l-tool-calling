"""CPU-only checks for packaging, preflight, and the cached-prompt receipt."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_experiment import BASE_REVISION, digest_json, fingerprint
from round4_prompts import verify_cache
import run_round4


class Round4PromptTests(unittest.TestCase):
    def test_missing_archived_receipt_fails_before_training_or_fresh_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp)
            (inputs / "v2").mkdir()
            (inputs / "v3").mkdir()
            (inputs / "train.jsonl").touch()
            (inputs / "v3/test.jsonl").touch()
            reg = {
                "pool_sha256": fingerprint(inputs / "train.jsonl"),
                "test_sha256": {"v3": fingerprint(inputs / "v3/test.jsonl")},
            }
            registration = inputs / "results/followup/round4-registration.json"
            registration.parent.mkdir(parents=True)
            registration.write_text(json.dumps(reg))
            with (
                patch.object(run_round4, "ROOT", inputs),
                patch.object(run_round4, "fit") as fit,
                patch.object(run_round4, "prepare_fresh") as prepare,
            ):
                with self.assertRaisesRegex(FileNotFoundError, "v2/prepare.json"):
                    run_round4.run(SimpleNamespace(inputs=inputs, model=inputs))
                fit.assert_not_called()
                prepare.assert_not_called()

    def test_receipt_and_row_hash_are_both_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            split = folder / "test.jsonl"
            row = {"id": "query", "text": "sample"}
            split.write_text(json.dumps(row) + "\n")
            source = fingerprint(split)
            proto = {
                "source_sha256": {"evaluate_experiment.py": "script"},
                "target_files_sha256": {
                    "tokenizer.json": "tokenizer",
                    "chat_template.jinja": "template",
                },
                "preparation_versions": {"torch": "test"},
                "template_kwargs": {},
            }
            receipt = {
                "source_sha256": source,
                "tokenizer_sha256": "tokenizer",
                "script_sha256": "script",
                "template_sha256": "template",
                "model_revision": BASE_REVISION,
                "prepare_versions": {"torch": "test"},
                "template_kwargs": {},
                "args": {"prepare_only": True, "generate_only": False},
            }
            cache = folder / "prompts.jsonl"
            prompt = {"id": row["id"], "row_sha256": digest_json(row), "prompt_token_ids": [42]}
            for change, message in [
                ({}, None),
                ({"row_sha256": "stale"}, "different request"),
                ({"id": "another"}, "IDs/order differ"),
            ]:
                cache.write_text(json.dumps(dict(prompt, **change)) + "\n")
                sha = fingerprint(cache)
                meta = folder / "prepare.json"
                meta.write_text(json.dumps(dict(receipt, prompts_sha256=sha)))
                if message:
                    with self.assertRaisesRegex(ValueError, message):
                        verify_cache(folder, split, source, proto, expected_prompts=sha)
                else:
                    self.assertEqual(
                        verify_cache(folder, split, source, proto, expected_prompts=sha), sha
                    )
                    meta.write_text(
                        json.dumps(dict(receipt, prompts_sha256=sha, tokenizer_sha256="wrong"))
                    )
                    with self.assertRaisesRegex(ValueError, "Prompt preparation differs"):
                        verify_cache(folder, split, source, proto, expected_prompts=sha)


if __name__ == "__main__":
    unittest.main()
