"""Reserve the 576 eligible Turnstile groups that no split or test set has used.

Reruns the holdout-v2 reservation with no cap. The first 1,500 rows must equal
holdout-v2 byte for byte; the remaining rows in the same hash order form the
round 4 fresh test set. No model or prediction is read.

    local/followup/cpu-env/bin/python scripts/reserve_round4_test.py
"""
import hashlib
import json
from pathlib import Path
import tempfile

import reserve_followup_test as r

ROOT = Path(__file__).resolve().parents[1]


def main():
    v2 = ROOT / "local/followup/holdout-v2"
    out = ROOT / "local/followup/holdout-v3"
    r.CAP = 10**6
    with tempfile.TemporaryDirectory() as tmp:
        m = r.reserve(ROOT / "local/data/turnstile", ROOT / "local/prepared", Path(tmp) / "all")
        rows = (Path(tmp) / "all/test.jsonl").read_text().splitlines(keepends=True)
    old = (v2 / "test.jsonl").read_text().splitlines(keepends=True)
    assert rows[: len(old)] == old, "First rows differ from holdout-v2"
    fresh = rows[len(old):]
    assert len(fresh) == m["selected_groups"] - len(old) == 576
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.jsonl").write_text("".join(fresh))
    digest = hashlib.sha256((out / "test.jsonl").read_bytes()).hexdigest()
    groups = {json.loads(x)["group_id"] for x in fresh}
    old_groups = {json.loads(x)["group_id"] for x in old}
    manifest = {"purpose": "Round 4 fresh test: every remaining eligible Turnstile single-call group.",
                "source": "holdout-v2 reservation rerun without a cap; rows after the first 1,500",
                "rows": len(fresh), "distinct_groups": len(groups), "overlap_holdout_v2_groups": len(groups & old_groups),
                "test_sha256": digest}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
