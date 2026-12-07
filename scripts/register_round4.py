"""Stage Round 4 inputs and write the registration before any GPU work.

    python3 scripts/register_round4.py
Writes local/followup/round4/inputs/ and results/followup/round4-registration.json.
"""
import hashlib
import json
from pathlib import Path
import shutil

from round4_prompts import preparation_protocol, verify_cache

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "local"
R3 = L / "followup/round3/stage/inputs"
SEL = L / "followup/round4/selection"
OUT = L / "followup/round4/inputs"
TOKENS = 3005228


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def legacy_paths():
    archive = L / "runpod/repo/local"
    panel = json.loads((archive / "followup/round2/holdout-evaluation/freeze.json").read_text())["panel"]
    found = {x["id"]: archive / x["relative_adapter"] for x in panel
             if x["id"] in {f"s{s}-{m}" for s in range(42, 47) for m in "ABC"} | {"full-s42-step125"}}
    found["s42-full25"] = found.pop("full-s42-step125")
    r3 = json.loads((L / "followup/round3/output/freeze.json").read_text())
    for s in range(43, 47):
        rec = r3[f"s{s}-full25"]
        found[f"s{s}-full25"] = L / "followup/round3/output" / Path(rec["adapter"]).relative_to("/workspace/r3-nov26/output")
        assert sha(found[f"s{s}-full25"] / "adapter_model.safetensors") == rec["weights_sha256"]
    return found


def main():
    protocol = preparation_protocol(R3)
    archive = json.loads((R3 / "holdout-provenance.json").read_text())
    verify_cache(R3, R3 / "test.jsonl", archive["reserve_sha256"], protocol,
                 expected_prompts=archive["prompts_sha256"])
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "v2").mkdir(parents=True)
    (OUT / "v3").mkdir()
    for name in ("train.jsonl", "reference-run.json"):
        shutil.copy2(R3 / name, OUT / name)
    for name in ("test.jsonl", "prompts.jsonl", "prepare.json"):
        shutil.copy2(R3 / name, OUT / "v2" / name)
    shutil.copy2(L / "followup/holdout-v3/test.jsonl", OUT / "v3/test.jsonl")
    shutil.copy2(L / "runpod/repo/local/runs/target-smoke/args.json", OUT / "args.json")
    shutil.copytree(SEL, OUT / "selection")
    legacy = {"base": None}
    for tag, path in sorted(legacy_paths().items()):
        dst = OUT / "legacy" / tag
        dst.mkdir(parents=True)
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copy2(path / f, dst / f)
        legacy[tag] = sha(dst / "adapter_model.safetensors")
    assert len(legacy) == 21
    summary = json.loads((SEL / "summary.json").read_text())
    reg = {
        "registered_before": "any Round 4 training or generation",
        "pool_sha256": sha(OUT / "train.jsonl"),
        "target_input_tokens": TOKENS,
        "test_sha256": {"v2": sha(OUT / "v2/test.jsonl"), "v3": sha(OUT / "v3/test.jsonl")},
        "v2_prompts_sha256": sha(OUT / "v2/prompts.jsonl"),
        "test_sets": {"v2": "1,500 reserved requests, opened in Rounds 2 and 3 for other models",
                      "v3": "576 remaining eligible request groups, never used by any split or model"},
        "filter": summary["filter"] | {"rule": "drop the 10% of candidates with the highest whole-answer proxy loss at step 250; no labels"},
        "subsets": summary["subsets"],
        "legacy_adapters": legacy,
        "training": "Unchanged from Rounds 2-3: Qwen3.5-2B LoRA r16, constant LR 1e-4 after 5 warmup steps, effective batch 16; checkpoint at the first step crossing the token budget",
        "arms": {"Af": "random after the filter, seeds 42-46", "Cf": "field-separated S2L after the filter, seeds 42-46",
                 "N0/N12/H12": "noise dose, seeds 42-44, run only if budget allows: 1,000 clean random; 120 replaced by noisy references; the same 120 replaced by clean hard examples"},
        "endpoint": "Exact-call accuracy on the 2,076 requests of v2 and v3 combined; v3 alone reported separately",
        "primary": {"contrast": "Cf - A", "test": "two-sided paired t test over seeds 42-46, df 4, alpha 0.05",
                    "equivalence": "TOST with margin +/-1 point at alpha 0.05, reported alongside"},
        "secondary": ["Cf - C", "Af - A", "Cf - Af", "Full25 - A on v3",
                      "share of predicted string argument values that appear verbatim in the request",
                      "accuracy on test requests whose reference is not noisy under the audit rule",
                      "dose: N12 - N0, H12 - N0, N12 - H12 (descriptive, 3 seeds)"],
        "uncertainty": "Per-seed differences, 95% seed t intervals, and fixed-model request-group bootstrap intervals (10,000 draws, seed 260205)",
        "interpretation": {"Cf > A": "the loss filter turns trajectory selection into a gain on this data",
                           "Af ~ Cf, both > A": "the gain comes from filtering, not from trajectory clustering",
                           "Cf <= A and copy share unchanged": "the noise explanation is wrong or incomplete",
                           "N12 < N0 and H12 >= N0": "fabricated references, not difficulty, lower accuracy"},
        "limits": "Five seeds detect roughly a two-point difference; v2 has been opened before; noise rule is narrow",
    }
    path = ROOT / "results/followup/round4-registration.json"
    encoded = (json.dumps(reg, indent=2) + "\n").encode()
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError("Rebuilt inputs differ from the published Round 4 registration")
    else:
        path.write_bytes(encoded)
    print(path, sha(path))


if __name__ == "__main__":
    main()
