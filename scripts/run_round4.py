"""Round 4 on one GPU Pod: loss-filtered selection and a noise-dose test.

Stages run in this order so the primary contrast finishes first:
  1. prepare prompts for the 576 fresh requests (training environment)
  2. fit Af and Cf for seeds 42-46
  3. freeze, then generate on both test sets for the new adapters, and on the
     fresh set for the base model and the archived A/B/C/full-pool adapters
  4. with --dose: fit N0, N12, H12 for seeds 42-44, freeze, generate
Every subset, adapter and test file is checked against the registration first.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from round2_holdout import task_args
from round4_prompts import preparation_protocol, verify_cache
from verify_tool_call_loss import swift_row

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = [(s, m) for s in range(42, 47) for m in ("Af", "Cf")]
DOSE = [(s, m) for s in range(42, 45) for m in ("N0", "N12", "H12")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def write(p, v):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, indent=2) + "\n")
    tmp.replace(p)


def log(msg):
    print(msg, flush=True)


def prepare_fresh(a, reg, protocol):
    final = a.out / "prompts-v3"
    if final.exists():
        verify_cache(final, a.inputs / "v3/test.jsonl", reg["test_sha256"]["v3"], protocol)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="prompts-v3-", dir=a.out / "attempts"))
        cmd = task_args(a.inputs / "v3/test.jsonl", a.model, tmp, template_args=a.inputs / "args.json")
        with (tmp / "console.log").open("w") as f:
            subprocess.run([str(a.train_python), *cmd], stdout=f, stderr=subprocess.STDOUT, check=True)
        verify_cache(tmp, a.inputs / "v3/test.jsonl", reg["test_sha256"]["v3"], protocol)
        tmp.rename(final)
    log("Verified prompts v3")
    return final / "prompts.jsonl"


def fit(a, seed, method, reg):
    tag = f"s{seed}-{method}"
    data = a.inputs / "selection" / str(seed) / f"{method}.jsonl"
    assert sha(data) == reg["subsets"][tag]["sha256"], tag
    final = a.out / "training" / tag
    final.parent.mkdir(exist_ok=True)
    if not final.exists():
        out = Path(tempfile.mkdtemp(prefix=tag + "-", dir=a.out / "attempts"))
        items = rows(data)
        with (out / "train.swift.jsonl").open("w") as f:
            for row in items:
                print(json.dumps(swift_row(row), ensure_ascii=False), file=f)
        ref = json.loads((a.inputs / "reference-run.json").read_text())
        cmd = ref["command"].copy()
        cmd[0] = str(a.train_python.parent / "swift")
        changes = {"--model": a.model, "--dataset": out / "train.swift.jsonl", "--output_dir": out,
                   "--seed": seed, "--data_seed": seed,
                   "--external_plugins": Path(__file__).with_name("experiment_callback.py").resolve(),
                   "--callbacks": "tool_experiment"}
        for flag, v in changes.items():
            cmd[cmd.index(flag) + 1] = str(v)
        pool = a.inputs / "train.jsonl"
        meta = dict(ref, command=cmd, stage="target", model=str(a.model), seed=seed,
                    ids=[str(x["id"]) for x in items], pool=str(pool), pool_sha256=sha(pool),
                    data_sha256=sha(data), planned_steps_one_epoch=(len(items) + 15) // 16, save_steps=[])
        write(out / "run.json", meta)
        env = dict(os.environ, TOOL_TRAIN_MANIFEST=str(out / "run.json"),
                   PATH=str(a.train_python.parent) + ":" + os.environ["PATH"],
                   PYTHONPATH=str(Path(__file__).resolve().parent) + ":" + os.environ.get("PYTHONPATH", ""))
        with (out / "console.log").open("w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
        if not (out / "completed.json").is_file():
            raise RuntimeError(f"Missing completion receipt for {tag}")
        out.rename(final)
    done = json.loads((final / "completed.json").read_text())
    steps = rows(final / "steps.jsonl")
    first = next(x for x in steps if x["input_tokens"] >= reg["target_input_tokens"])
    assert done["final_step"] == first["step"]
    path = final / f"checkpoint-{first['step']}"
    assert done["adapter_sha256"][str(first["step"])] == sha(path / "adapter_model.safetensors")
    log(f"Verified fit {tag}")
    return {"adapter": str(path), "weights_sha256": sha(path / "adapter_model.safetensors"),
            "step": first["step"], "input_tokens": first["input_tokens"], "examples": first["examples"]}


def generate(a, tag, adapter, split, data, prompts, n):
    final = a.out / "predictions" / split / tag
    if not final.exists():
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f"{tag}-{split}-", dir=a.out / "attempts"))
        cmd = task_args(data, a.model, tmp, prompts=prompts, adapter=Path(adapter) if adapter else None)
        with (tmp / "console.log").open("w") as f:
            subprocess.run([str(a.eval_python), *cmd], stdout=f, stderr=subprocess.STDOUT, check=True)
        assert json.loads((tmp / "metrics.json").read_text())["count"] == n
        tmp.rename(final)
    assert len(rows(final / "predictions.jsonl")) == n
    log(f"Verified generation {split} {tag}")


def freeze(a, name, panel):
    p = a.out / f"freeze-{name}.json"
    if p.exists():
        assert json.loads(p.read_text()) == panel
    else:
        write(p, panel)
    log(f"Frozen {name}: {sha(p)}")


def primary_generation_order():
    # Finish the preregistered five-seed Cf-A contrast before the secondary
    # comparisons. Historical A (and B, C and full25) already have v2 predictions.
    schedule = []
    for method in ("Cf", "A", "Af", "B", "C", "full25"):
        for seed in range(42, 47):
            for split in (("v3", "v2") if method in ("Cf", "Af") else ("v3",)):
                schedule.append((f"s{seed}-{method}", split))
    return [*schedule, ("base", "v3")]


def run(a):
    reg = json.loads((ROOT / "results/followup/round4-registration.json").read_text())
    assert sha(a.inputs / "train.jsonl") == reg["pool_sha256"]
    assert sha(a.inputs / "v3/test.jsonl") == reg["test_sha256"]["v3"]
    protocol = preparation_protocol(a.inputs / "v2", a.model)
    verify_cache(a.inputs / "v2", a.inputs / "v2/test.jsonl", reg["test_sha256"]["v2"],
                 protocol, expected_prompts=reg["v2_prompts_sha256"])
    log("Verified archived prompts v2")
    for d in ("attempts", "training", "predictions"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    legacy = {}
    for tag, want in reg["legacy_adapters"].items():
        if tag == "base":
            legacy[tag] = None
            continue
        d = a.inputs / "legacy" / tag
        assert sha(d / "adapter_model.safetensors") == want, tag
        legacy[tag] = str(d)
    v3p = prepare_fresh(a, reg, protocol)
    sets = {"v2": (a.inputs / "v2/test.jsonl", a.inputs / "v2/prompts.jsonl", 1500),
            "v3": (a.inputs / "v3/test.jsonl", v3p, 576)}
    panel = {f"s{s}-{m}": fit(a, s, m, reg) for s, m in PRIMARY}
    freeze(a, "primary", panel)
    if a.train_only:
        return
    adapters = {**legacy, **{tag: rec["adapter"] for tag, rec in panel.items()}}
    for tag, split in primary_generation_order():
        generate(a, tag, adapters[tag], split, *sets[split])
    if not a.dose:
        return
    dose = {f"s{s}-{m}": fit(a, s, m, reg) for s, m in DOSE}
    freeze(a, "dose", dose)
    for tag, rec in dose.items():
        for split in ("v3", "v2"):
            generate(a, tag, rec["adapter"], split, *sets[split])
    log("Round 4 complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "out", "model", "train-python", "eval-python"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--dose", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a)
