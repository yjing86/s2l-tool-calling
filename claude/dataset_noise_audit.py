"""Where do reference argument values that are not in the user's request come from?

Scope: all single-call rows the project prepared (train + dev + test + pilot +
debug), joined back to the raw Turnstile row (id = line index, checked by
SHA-256) so the generator's THINKING text and the API definitions are visible.

Each top-level string value of the reference call that does not appear verbatim
(case-insensitive) in the user turn is put into exactly one category, checked
in this order:
  enum            value is one of the schema's enum options
  default         value equals the schema default
  date_ok         ISO date/datetime consistent with the system date (same year,
                  or a year the user wrote)
  date_bad_year   ISO date whose year is neither the system year nor written by the user
  identifier      key looks like an identifier/credential (id, token, key, code,
                  number, account, email, phone, password, url) - nothing in the
                  request supports the value
  rephrased       every word of the value occurs in the request (reordered/normalised)
  partial         some words of the value occur in the request
  invented        no word of the value occurs in the request
Also: whether the key is schema-required, and whether the generator's THINKING
admits an assumption ("assum", "default", "not provided", "not specified",
"placeholder", "example", "hypothetical").

Run from the repository root: python3 claude/dataset_noise_audit.py
"""
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "local/data/turnstile/data.jsonl"
PREP = ROOT / "local/prepared"
ID_KEY = re.compile(r"(^|_)(id|ids|token|key|code|number|num|account|email|phone|password|url|uuid|sku|isbn)$")
DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
ADMIT = re.compile(r"assum|default|not provided|not specified|placeholder|for example|hypothetical|didn't (provide|specify)|did not (provide|specify)", re.I)
WORD = re.compile(r"[a-z0-9]+")

raw_lines = RAW.read_bytes().split(b"\n")
audit = {r["id"]: r for r in map(json.loads, (PREP / "rows.audit.jsonl").open())}
rows = []
for split in ("train", "dev", "test", "pilot"):
    for line in (PREP / f"{split}.jsonl").open():
        r = json.loads(line)
        r["_split"] = split
        rows.append(r)


def raw_row(i):
    line = raw_lines[int(i)]
    assert hashlib.sha256(line).hexdigest() == audit[i]["source_row_sha256"], i
    return json.loads(line)


def gold(r):
    return [m for m in r["messages"] if m["role"] == "assistant"][-1]["tool_calls"][0]["function"]


cats = Counter()
cats_by_split = defaultdict(Counter)
required_by_cat = defaultdict(Counter)
admit_by_cat = defaultdict(Counter)
keys_by_cat = defaultdict(Counter)
examples = defaultdict(list)
rows_with = Counter()
n_values = 0
year_gap = Counter()
for r in rows:
    raw = raw_row(r["id"])
    thinking = " ".join(next(iter(x.values())) for x in raw["interaction"] if "THINKING" in x)
    system = " ".join(m["content"] for m in r["messages"] if m["role"] == "system")
    sys_year = re.search(r"(\d{4})/\d{2}/\d{2}", system)
    sys_year = sys_year.group(1) if sys_year else None
    user = " ".join(m["content"] for m in r["messages"] if m["role"] == "user")
    ul = user.lower()
    g = gold(r)
    schema = next(t["function"]["parameters"] for t in r["tools"] if t["function"]["name"] == g["name"])
    props, required = schema.get("properties", {}), set(schema.get("required", []))
    flagged = set()
    for k, v in g["arguments"].items():
        if not isinstance(v, str) or not v.strip():
            continue
        n_values += 1
        if v.lower() in ul:
            continue
        p = props.get(k, {})
        d = DATE.match(v)
        words = WORD.findall(v.lower())
        if "enum" in p and v in p["enum"]:
            c = "enum"
        elif "default" in p and v == p["default"]:
            c = "default"
        elif d:
            c = "date_ok" if d.group(1) == sys_year or d.group(1) in user else "date_bad_year"
            if c == "date_bad_year" and sys_year:
                year_gap[int(d.group(1)) - int(sys_year)] += 1
        elif ID_KEY.search(k.lower()):
            c = "identifier"
        elif words and all(w in ul for w in words):
            c = "rephrased"
        elif words and any(w in ul for w in words):
            c = "partial"
        else:
            c = "invented"
        cats[c] += 1
        cats_by_split[r["_split"]][c] += 1
        required_by_cat[c]["required" if k in required else "optional"] += 1
        admit_by_cat[c]["admits" if ADMIT.search(thinking) else "silent"] += 1
        keys_by_cat[c][k] += 1
        flagged.add(c)
        if len(examples[c]) < 400:
            examples[c].append(dict(id=r["id"], key=k, value=v, system=system, user=user[:300],
                                    thinking=thinking[:400], required=k in required))
    for c in flagged:
        rows_with[c] += 1
    rows_with["any_value_absent_from_request"] += bool(flagged)
    rows_with["any_likely_noise(date_bad_year|identifier|invented)"] += bool(flagged & {"date_bad_year", "identifier", "invented"})

print(f"rows: {len(rows)}  string values: {n_values}")
print("\nValues absent from the request, by category (share of all string values):")
for c, n in cats.most_common():
    req = required_by_cat[c]
    adm = admit_by_cat[c]
    print(f"  {c:14} {n:5}  {100 * n / n_values:5.1f}%   required {req['required']:4} / optional {req['optional']:4}"
          f"   THINKING admits assumption in {100 * adm['admits'] / n:4.1f}% of rows")
    print(f"                 top keys: {keys_by_cat[c].most_common(6)}")
print("\nRows containing at least one such value (share of rows):")
for c, n in rows_with.most_common():
    print(f"  {c:52} {n:5}  {100 * n / len(rows):5.1f}%")
print("\nYear offset of bad-year dates relative to the system date:", sorted(year_gap.items()))
print("\nPer split (likely noise categories):")
for s, cc in cats_by_split.items():
    tot = sum(1 for r in rows if r["_split"] == s)
    print(f"  {s:6} rows {tot:5}  date_bad_year {cc['date_bad_year']:4}  identifier {cc['identifier']:4}  invented {cc['invented']:4}")

random.seed(5)
sample = {c: random.sample(v, min(6, len(v))) for c, v in examples.items()}
Path(__file__).with_name("dataset_noise_examples.json").write_text(json.dumps(sample, indent=1, ensure_ascii=False))
Path(__file__).with_name("dataset_noise_audit.json").write_text(json.dumps(
    {"rows": len(rows), "string_values": n_values, "categories": cats, "rows_with": rows_with,
     "required_by_category": required_by_cat, "year_offsets": year_gap}, indent=1, default=dict))
