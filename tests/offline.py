"""Offline regressions for the real traces, wire decoder and kernel replays."""
from __future__ import annotations

import itertools
import json
from copy import deepcopy
from hashlib import sha256
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from model import audit, issue, validate
from verify import replay

CASES = {
    "baseline": (0, 7, 9, 0),
    "good": (0, 11, 5, 0),
    "bad": (1, 7, 9, 0),
    "alternate": (0, 11, 5, 0),
    "drift": (1, 7, 9, 12),
    "stale": (1, 11, 5, 0),
}


def run(args, status=0, signal=None, stdin=None):
    proc = subprocess.run(args, cwd=ROOT, input=stdin, capture_output=True, timeout=180)
    if proc.returncode != status or (signal and signal not in proc.stderr):
        raise AssertionError((args, status, proc.returncode, proc.stdout[-2000:], proc.stderr[-3000:]))
    return proc.stdout


def command(path, *extra, status=0, signal=None):
    return run([sys.executable, "-S", "scripts/verify.py", str(path), *map(str, extra)], status, signal)


def check(condition):
    if not condition:
        raise AssertionError("failed offline invariant")


def rejected(fn, text):
    try:
        fn()
    except ValueError as exc:
        check(text in str(exc))
    else:
        raise AssertionError("expected input error " + text)


def at(doc, *path):
    for x in path:
        doc = doc[x]
    return doc


def edit(doc, path, value):
    changed = deepcopy(doc)
    at(changed, *path[:-1])[path[-1]] = value
    return changed


def malformed(good):
    for path, value in [
        (["schema"], "hf-paged-v1"),
        (["events", 0, "logits", 0], True),
        (["events", 0, "reference"], [1]),
        (["events", 0, "gate", 0, 0], 65536),
        (["events", 0, "up"], [[7] * 100] * 6),
        (["events", 1, "copies", 0], [1]),
        (["events", 1, "copies", 0, 0], None),
        (["events", 0, "values", 0, 0], 2**40),
        (["events", 0, "tokens"], [1] * 129),
        (["layout", "page"], 0),
        (["layout", "count"], 2**31),
        (["layout", "projectionCols"], 0),
        (["layout", "projectionRows"], 4),
        (["layout", "vocabSize"], 513),
        (["events", 0, "tokens", 0], "0]\n#eval 5"),
        (["releases", 0, "gate", 0], 65536),
        (["releases", 0, "version"], 8),
        (["events", 1, "op"], "IO.println"),
        (["events", 3], {"op": "free", "request": 10, "unknown": True}),
        (["events"], [{"op": "reset"}]),
        (["events"], [good["events"][0]] * 64),
    ]:
        rejected(lambda: validate(edit(good, path, value)), "")
    for raw in [b'{"schema":0, "schema":1}', b'{"x":NaN}', b"true", b"[]", b"{} {}", b'{"x":1e20}']:
        rejected(lambda: replay(raw, None), "")


def semantic(doc, mutations):
    emitted = []
    for path, value, reason, index in mutations:
        bad = edit(doc, ["events", index, *path], value)
        report, src = issue(bad)
        check(not report["accepted"] and report["firstBad"] == index and report["reason"] == reason)
        emitted.append(src)
    return emitted


def forward_controls(good, stale):
    def failure(doc, reason, index):
        report, src = issue(doc)
        check(not report["accepted"] and report["reason"] == reason and report["firstBad"] == index)
        return src

    # Truncating both equally or changing just the axes used to pass replay.
    cut = deepcopy(good)
    for key in ("logits", "reference"):
        cut["events"][7][key] = cut["events"][7][key][:1]
    swapped = deepcopy(good)
    swapped["layout"].update(projectionRows=4, projectionCols=8)
    reshaped = deepcopy(good)
    f = reshaped["events"][7]
    for key in ("gate", "up"):
        words = [x for row in f[key] for x in row]
        f[key] = [words[i:i + 8] for i in range(0, 32, 8)]
    catalog = edit(good, ["releases", 1, "up", 17], 16072)
    # A self-consistent wrong catalog still needs a trainer-side check.
    linked = edit(stale, ["releases", 1, "up", 17], 16072)
    report, source = issue(linked)
    check(report["accepted"])
    return [failure(cut, "vocabulary_length", 7), failure(swapped, "projection_shape", 0),
            failure(reshaped, "projection_shape", 7), failure(catalog, "projection_words", 7),
            source]


def custom_cases():
    # Minimal independent profile, one layer, three two-token blocks.
    cfg = dict(page=2, layers=1, channels=1, first=0, count=3, projectionRows=1,
               projectionCols=2, vocabSize=3)
    doc = dict(schema="hf-paged-v2", layout=cfg, releases=[dict(version=5, gate=[0, 1], up=[1, 2])])
    rows = [[i, -i] for i in range(1, 6)]
    f = dict(op="run", request=44, version=5, adapter=2, past=0, tokens=[2] * 5,
             table=[], reads=[], writes=[], values=rows, fresh=rows,
             logits=[0, 3, 3], reference=[0, 3, 3], gate=[[0, 1]], up=[[1, 2]])
    doc["events"] = [f]
    count = 0
    for ids in itertools.permutations(range(3)):
        f["table"] = [[b, 1] for b in ids]
        slots = [4*b + j for b in ids for j in range(2)][:5]
        f["reads"], f["writes"] = slots, slots.copy()
        check(audit(doc)["accepted"])
        for i in range(5):
            for addr in range(12):
                changed = edit(doc, ["events", 0, "reads", i], addr)
                check(audit(changed)["accepted"] == (addr == slots[i]))
                count += 1
    check(count == 360)
    report, source = issue(doc)
    check(report["accepted"] and report["greedyChanges"] == 0)
    print("Checked six page permutations and 360 alternative read positions")
    return source


def kernel_contrast(source_by_name, controls):
    def body(name, source):
        # The caller passes only new source from the trusted local issuer.
        contents = source.split("import KVCache\n", 1)[1]
        return contents.replace("namespace Replay", "namespace " + name).replace("end Replay", "end " + name)

    code = ["import KVCache"]
    code.extend(body(name.capitalize(), src) for name, src in source_by_name.items())
    code.append((ROOT / "tests/observations.lean.in").read_text(encoding="utf-8"))
    result = run(["lake", "env", "lean", "--trust=0", "-DwarningAsError=true", "-s64000", "--stdin"],
                 stdin="\n".join(code).encode("utf-8")).decode()
    check("sorryAx" not in result and "ofReduceBool" not in result)
    print(result, end="")
    # Keep peak elaborator memory bounded on developer laptops.
    for start in range(0, len(controls), 5):
        code = ["import KVCache"]
        code.extend(body(f"Control{i}", src) for i, src in enumerate(controls[start:start + 5]))
        run(["lake", "env", "lean", "--trust=0", "-DwarningAsError=true", "-s64000", "--stdin"],
            stdin="\n".join(code).encode("utf-8"))


def verify_examples(temp):
    docs, proofs = {}, {}
    for name, (status, writes, reused, changes) in CASES.items():
        path = ROOT / f"examples/{name}.json"
        docs[name] = json.loads(path.read_bytes())
        cert = temp / f"{name}.lean"
        raw = command(path, "--write", cert, status=status)
        check(command(path, "--verify", cert, status=status) == raw)
        report = json.loads(raw)
        check(report["verified"] and report["accepted"] == (status == 0))
        check([report[k] for k in ("writes", "reused", "logitChanges")] == [writes, reused, changes])
        check((report["reads"], report["logits"], report["greedyChanges"]) == (16, 36, 0))
        if name == "stale":
            check(report["firstBad"] == 7 and report["reason"] == "projection_words")
            check(report["detail"] == dict(request=12, version=8, projection="up", row=4,
                                           col=1, installed=15944, observed=16072))
        elif status:
            check(report["firstBad"] == 6 and report["reason"] == "version_reuse")
            check(report["detail"] == dict(request=12, logical=0, block=7, born=1, stored=7, requested=8))
        fresh = issue(docs[name])[1]
        check(cert.read_bytes() == (f"-- input-sha256 {sha256(path.read_bytes()).hexdigest()}\n" + fresh).encode())
        proofs[name] = fresh
    print("Issued and verified all six captured runs")

    good = ROOT / "examples/good.json"
    original = temp / "good.lean"
    command(good, "--write", original, status=2)
    command(good, "--verify", temp / "bad.lean", status=2, signal=b"certificate mismatch")
    changed = temp / "edited.lean"
    changed.write_bytes(original.read_bytes() + b"\n#check badNameNeverExecuted\n")
    command(good, "--verify", changed, status=2, signal=b"certificate mismatch")
    changed.write_bytes(original.read_bytes().split(b"\n", 1)[0] + b"\n" + proofs["alternate"].encode())
    command(good, "--verify", changed, status=2, signal=b"certificate mismatch")
    other = temp / "same.json"
    other.write_text(json.dumps(docs["good"], sort_keys=True))
    command(other, "--verify", original, status=2, signal=b"certificate mismatch")
    command(other, "--write", temp / "same.lean")
    check((temp / "same.lean").read_bytes().split(b"\n", 1)[1] == proofs["good"].encode())
    other.write_bytes(b'{"schema":"wrong",' + good.read_bytes()[1:])
    command(other, status=2, signal=b"duplicate JSON key")
    return docs, proofs


def main():
    with TemporaryDirectory() as temp:
        docs, proofs = verify_examples(Path(temp))
        base = docs["baseline"]
        good = docs["good"]
        malformed(good)
        controls = semantic(base, [
            (["table", 0, 0], 1, "reserved_or_outside", 0),
            (["table", 0, 0], 6, "duplicate_block", 0),
            (["table", 0, 1], 2, "wrong_allocation", 0),
            (["writes", 0], 113, "write_index", 0),
            (["fresh", 2, 3], -1, "fresh_payload", 0),
            (["copies", 0, 0], 7, "fork_copy", 1),
            (["table", 1, 0], 6, "occupied_block", 1),
            (["reads", 4], 96, "read_index", 2),
            (["tokens", 2], 9, "continuation", 2),
            (["request"], 99, "unknown_request", 3),
            (["adapter"], 1, "adapter_reuse", 5),
            (["table", 0, 1], 3, "stale_lease", 5),
            (["tokens", 1], 6, "causal_prefix", 5),
            (["values", 1, 0], 4, "page_payload", 5),
            (["reference", 4], 0, "reference_logits", 5),
        ])
        controls.extend(semantic(good, [
            (["version"], 7, "invalid_load", 6),
            (["version"], 7, "unpublished_version", 7),
            (["tokens", 4], 12, "token_range", 7),
            (["gate", 4], [1, 2, 3], "projection_shape", 7),
            (["gate", 4, 1], 15888, "projection_words", 7),
        ]))
        controls.extend(forward_controls(good, docs["stale"]))
        controls.append(custom_cases())
        kernel_contrast(proofs, controls)
        print(f"Kernel replayed {len(controls)-1} mutations and a separate layout")


if __name__ == "__main__":
    main()
