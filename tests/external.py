"""Offline regression tests for independent physical evidence and model readbacks."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from offline import ROOT, run, check, edit, rejected
import binding_model as binding
import pool_model as pool

EXTERNAL = ROOT / "examples/external"
DEPLOYMENT = ROOT / "examples/deployment"


def command(*args, status=0, signal=None):
    out = run([sys.executable, "-S", "scripts/verify_external.py", *map(str, args)], status, signal)
    if status != 2:
        report = json.loads(out)
        check(report["verified"] and report["accepted"] == (status == 0))
        return report


def data(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def term(name, source):
    text = source.split("import KVCache\n", 1)[1]
    return text.replace("namespace Replay", "namespace " + name).replace("end Replay", "end " + name)


def kernel(parts, labels=False):
    code = "\n".join(["import KVCache", *parts])
    result = run(["lake", "env", "lean", "--trust=0", "-DwarningAsError=true", "-s64000", "--stdin"],
                 stdin=code.encode()).decode()
    check("sorryAx" not in result and "ofReduceBool" not in result)
    if labels:
        print(result, end="")


def contrast():
    proofs = []
    for case, title in [("good", "Good"), ("alias", "Alias"), ("aba", "ABA")]:
        path = EXTERNAL / case
        proofs.append(term(title, pool.issue(data(path, "audit"), data(path, "cache"))[1]))
    for case, title in [("good", "Healthy"), ("drift", "Changed")]:
        path = DEPLOYMENT / case
        audit = data(path, "audit")
        proofs.append(term(title, binding.bind(audit, data(path, "bindings"), *pool.issue(audit))[1]))
    proofs.append((ROOT / "tests/physical.lean.in").read_text(encoding="utf-8"))
    kernel(proofs, labels=True)


def cli(root):
    pairs = {
        "good": (0, None, None, None),
        "evict": (0, None, None, None),
        "pending": (0, None, None, None),
        "bad": (1, 6, "version_reuse", "version_reuse"),
        "stale": (1, None, None, "projection_words"),
        "alias": (1, 2, "physical_reads", None),
        "aba": (1, 8, "dispatch_generation", None),
    }
    for case, (status, at, physical, scheduler) in pairs.items():
        path = EXTERNAL / case
        proof = root / f"{case}.lean"
        args = [path / "cache.json", path / "audit.json"]
        report = command(*args, "--write", proof, status=status)
        check(report["linked"] and report["physical"]["firstBad"] == at)
        check(report["cache"]["reason"] == scheduler and report["physical"]["reason"] == physical)
        check(report["cache"]["logitChanges"] == report["cache"]["greedyChanges"] == 0)
        check(report["cache"]["logits"] == (36 if case == "pending" else 48))
        check(report["stats"]["physicalReads"] == (64 if case == "pending" else 84))
        if case in ("aba", "bad", "alias"):
            check("theorem directViolation" in proof.read_text())
        if case in ("good", "alias"):
            check(report == command(*args, "--verify", proof, status=status))
    good = EXTERNAL / "good"
    for case in ("alias", "aba"):
        check((good / "cache.json").read_bytes() == (EXTERNAL / case / "cache.json").read_bytes())
    report = command(good / "cache.json", EXTERNAL / "evict/audit.json", status=1)
    check(not report["linked"] and report["cache"]["accepted"] and report["physical"]["accepted"])
    raw = good / "audit.json"
    one = command("--physical", raw)
    check(one["stats"] == dict(grants=6, returns=5, acquisitions=2, lookups=3, prefixPages=1,
                               copyPairs=1, physicalReads=84, physicalWrites=48))
    command(raw, status=2)
    command("--physical", good / "cache.json", raw, status=2)
    command(good / "cache.json", raw, "--bindings", good / "bindings.json", status=2)
    command(good / "cache.json", raw, "--verify", root / "alias.lean", status=2, signal=b"input changed")
    command(good / "cache.json", raw, "--write", root / "good.lean", status=2)
    changed = root / "changed.lean"
    changed.write_bytes((root / "good.lean").read_bytes() + b"\n#check neverExecuted\n")
    command(good / "cache.json", raw, "--verify", changed, status=2, signal=b"proof changed")
    suspect = root / "bad.json"
    suspect.write_bytes(b'{"schema":0,' + raw.read_bytes()[1:])
    command("--physical", suspect, status=2, signal=b"duplicate JSON key")
    suspect.write_bytes(raw.read_bytes() + b" ")
    command(good / "cache.json", suspect, "--verify", root / "good.lean", status=2, signal=b"input changed")
    for case in ("good", "bad", "drift", "large"):
        d = DEPLOYMENT / case
        status = int(case in ("bad", "drift"))
        proof = root / f"deploy-{case}.lean"
        args = ["--physical", d / "audit.json", "--bindings", d / "bindings.json"]
        report = command(*args, "--write", proof, status=status)
        check(report["binding"]["accepted"] == (case != "drift"))
        check(report["physical"]["accepted"] == (case != "bad"))
        if not status:
            check(report["binding"]["world"] == 4 and report["binding"]["versions"] == [41, 55])
            check(report["binding"]["layers"] == ([0] if case == "large" else [0, 1]))
        if case == "drift":
            check(report == command(*args, "--verify", proof, status=1))
            detail = report["binding"]["detail"]
            check([detail[x] for x in ("forward", "request", "version", "layer", "rank", "projection")]
                  == [3, 103, 55, 1, 3, "up"])
            check("theorem changedIdentity" in proof.read_text())
            command(*args, "--verify", root / "deploy-good.lean", status=2, signal=b"input changed")
    stale = EXTERNAL / "stale"
    report = command("--physical", stale / "audit.json", "--bindings", stale / "bindings.json", status=1)
    check(report["binding"]["detail"]["rank"] == 1 and report["physical"]["accepted"])
    print("Certified all external pairs, device-only and deployment examples")


def malformed(good, stamps):
    for path, value in [
        (["geometry", "page"], 0), (["geometry", "count"], 2**31), (["geometry", "layers"], 129),
        (["steps", 0, "lanes", 0, "reads", 0], True),
        (["steps", 0, "lanes", 0, "writes", 0], 2**63),
        (["steps", 0, "event", "request"], "0]; #eval 5"),
        (["steps", 0, "event", "tokens"], [0]*257),
        (["steps", 0, "ticket", 0], [0]),
        (["steps", 0, "snapshot", "live", 0, 1], [0]*129),
        (["steps", 1, "event", "op"], "copy"),
        (["steps"], good["steps"][:1] * 65),
        (["steps"], [good["steps"][5]]),
        (["steps", 0, "lanes"], [dict(reads=[0]*256, writes=[0]*256)] * 64),
    ]:
        rejected(lambda: pool.validate(edit(good, path, value)), "")
    for path, value in [
        (["schema"], "hf-mount-v2"), (["mounts", 0, "layers", 0, "dtype"], "FP8"),
        (["mounts", 0, "layers", 0, "digest"], "0"*64),
        (["mounts", 0, "layers", 0, "shards", 0, "upSha256"], "f"*63 + "\n"),
        (["mounts", 0, "layers", 0, "shards", 0, "rank"], False),
        (["forwards", 0, "layers"], [stamps["forwards"][0]["layers"][0]]*129),
    ]:
        rejected(lambda: binding.validate(edit(stamps, path, value)), "")


def controls(good, stamps):
    samples = []
    for n, keys, value, expected in [
        (0, ["granted"], [6, 7], "pool_grant"),
        (0, ["event", "table", 1, 1], 2, "pool_epoch"),
        (0, ["event", "table", 1, 0], 7, "block_ids"),
        (1, ["acquired"], [], "ledger_acquire"),
        (1, ["snapshot", "live", 0, 1], [7, 5], "live_tables"),
        (1, ["snapshot", "shared", 0, 1], 1, "reader_count"),
        (1, ["copies"], [[6, 4]], "physical_copy"),
        (1, ["event", "copies"], [], "fork_plan"),
        (2, ["lanes", 3, "writes", 0], 108, "physical_writes"),
        (2, ["lookup"], [], "prefix_probe"),
        (3, ["returned"], [6, 6], "pool_return"),
        (4, ["snapshot", "cached"], [], "cached_blocks"),
        (5, ["snapshot", "registered"], [7], "registered_blocks"),
        (6, ["event", "version"], 7, "unsafe_release"),
        (7, ["lookup"], None, "prefix_probe"),
        (8, ["event", "adapter"], 4, "adapter_reuse"),
        (8, ["event", "tokens", 0], 0, "causal_prefix"),
        (8, ["event", "table", 0, 1], 1, "stale_lease"),
        (8, ["ticket"], [], "ticket_size"),
        (8, ["lanes"], [], "lane_count"),
        (8, ["event", "past"], 3, "partial_prefix"),
        (9, ["lanes"], good["steps"][0]["lanes"], "spurious_forward"),
    ]:
        report, source = pool.issue(edit(good, ["steps", n, *keys], value))
        check(report["physical"]["reason"] == expected and report["physical"]["firstBad"] == n)
        samples.append(source)
    for change in ("order", "geometry"):
        valid = deepcopy(good)
        if change == "order":
            valid["steps"][1]["snapshot"]["live"].reverse()
        else:
            valid["geometry"]["count"] = 2**31 - 1  # Large free extent must stay symbolic.
        report, source = pool.issue(valid)
        check(report["accepted"])
        samples.append(source)
    for path, value, expected in [
        (["mounts"], [], "mount_sequence"),
        (["mounts", 0, "layers"], [], "empty_layer_set"),
        (["mounts", 1, "layers", 0, "shards", 1, "rank"], 0, "rank_group"),
        (["mounts", 0, "layers", 0, "shards"], [], "empty_rank_group"),
        (["forwards", 3, "version"], 7, "forward_sequence"),
        (["forwards", 2, "request"], 13, "forward_sequence"),
        (["forwards"], stamps["forwards"][:-1], "forward_sequence"),
        (["forwards", 0, "layers", 0, "shards", 0, "gateSha256"], "0"*64, "forward_identity"),
        (["forwards", 0, "layers"], [], "forward_identity"),
    ]:
        report, source = binding.bind(good, edit(stamps, path, value), *pool.issue(good))
        check(report["binding"]["reason"] == expected and not report["accepted"])
        samples.append(source)
    for start in range(0, len(samples), 5):
        kernel([term("Control" + str(i), src) for i, src in enumerate(samples[start:start+5])])
    print(f"Kernel replayed {len(samples)} additional physical and identity controls")


def main():
    good = data(EXTERNAL / "good", "audit")
    stamps = data(EXTERNAL / "good", "bindings")
    malformed(good, stamps)
    with TemporaryDirectory() as root:
        cli(Path(root))
    contrast()
    controls(good, stamps)


if __name__ == "__main__":
    main()
