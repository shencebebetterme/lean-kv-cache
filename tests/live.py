"""Recapture from Transformers CPU, with optional full-size BF16 matrices."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from offline import ROOT, check, edit, rejected
from capture import RequestState, torch
from capture_deployment import capture, manifest, worker_tensors
from capture_external import Canary, CASES, collect, load_catalog, write_pair
from fixture_release import build
from hf_monitor import Monitor
from verify_external import check_files

from safetensors.torch import load_file, save

EXT = ROOT / "examples/external"
DEP = ROOT / "examples/deployment"


def same(directory, documents):
    for key, item in documents.items():
        expected = (directory / (key + ".json")).read_bytes()
        check((json.dumps(item, indent=2) + "\n").encode() == expected)


def trainer_files(root, catalog):
    # Create local split snapshots. The standalone --trainer input reads only this subset.
    releases = []
    for r in catalog["releases"]:
        tensors = {f"model.layers.0.mlp.{name}_proj.weight":
                   torch.tensor(r[name], dtype=torch.uint16).view(torch.bfloat16).reshape(8, 4)
                   for name in ("gate", "up")}
        raw = save(tensors)
        path = root / f'trainer-{r["version"]}.safetensors'
        path.write_bytes(raw)
        file = dict(path=path.name, sha256=sha256(raw).hexdigest())
        releases.append(dict(version=r["version"], trainer=dict(layout="split", files=[file])))
    path = root / "trainer.json"
    path.write_text(json.dumps(dict(format="weight-sync-release-v1", releases=releases,
                                    layers=[dict(id=0, width=4, intermediate=8, dtype="BF16")])))
    check(load_catalog(path, trainer=True) == catalog["releases"])
    (root / releases[-1]["trainer"]["files"][0]["path"]).write_bytes(b"removed")
    rejected(lambda: load_catalog(path, trainer=True), "digest mismatch")


@torch.inference_mode()
def privacy_test(catalog):
    canary = Canary(catalog, "good")
    cache, model = canary.cache, canary.model
    original = len(model._forward_pre_hooks)
    canary.monitor = Monitor(cache, catalog[0]["version"], model=model, pseudonymize=True)
    canary.adapter = 424242
    with canary.monitor:
        request = RequestState("83721", [9, 2, 9, 2, 8])
        canary.forward(request)
        canary.release(request)
    e = canary.monitor.export()["steps"][0]["event"]
    check(e["request"] == e["adapter"] == 1 and e["tokens"] == [1, 2, 1, 2, 3])
    check(not any((canary.monitor.tokens, canary.monitor.requests, canary.monitor.adapters)))
    check(len(model._forward_pre_hooks) == original and "get_free_blocks" not in vars(canary.alloc.pool))
    rejected(lambda: Monitor(cache, 8).__enter__(), "first allocation")
    cache.reset()
    broken = Monitor(cache, 8, model=model)
    try:
        with broken, broken.capture():
            pass
    except ValueError as e:
        check("no allocator operation" in str(e))
    else:
        raise AssertionError("an empty transaction was accepted")
    rejected(broken.export, "incomplete monitor")
    check(len(model._forward_pre_hooks) == original and "get_free_blocks" not in vars(canary.alloc.pool))


@torch.inference_mode()
def multi_page(root, catalog):
    """Share two pages, continue a survivor, then reacquire both pages from the idle ledger."""
    canary = Canary(catalog, "good")
    with canary.monitor:
        prefix = [1, 2, 3, 4, 5, 6, 7, 8]
        p = RequestState("10", prefix + [9])
        q = RequestState("12", prefix + [10])
        r = RequestState("13", prefix + [7])
        canary.forward(p)
        canary.forward(q)
        canary.release(p)
        q.generated_tokens.append(11)
        canary.forward(q, new=False)
        canary.release(q)
        canary.forward(r)
        canary.release(r)
    audit, weights = canary.monitor.export(), canary.stamps.export()
    check(audit["steps"][1]["snapshot"]["shared"] == [[7, 2], [6, 2]])
    check(audit["steps"][4]["snapshot"]["cached"] == audit["steps"][5]["lookup"] == [7, 6])
    check(audit["steps"][5]["ticket"] == [[7, 1], [6, 1], [5, 6]])
    a, b = root / "multiple.json", root / "layers.json"
    a.write_text(json.dumps(audit))
    b.write_text(json.dumps(weights))
    report, _ = check_files(a, bindings=b)
    check(report["accepted"] and report["stats"]["prefixPages"] == 4)


def external(root):
    path = EXT / "releases.json"
    catalog = load_catalog(path)
    for name in CASES:
        cache, audit, bindings = collect(catalog, name)
        same(EXT / name, dict(cache=cache, audit=audit, bindings=bindings))
    privacy_test(catalog)
    multi_page(root, catalog)
    raw = json.loads(path.read_bytes())
    trainer_files(root, raw)
    raw["releases"][0]["version"] = 201
    raw["releases"][1]["version"] = 502
    raw["releases"][1]["gate"][31] -= 1
    custom = root / "custom.json"
    custom.write_text(json.dumps(raw))
    pair = collect(load_catalog(custom), "good")
    check(pair[0]["releases"] == raw["releases"])
    path = root / "custom"
    write_pair(path, pair)
    check(check_files(path / "audit.json", cache=path / "cache.json")[0]["accepted"])
    check(check_files(path / "audit.json", bindings=path / "bindings.json")[0]["accepted"])
    print("Reproduced seven paired traces and independently supplied BF16 releases")


def verify_trainer(path, bindings):
    doc = json.loads(path.read_bytes())
    for mount, frame in zip(bindings["mounts"], doc["releases"], strict=True):
        trainer = load_file(path.parent / frame["trainer"]["files"][0]["path"])
        check(mount["version"] == frame["version"])
        for layer in mount["layers"]:
            for part in ("gate", "up"):
                matrix = trainer[f'model.layers.{layer["layer"]}.mlp.{part}_proj.weight']
                data = matrix.view(torch.uint8).numpy()
                check(layer[part + "Sha256"] == sha256(data).hexdigest())
                n = matrix.shape[0] // doc["world"]
                for rank, shard in enumerate(layer["shards"]):
                    check(shard["rank"] == rank)
                    check(shard[part + "Sha256"] == sha256(data[rank*n:(rank+1)*n]).hexdigest())


def deployment(root, large):
    path = build(root / "snapshots", large)
    for name in (("large",) if large else ("good", "drift", "bad")):
        audit, bindings = capture(path, "good" if name == "large" else name)
        same(DEP / name, dict(audit=audit, bindings=bindings))
        if name in ("large", "good"):
            verify_trainer(path, bindings)
    if not large:
        audit, labels = capture(path, pseudonymize=True)
        check([f["request"] for f in labels["forwards"]] == [1, 2, 3, 4])
        a, b = root / "audit.json", root / "bindings.json"
        a.write_text(json.dumps(audit))
        b.write_text(json.dumps(labels))
        check("tenant-example" not in a.read_text() + b.read_text())
        check(check_files(a, bindings=b)[0]["accepted"])
        worker = manifest(path)["releases"][0]["workers"][0]["weights"]
        def read(x, rank=0):
            return worker_tensors(path.parent, x, 41, 4, rank)
        rejected(lambda: read(worker, rank=3), "identity mismatch")
        rejected(lambda: read(edit(worker, ["files", 0, "path"], "../release.json")), "outside")
        rejected(lambda: read(edit(worker, ["files", 0, "sha256"], "0"*64)), "digest mismatch")
        rejected(lambda: read(edit(worker, ["files"], worker["files"]*2)), "duplicate worker")
    print("Reproduced deployment snapshots and checked all projection and shard bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true", help="only recapture the full-size matrix test")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        if not args.large:
            external(Path(tmp))
        deployment(Path(tmp), args.large)
