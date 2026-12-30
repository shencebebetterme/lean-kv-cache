"""Offline checks for versioned mounted and consumed model identities."""
from __future__ import annotations

from hashlib import sha256
import re
import struct

from model import Fault, expect, nat, record, sequence
from verify import array, fields, integer, require

HEX = ("gateSha256", "upSha256")
SHAPE = ("layer", "dtype", "width", "intermediate")
SCALARS = {"BF16": ".bf16", "F16": ".f16", "F32": ".f32"}


def digest(layer):
    tag = b"weight-sync-layer-v1\0" + layer["dtype"].encode("ascii") + b"\0"
    dimensions = struct.pack("<QQ", layer["intermediate"], layer["width"])
    return sha256(tag + dimensions + b"".join(bytes.fromhex(layer[k]) for k in HEX)).hexdigest()


def check_word(x):
    require(type(x) is str and re.fullmatch("[0-9a-f]{64}", x), "expected lowercase SHA-256")


def validate(bindings):
    fields(bindings, "schema", "mounts", "forwards")
    require(bindings["schema"] == "hf-mount-v1", "unknown mount profile")
    count = 0
    for group in ("mounts", "forwards"):
        for entry in array(bindings[group], 0, 64):
            if group == "mounts":
                fields(entry, "version", "layers")
            else:
                fields(entry, "request", "version", "layers")
                nat(entry["request"])
            nat(entry["version"])
            for layer in array(entry["layers"], 0, 128):
                fields(layer, *SHAPE, *HEX, "digest", "shards")
                nat(layer["layer"])
                integer(layer["width"], 1, 2**31 - 1)
                integer(layer["intermediate"], 1, 2**31 - 1)
                require(type(layer["dtype"]) is str and layer["dtype"] in SCALARS, "unsupported dtype")
                for k in (*HEX, "digest"):
                    check_word(layer[k])
                require(layer["digest"] == digest(layer), "inconsistent layer digest")
                count += 1
                for shard in array(layer["shards"], 0, 128):
                    fields(shard, "rank", *HEX)
                    nat(shard["rank"])
                    for k in HEX:
                        check_word(shard[k])
                    count += 1
                require(count <= 4096, "mount evidence exceeds the 4096-stamp budget")


def discrepancy(current, observed):
    """Locate a concrete witness when both sides address the same ordered layers and ranks."""
    if not current or [l["layer"] for l in current] != [l["layer"] for l in observed]:
        return {}
    for base, seen in zip(current, observed, strict=True):
        if [r["rank"] for r in base["shards"]] != [r["rank"] for r in seen["shards"]]:
            return {}
        parts = [(a["rank"], a, b) for a, b in zip(base["shards"], seen["shards"], strict=True)]
        for rank, x, y in [*parts, (None, base, seen)]:
            for key in HEX:
                if x[key] != y[key]:
                    return dict(layer=base["layer"], projection=key.removesuffix("Sha256"), rank=rank,
                                installed=x[key], observed=y[key])
    return {}


def incident(error):
    if "projection" not in error:
        return ""
    rank = "none" if error["rank"] is None else f'(some {error["rank"]})'
    pos = f'{error["forward"]} {error["layer"]} .{error["projection"]} {rank}'
    data = record(error["request"], error["version"], "0x" + error["installed"], "0x" + error["observed"])
    return f"""
theorem observedChange : bindings.compareAt {pos} = some {data} := by decide +kernel

theorem changedIdentity : ¬ bindings.Matches audit := by
  intro valid
  exact absurd (valid.integrity observedChange) (by decide +kernel)
"""


def relation(audit, doc):
    events = [s["event"] for s in audit["steps"]]
    mounts, calls = doc["mounts"], doc["forwards"]
    versions = [audit["initial"]] + [e["version"] for e in events if e["op"] == "load"]
    ordered = [(e["request"], e["version"]) for e in events if e["op"] == "run"]
    expect([m["version"] for m in mounts] == versions and len(set(versions)) == len(versions), "mount_sequence")
    directory = {m["version"]: m["layers"] for m in mounts}
    expect(mounts[0]["layers"], "empty_layer_set")
    world = len(mounts[0]["layers"][0]["shards"])
    expect(world > 0, "empty_rank_group")
    shapes = [[l[k] for k in SHAPE] for l in mounts[0]["layers"]]
    for m in mounts:
        expect([[l[k] for k in SHAPE] for l in m["layers"]] == shapes, "layer_shape")
        last = -1
        for l in m["layers"]:
            expect(last < l["layer"] < audit["geometry"]["layers"], "layer_order")
            last = l["layer"]
            expect(l["intermediate"] % world == 0 and [s["rank"] for s in l["shards"]] == list(range(world)),
                   "rank_group", version=m["version"], layer=l["layer"])
    expect([(f["request"], f["version"]) for f in calls] == ordered, "forward_sequence")
    for i, f in enumerate(calls):
        current = directory.get(f["version"])
        if current != f["layers"]:
            expect(False, "forward_identity", forward=i, request=f["request"], version=f["version"],
                   **discrepancy(current, f["layers"]))
    return dict(accepted=True, reason=None, detail={}, versions=versions, world=world,
                layers=[s[0] for s in shapes], calls=len(calls))


def stamp(l):
    shards = sequence(record(s["rank"], *("0x" + s[k] for k in HEX)) for s in l["shards"])
    return record(l["layer"], SCALARS[l["dtype"]], l["width"], l["intermediate"],
                  *("0x" + l[k] for k in (*HEX, "digest")), shards)


def bind(audit, bindings, report, source):
    validate(bindings)
    try:
        alignment = relation(audit, bindings)
    except Fault as error:
        alignment = dict(accepted=False, reason=str(error), detail=error.detail)
    report.update(binding=alignment, accepted=report["accepted"] and alignment["accepted"])
    installed = sequence(record(m["version"], sequence(map(stamp, m["layers"]))) for m in bindings["mounts"])
    used = sequence(record(f["request"], f["version"], sequence(map(stamp, f["layers"])))
                    for f in bindings["forwards"])
    source = source.removesuffix("\nend Replay\n") + f"""
def bindings : KVCache.Bindings where
  mounts := {installed}
  forwards := {used}
"""
    if alignment["accepted"]:
        source += """
theorem matched : bindings.Matches audit := by decide +kernel
"""
    else:
        source += """
theorem detached : ¬ bindings.Matches audit := by decide +kernel
"""
        source += incident(alignment["detail"])
    if report["accepted"]:
        source += """
theorem bound : KVCache.Deployed audit bindings := ⟨safe, matched⟩
"""
    else:
        cause = "poolRefuted ok.1" if not report["physical"]["accepted"] else "detached ok.2"
        source += f"""
theorem unbound : ¬ KVCache.Deployed audit bindings := fun ok => {cause}
"""
    return report, source + "\nend Replay\n"
