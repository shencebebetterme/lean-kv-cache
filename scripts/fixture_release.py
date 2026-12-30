"""Make reproducible, local TP snapshots for the native-precision canary."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import save_file
import torch

LAYOUTS = ("split", "gate_up", "up_gate", "split")


def snapshot(root, version, rank, layout, tensors):
    role = "trainer" if rank is None else f"rank{rank}"
    file = root / f"{role}-v{version}.safetensors"
    meta = dict(version=version, world=len(LAYOUTS), rank=rank)
    save_file(tensors, file, metadata={"weight_sync": json.dumps(meta, separators=(",", ":"))})
    digest = sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return dict(layout=layout, files=[dict(path=file.name, sha256=digest.hexdigest())])


def matrix(height, width, dtype, offset):
    # Integer coefficients and binary scaling give deterministic native values.
    col = torch.arange(width, dtype=torch.int32)
    result = torch.empty(height, width, dtype=dtype)
    for i in range(0, height, 64):
        row = torch.arange(i, min(i+64, height), dtype=torch.int32)[:, None]
        result[i:i+64].copy_(((row * 31 + col * 11 + offset) % 61 - 30) / 2048)
    return result


def release(root, layers, version):
    full = {}
    for l in layers:
        key = f'model.layers.{l["id"]}.mlp.'
        dtype = {"F16": torch.float16, "BF16": torch.bfloat16}[l["dtype"]]
        for part, n in (("gate", 1), ("up", 9)):
            full[key + part + "_proj.weight"] = matrix(l["intermediate"], l["width"], dtype,
                                                        n + version + 17 * l["id"])
    trainer = snapshot(root, version, None, "split", full)
    workers = []
    for rank, layout in enumerate(LAYOUTS):
        tensors = {}
        for l in layers:
            key = f'model.layers.{l["id"]}.mlp.'
            g, u = (full[key + k + "_proj.weight"].chunk(len(LAYOUTS), 0)[rank] for k in ("gate", "up"))
            if layout == "split":
                tensors[key + "gate_proj.weight"] = g
                tensors[key + "up_proj.weight"] = u
            else:
                tensors[key + "gate_up_proj.weight"] = torch.cat((g, u) if layout == "gate_up" else (u, g))
        worker = snapshot(root, version, rank, layout, tensors)
        workers.append(dict(rank=rank, ack=version, weights=worker))
    return dict(version=version, label=version, trainer=trainer, workers=workers)


def build(root, large=False):
    torch.set_num_threads(1)
    root.mkdir()
    layers = ([dict(id=0, width=4096, intermediate=14336, dtype="BF16")] if large else
              [dict(id=i, width=128, intermediate=384, dtype="F16") for i in (0, 1)])
    releases = [dict(start=i*6, stop=i*6+6, **release(root, layers, v)) for i, v in enumerate((41, 55))]
    manifest = dict(format="weight-sync-release-v1", world=len(LAYOUTS), numTokens=12, layers=layers,
                    releases=releases, probes=None)
    path = root / "release.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--large", action="store_true", help="one 4096-by-14336 MLP, about 900 MiB of snapshots")
    args = parser.parse_args()
    print(build(args.output, args.large))
