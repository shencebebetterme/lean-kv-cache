"""Measure complete Llama MLP gate/up matrices at installation and operator entry."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from hashlib import sha256
import sys

import torch

from binding_model import digest, validate
from verify import require

TYPES = {torch.float16: "F16", torch.bfloat16: "BF16", torch.float32: "F32"}


def observe(parameter, world, as_bf16):
    """Hash a logical dense matrix and its contiguous equal-row TP partition.

    These per-partition readbacks are distinct from observing physical worker files.
    Chunk each host transfer even when a checkpoint is very large.
    """
    require(sys.byteorder == "little" and parameter.ndim == 2, "expected a little-endian matrix")
    height, width = parameter.shape
    require(1 <= world <= 128 and height % world == 0, "incompatible TP partitions")
    dtype = torch.bfloat16 if as_bf16 else parameter.dtype
    require(dtype in TYPES and height > 0 and width > 0, "unsupported matrix dtype or shape")
    total = sha256()
    shards = []
    chunk_rows = max(1, (4 << 20) // (width * parameter.element_size()))
    for rank in parameter.detach().chunk(world, dim=0):
        part = sha256()
        for rows in rank.split(chunk_rows, dim=0):
            host = rows.cpu().contiguous()
            if as_bf16:
                encoded = host.bfloat16()
                require(torch.equal(encoded.to(host.dtype), host), "matrix not exactly representable in BF16")
                host = encoded
            data = memoryview(host.view(torch.uint8).numpy())
            total.update(data)
            part.update(data)
        shards.append(part.hexdigest())
    return (TYPES[dtype], width, height), total.hexdigest(), shards


class Recorder:
    """Observe selected eager MLPs. Supply the complete layer set for a full handoff."""
    def __init__(self, layers, world, *, exact_bf16=False):
        self.modules = {(i, part): getattr(mlp, part + "_proj")
                        for i, mlp in sorted(layers.items()) for part in ("gate", "up")}
        self.world = world
        self.exact_bf16 = exact_bf16
        self.mounts = []
        self.forwards = []

    def _layers(self, samples):
        require(samples.keys() == self.modules.keys(), "every gate and up must execute once")
        result = []
        for layer in sorted({k[0] for k in samples}):
            shape, gate, gs = samples[layer, "gate"]
            other, up, us = samples[layer, "up"]
            require(shape == other, "gate and up need the same shape and dtype")
            dtype, width, height = shape
            shards = [dict(rank=i, gateSha256=x, upSha256=y) for i, (x, y) in enumerate(zip(gs, us, strict=True))]
            stamp = dict(layer=layer, dtype=dtype, width=width, intermediate=height,
                         gateSha256=gate, upSha256=up, shards=shards)
            stamp["digest"] = digest(stamp)
            result.append(stamp)
        return result

    def mounted(self, version):
        readings = {k: observe(m.weight, self.world, self.exact_bf16) for k, m in self.modules.items()}
        self.mounts.append(dict(version=version, layers=self._layers(readings)))

    @contextmanager
    def forward(self, request, version):
        samples = {}
        with ExitStack() as stack:
            for key, module in self.modules.items():
                def hook(m, inputs, k=key):
                    require(k not in samples, "duplicate projection execution")
                    samples[k] = observe(m.weight, self.world, self.exact_bf16)
                stack.callback(module.register_forward_pre_hook(hook).remove)
            yield
        self.forwards.append(dict(request=int(request), version=version, layers=self._layers(samples)))

    def export(self):
        doc = dict(schema="hf-mount-v1", mounts=self.mounts, forwards=self.forwards)
        validate(doc)
        return doc
