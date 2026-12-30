"""Run a two-layer Llama with the upstream paged CPU cache and a separate cold reference."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.generation.configuration_utils import ContinuousBatchingConfig
from transformers.generation.continuous_batching.cache import PagedAttentionCache
from transformers.generation.continuous_batching.distributed import DistributedHelper
from transformers.generation.continuous_batching.requests import RequestState

DTYPE = torch.float64
SCALE = 100_000
ALLOCATOR = "full_attention"


def ensure(test, message):
    if not test:
        raise RuntimeError(message)


def grid(values):
    """Round CPU results to a portable 1e-5 grid after all model computations."""
    ensure(bool(torch.isfinite(values).all()), "nonfinite model output")
    return (values * SCALE).round().long().tolist()


def layer_rows(by_layer):
    """For every token concatenate K0,V0,K1,V1, preserving the channel order."""
    components = []
    for layer in sorted(by_layer):
        for x in by_layer[layer]:
            rows = x.squeeze(0).transpose(0, 1)
            components.append(rows.flatten(1))
    return grid(torch.cat(components, dim=-1))


class ObservedCache(PagedAttentionCache):
    """Keep snapshots of the exact inputs and outputs of each real cache update."""

    def begin(self):
        self.fresh = {}
        self.gathered = {}
        self.indices = []

    def update(self, key_states, value_states, layer_idx, kwargs):
        ensure(layer_idx not in self.fresh, "unexpected repeated layer")
        self.indices.append((kwargs["read_index"][0].tolist(), kwargs["write_index"][0].tolist()))
        self.fresh[layer_idx] = key_states.clone(), value_states.clone()
        out = super().update(key_states, value_states, layer_idx, kwargs)
        self.gathered[layer_idx] = tuple(x.clone() for x in out)
        return out


def make_model():
    cfg = LlamaConfig(
        vocab_size=12, hidden_size=4, intermediate_size=8,
        num_attention_heads=1, num_key_value_heads=1, num_hidden_layers=2,
        max_position_embeddings=64, attn_implementation="eager", tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).to(dtype=DTYPE).eval()
    for i, (name, weight) in enumerate(sorted(model.named_parameters())):
        if "norm" in name:
            weight.fill_(1)
        else:
            ramp = torch.arange(weight.numel()).reshape_as(weight)
            weight.copy_(((ramp * (7 + 2 * i) + i * 13 + ramp.square()) % 47 - 23) / 64)
    # Preserve a zero in coordinate one of the input to the first MLP for
    # tokens 1 through 7. A single change of the first token to 8 activates it.
    model.model.embed_tokens.weight[1:8, 1] = 0
    model.model.layers[0].self_attn.o_proj.weight[1, :] = 0
    ensure(model.model.embed_tokens.weight[8, 1].item() != 0, "inactive probe")
    return model


def words(parameter):
    encoded = parameter.bfloat16()
    ensure(torch.equal(encoded.to(dtype=DTYPE), parameter), "projection conversion")
    return encoded.view(torch.uint16)


def project(model, version):
    """Paired with lean-weight-sync. Read back the actual BF16 gate/up words."""
    observed = {"version": version}
    mlp = model.model.layers[0].mlp
    for name, start in (("gate", 1), ("up", 33)):
        tensor = torch.arange(start, start + 32).reshape(8, 4) / 64
        tensor[4, 1] /= {7: 2, 8: 4}[version]
        parameter = getattr(mlp, name + "_proj").weight
        parameter.copy_(tensor.bfloat16())
        observed[name] = words(parameter).flatten().tolist()
    return observed


@contextmanager
def forward_weights(model):
    """Read each actual projection tensor at the entrance to its linear operator."""
    snapshots = {}
    hooks = []
    mlp = model.model.layers[0].mlp
    try:
        for name in ("gate", "up"):
            def record(module, inputs, key=name):
                ensure(key not in snapshots, "unexpected repeated projection")
                ensure(inputs[0].size(-1) == module.weight.size(1), "projection input width")
                snapshots[key] = words(module.weight).tolist()

            layer = getattr(mlp, name + "_proj")
            hooks.append(layer.register_forward_pre_hook(record))
        yield snapshots
        ensure(snapshots.keys() == {"gate", "up"}, "missing projection execution")
    finally:
        for hook in hooks:
            hook.remove()


class Experiment:
    def __init__(self):
        self.model = make_model()
        self.reference = make_model()
        cfg = ContinuousBatchingConfig(
            num_blocks=6, page_size=4, max_batch_tokens=16,
            allow_block_sharing=True, max_memory_percent=0.1,
        )
        self.cache = ObservedCache(self.model.config, cfg, torch.device("cpu"),
                                   DistributedHelper(None, None), dtype=DTYPE)
        self.alloc = self.cache.cache_allocators[ALLOCATOR]
        ensure(self.cache.use_prefix_sharing, "sharing disabled")
        self.events = []
        self.releases = [project(self.model, 7)]
        ensure(project(self.reference, 7) == self.releases[0], "reference v7")
        self.epochs = {}
        self.page = self.alloc.tokens_per_page
        self.adapter = 0  # no adapter loaded

    def leases(self, req, past):
        # The allocator exposes physical IDs but not generation counters. This
        # instrumentation stamps newly allocated blocks with their event number.
        table = self.alloc.block_table[req]
        for b in table[(past + self.page - 1) // self.page:]:
            self.epochs[b] = len(self.events) + 1
        return [[b, self.epochs[b]] for b in table]

    def run(self, state):
        tokens = state.initial_tokens + state.generated_tokens
        past = state.position_offset
        query = len(tokens) - past
        req = state.request_id
        ensure(query > 0 and self.cache.can_store_request_tokens(state, query), "allocation failed")
        table = self.leases(req, past)
        completed = self.cache.count_new_complete_blocks(state, query)
        read, write = [[]], [[]]
        self.cache.extend_read_and_write_indices(req, past, query, read, write)
        causal = torch.full((query, len(tokens)), float("-inf"), dtype=DTYPE).triu_(past + 1)
        self.cache.begin()
        with forward_weights(self.model) as observed:
            out = self.model(
                input_ids=torch.tensor([tokens[past:]]),
                position_ids=torch.arange(past, len(tokens))[None, :],
                attention_mask=causal[None, None, :, :], cache=self.cache,
                read_index=torch.tensor(read), write_index=torch.tensor(write),
                cu_seq_lens_k={ALLOCATOR: torch.tensor([0, len(tokens)])},
                max_length_k={ALLOCATOR: len(tokens)},
            )
        with forward_weights(self.reference) as cold:
            full = self.reference(input_ids=torch.tensor([tokens]), use_cache=False)
        for name in ("gate", "up"):
            ensure([x for row in cold[name] for x in row] == self.releases[-1][name],
                   "cold reference drifted from the loaded release")
        ensure(self.cache.indices == [(read[0], write[0])] * self.model.config.num_hidden_layers,
               "inconsistent per-layer indices")
        state.position_offset = len(tokens)
        self.cache.mark_complete_blocks(state, completed)
        ensure(self.alloc.block_table[req] == [b for b, _ in table], "unexpected deduplication")
        self.events.append(dict(
            op="run", request=int(req), version=self.releases[-1]["version"], adapter=self.adapter,
            tokens=tokens, past=past, table=table, reads=read[0], writes=write[0],
            fresh=layer_rows(self.cache.fresh), values=layer_rows(self.cache.gathered),
            logits=grid(out.logits[0, -1]), reference=grid(full.logits[0, -1]),
            **observed,
        ))

    def fork(self, state, child):
        copies = {ALLOCATOR: ([], [])}
        children = self.cache.prepare_fork_request(state, [child], copies)
        ensure(children == [child], "not enough free blocks for child")
        self.cache.perform_cache_copy(copies)
        src, dst = copies[ALLOCATOR]
        for left, right in zip(src, dst, strict=True):
            ensure(torch.equal(self.alloc._copy_view[left], self.alloc._copy_view[right]),
                   "copy failed to preserve all bytes")
        shared = state.current_len() // self.page * self.page
        self.events.append(dict(op="fork", source=int(state.request_id), target=int(child),
                                table=self.leases(child, shared),
                                copies=[list(p) for p in zip(src, dst, strict=True)]))
        return state.fork(child)

    def free(self, state):
        self.cache.free_blocks(state.request_id)
        self.events.append(dict(op="free", request=int(state.request_id)))

    def record(self, first, reload, clear, stale=False):
        parent = RequestState("10", [first, 2, 3, 4, 5])
        self.run(parent)
        child = self.fork(parent, "11")
        child.generated_tokens.append(6)
        self.run(child)
        self.free(parent)
        self.free(child)

        # A production scheduler must invalidate or namespace cached pages
        # at a rollout boundary. Omitting this step is our injected fault.
        if clear == "reset":
            self.cache.reset()
        elif clear == "evict":
            ensure(self.cache.evict_cached_blocks(), "expected an initialized block to evict")
        if clear:
            self.events.append(dict(op=clear))
        if reload:
            up = self.model.model.layers[0].mlp.up_proj.weight
            previous = up.clone()
            self.releases.append(project(self.model, 8))
            ensure(project(self.reference, 8) == self.releases[-1], "reference v8")
            self.events.append(dict(op="load", version=8))
            if stale:
                # A successful installation can be undone before the next call.
                # Only the paged model sees the old buffer, after the readback.
                up.copy_(previous)
        probe = RequestState("12", [first, 2, 3, 4, 7])
        probe.position_offset = self.cache.search_prefix_match(probe.request_id, probe.initial_tokens)
        ensure(probe.position_offset == (0 if clear else self.page), "unexpected prefix size")
        self.run(probe)
        self.free(probe)
        layers = self.model.config.num_hidden_layers
        ensure(self.alloc.block_physical_stride == 2 * layers * self.page, "unmodeled layout")
        rows, cols = self.model.model.layers[0].mlp.gate_proj.weight.shape
        return dict(schema="hf-paged-v2", layout=dict(
            page=self.page, layers=layers, channels=self.alloc.head_dim * self.alloc.num_key_value_heads,
            first=2 * self.alloc.blocks_per_sector, count=self.cache.num_blocks,
            projectionRows=rows, projectionCols=cols, vocabSize=self.model.config.vocab_size,
        ), releases=self.releases, events=self.events)


@torch.inference_mode()
def collect():
    ensure(torch.__version__ == "2.9.1+cpu" and transformers.__version__ == "5.24.1",
           "use the recording versions in requirements.txt")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    traces = {
        "baseline": Experiment().record(1, False, None),
        "good": Experiment().record(1, True, "reset"),
        "bad": Experiment().record(1, True, None),
        "alternate": Experiment().record(8, True, "evict"),
        "drift": Experiment().record(8, True, None),
        "stale": Experiment().record(1, True, "reset", stale=True),
    }
    final = {name: trace["events"][-2] for name, trace in traces.items()}
    ensure(final["good"]["logits"] == final["bad"]["logits"] == final["bad"]["reference"],
           "expected an exactly masked reload on the recording grid")
    ensure(final["good"]["values"] == final["bad"]["values"], "masked page values changed")
    ensure(final["alternate"]["logits"] == final["drift"]["reference"] != final["drift"]["logits"],
           "activated probe should expose a stale read")
    stale, good = final["stale"], final["good"]
    ensure(traces["stale"]["releases"] == traces["good"]["releases"] and
           {**stale, "up": good["up"]} == good, "expected masked parameter reuse")
    delta = [(i, j, x, y) for i, (a, b) in enumerate(zip(stale["up"], good["up"], strict=True))
             for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    ensure(delta == [(4, 1, 16072, 15944)], "unexpected stale projection")
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the six JSON records")
    args = parser.parse_args()
    traces = collect()
    args.output.mkdir()
    for name, trace in traces.items():
        (args.output / f"{name}.json").write_text(
            json.dumps(trace, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        final = trace["events"][-2]
        print(name, "past", final["past"], "changed logits",
              sum(x != y for x, y in zip(final["logits"], final["reference"], strict=True)))


if __name__ == "__main__":
    main()
