"""Run a two-release canary using external BF16 gate/up readbacks and an instrumented HF cache."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from capture import (ALLOCATOR, DTYPE, Experiment, RequestState, forward_weights, grid, layer_rows,
                     torch, words)
from hf_monitor import Monitor, TorchDispatchMode
from safetensors import SafetensorError
from mount_observer import Recorder
from model import nat, numbers, validate
from verify import array, fields, integer, require, _object, _invalid_number, _read, MAX_INPUT

CASES = ("good", "evict", "bad", "stale", "aba", "alias", "pending")


def load_catalog(path, trainer=False):
    obj = json.loads(_read(path, MAX_INPUT).decode(), object_pairs_hook=_object,
                     parse_float=_invalid_number, parse_constant=_invalid_number)
    if trainer:
        obj = from_trainer(obj, path.resolve().parent)
    fields(obj, "projectionRows", "projectionCols", "releases")
    integer(obj["projectionRows"], 8, 8)
    integer(obj["projectionCols"], 4, 4)
    releases = array(obj["releases"], 2, 2)
    for release in releases:
        fields(release, "version", "gate", "up")
        nat(release["version"])
        for key in ("gate", "up"):
            numbers(release[key], 0, 65535, 32, 32)
    require(releases[0]["version"] < releases[1]["version"], "expected a strict version increase")
    return releases


def from_trainer(obj, root):
    """Read only the layer-0 trainer files. Worker acceptance is a separate proof."""
    from safetensors.torch import load
    require(obj["format"] == "weight-sync-release-v1" and
            obj["layers"] == [dict(id=0, width=4, intermediate=8, dtype="BF16")], "trainer profile")
    pairs = []
    for item in array(obj["releases"], 2, 2):
        nat(item["version"])
        t = item["trainer"]
        require(t["layout"] == "split", "trainer needs separate gate/up parameters")
        params = {}
        for file in array(t["files"], 1, 2):
            fields(file, "path", "sha256")
            path = root / file["path"]
            require(not Path(file["path"]).is_absolute() and path.resolve().is_relative_to(root),
                    "trainer path must stay inside the release directory")
            blob = _read(path, MAX_INPUT)
            require(sha256(blob).hexdigest() == file["sha256"], "trainer digest mismatch")
            end = 8 + int.from_bytes(blob[:8], "little")
            require(8 < end <= len(blob), "invalid trainer header")
            meta = json.loads(blob[8:end], object_pairs_hook=_object).get("__metadata__", {})
            if "weight_sync" in meta:
                stamp = fields(json.loads(meta["weight_sync"], object_pairs_hook=_object), "version", "rank", "world")
                require(integer(stamp["version"]) == item["version"] and stamp["rank"] is None and
                        integer(stamp["world"], 1) == integer(obj["world"], 1), "trainer identity mismatch")
            for name, tensor in load(blob).items():
                require(name not in params, "duplicate parameter")
                params[name] = tensor
        pair = dict(version=item["version"])
        for key in ("gate", "up"):
            tensor = params[f"model.layers.0.mlp.{key}_proj.weight"]
            require(tuple(tensor.shape) == (8, 4) and tensor.dtype == torch.bfloat16, "trainer shape/dtype")
            pair[key] = tensor.view(torch.uint16).flatten().tolist()
        pairs.append(pair)
    return dict(projectionRows=8, projectionCols=4, releases=pairs)


def install(model, release):
    result = dict(version=release["version"])
    for key in ("gate", "up"):
        data = torch.tensor(release[key], dtype=torch.uint16).view(torch.bfloat16).reshape(8, 4)
        require(bool(torch.isfinite(data).all()), "nonfinite projection word")
        param = getattr(model.model.layers[0].mlp, key + "_proj").weight
        param.copy_(data)
        result[key] = words(param).flatten().tolist()
    require(release == result, "installation readback mismatch")
    return result


class Alias(TorchDispatchMode):
    """Inject one wrong value gather at dispatch on a synthetic copy-on-write branch."""
    def __init__(self, allocator):
        super().__init__()
        self.v_view = allocator._kv_token_views[1][1]
        self.parent = allocator.block_table["10"][1] * allocator.block_physical_stride
        self.fired = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.index_select.default and args[0].data_ptr() == self.v_view.data_ptr():
            view, dim, index = args
            altered = index.clone()
            require(not self.fired and altered[4].item() != self.parent, "fault must change the private tail")
            altered[4] = self.parent
            self.fired = True
            args = view, dim, altered
        return func(*args, **(kwargs or {}))


class Canary(Experiment):
    def __init__(self, catalog, case):
        super().__init__()
        self.case = case
        self.catalog = catalog
        self.releases = []
        self.stamps = Recorder({0: self.model.model.layers[0].mlp}, 2, exact_bf16=True)
        self.activate(catalog[0])
        self.monitor = Monitor(self.cache, catalog[0]["version"], model=self.model)

    def activate(self, release):
        self.releases.append(install(self.model, release))
        install(self.reference, release)
        self.stamps.mounted(release["version"])

    def forward(self, state, new=True):
        with self.monitor.capture():
            tokens = state.initial_tokens + state.generated_tokens
            req = state.request_id
            if new:
                state.position_offset = self.cache.search_prefix_match(req, state.initial_tokens)
            past = state.position_offset
            query = len(tokens) - past
            require(query > 0 and self.cache.can_store_request_tokens(state, query), "allocation failed")
            table = self.leases(req, past)  # upper-layer declaration, separate from pool observations
            completed = self.cache.count_new_complete_blocks(state, query)
            read, write = [[]], [[]]
            self.cache.extend_read_and_write_indices(req, past, query, read, write)
            ticket = self.monitor.ticket(req, read[0], write[0])
            if req == "10":
                self.original = ticket
            if self.case == "aba" and req == "13":
                # Reuse the *prepared* page from before reset. Its indices still work.
                require(self.original.reads[:self.page] == ticket.reads[:self.page] and
                        self.original.table[0] != ticket.table[0], "expected a physical address recycle")
                ticket = replace(ticket, table=self.original.table[:1] + ticket.table[1:],
                                 reads=self.original.reads[:self.page] + ticket.reads[self.page:])
            version = self.releases[-1]["version"]
            read, write = self.monitor.launch(ticket, tokens, version, self.adapter)
            causal = torch.full((query, len(tokens)), float("-inf"), dtype=DTYPE).triu_(past + 1)
            self.cache.begin()
            fault = Alias(self.alloc) if self.case == "alias" and req == "11" else nullcontext()
            with self.stamps.forward(req, version), forward_weights(self.model) as observed, fault:
                out = self.model(
                    input_ids=torch.tensor([tokens[past:]]), position_ids=torch.arange(past, len(tokens))[None, :],
                    attention_mask=causal[None, None, :, :], cache=self.cache,
                    read_index=torch.tensor(read), write_index=torch.tensor(write),
                    cu_seq_lens_k={ALLOCATOR: torch.tensor([0, len(tokens)])}, max_length_k={ALLOCATOR: len(tokens)},
                )
            if isinstance(fault, Alias):
                require(fault.fired, "alias injection did not execute")
            require(self.cache.indices == [(read[0], write[0])] * 2, "unexpected upper-layer addresses")
            state.position_offset = len(tokens)
            self.cache.mark_complete_blocks(state, completed)
        with forward_weights(self.reference) as cold:
            full = self.reference(input_ids=torch.tensor([tokens]), use_cache=False)
        for key, snapshot in cold.items():
            require([x for row in snapshot for x in row] == self.releases[-1][key], "cold reference weights")
        self.events.append(dict(
            op="run", request=int(req), version=version, adapter=self.adapter, tokens=tokens, past=past, table=table,
            reads=read[0], writes=write[0], fresh=layer_rows(self.cache.fresh), values=layer_rows(self.cache.gathered),
            logits=grid(out.logits[0, -1]), reference=grid(full.logits[0, -1]), **observed))

    def release(self, state):
        with self.monitor.capture():
            self.free(state)

    def execute(self):
        with self.monitor:
            parent = RequestState("10", [1, 2, 3, 4, 5])
            self.forward(parent)
            with self.monitor.capture():
                child = self.fork(parent, "11")
            child.generated_tokens.append(6)
            self.forward(child, new=False)
            self.release(parent)
            self.release(child)

            if self.case != "bad":
                with self.monitor.capture():
                    if self.case == "evict":
                        require(self.cache.evict_cached_blocks(), "expected a cached block")
                        self.events.append(dict(op="evict"))
                    else:
                        self.cache.reset()
                        self.events.append(dict(op="reset"))

            up = self.model.model.layers[0].mlp.up_proj.weight
            old = up[4, 1].clone()
            self.activate(self.catalog[1])
            version = self.catalog[1]["version"]
            self.monitor.loaded(version)
            self.events.append(dict(op="load", version=version))
            if self.case == "stale":
                require(old.item() != up[4, 1].item(), "stale case needs distinct up[4,1] words")
                up[4, 1].copy_(old)

            a = RequestState("12", [1, 2, 3, 4, 7])
            self.forward(a)
            if self.case != "pending":
                b = RequestState("13", [1, 2, 3, 4, 6])
                self.forward(b)
                self.release(a)
                self.release(b)
            else:
                self.release(a)
        audit = self.monitor.export()
        layout = dict(**audit["geometry"], channels=self.alloc.head_dim * self.alloc.num_key_value_heads,
                      projectionRows=8, projectionCols=4, vocabSize=self.model.config.vocab_size)
        cache = dict(schema="hf-paged-v2", layout=layout, releases=self.releases, events=self.events)
        validate(cache)
        return cache, audit, self.stamps.export()


@torch.inference_mode()
def collect(releases, case):
    require(case in CASES, "unsupported canary case")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return Canary(releases, case).execute()


def write_pair(out, pair):
    out.mkdir()
    for key, data in zip(("cache", "audit", "bindings"), pair, strict=True):
        (out / (key + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--releases", type=Path)
    inputs.add_argument("--trainer", type=Path, help="read layer 0 only from a weight-sync-release-v1 manifest")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", choices=(*CASES, "all"), default="good")
    args = p.parse_args()
    try:
        releases = load_catalog(args.releases or args.trainer, bool(args.trainer))
        if args.case == "all":
            args.out.mkdir()
            for name in CASES:
                write_pair(args.out / name, collect(releases, name))
        else:
            write_pair(args.out, collect(releases, args.case))
        print(json.dumps(dict(case=args.case, versions=[r["version"] for r in releases])))
    except (ValueError, TypeError, OSError, RuntimeError, KeyError, IndexError, AttributeError, SafetensorError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
