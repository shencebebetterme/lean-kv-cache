"""Replay measured TP worker projections in a native-precision HF canary."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from capture import (ALLOCATOR, ContinuousBatchingConfig, DistributedHelper, LlamaConfig, LlamaForCausalLM,
                     PagedAttentionCache, RequestState, torch)
from hf_monitor import Monitor
from mount_observer import Recorder, TYPES
from verify import array, fields, integer, require, _object, _invalid_number, _read, MAX_INPUT

from safetensors import SafetensorError
from safetensors.torch import load


def parse(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_float=_invalid_number,
                      parse_constant=_invalid_number)


def manifest(path):
    doc = parse(_read(path, MAX_INPUT))
    require(doc["format"] == "weight-sync-release-v1", "expected a WeightSync release")
    world = integer(doc["world"], 1, 32)
    layers = array(doc["layers"], 1, 8)
    for layer in layers:
        fields(layer, "id", "dtype", "width", "intermediate")
        integer(layer["id"], 0, 7)
        width = integer(layer["width"], 2, 8192)
        height = integer(layer["intermediate"], 1, 32768)
        require(width % 2 == 0 and height % world == 0, "incompatible head or TP width")
        require(layer["dtype"] in TYPES.values(), "unsupported dtype")
    require(len({(l["width"], l["intermediate"], l["dtype"]) for l in layers}) == 1,
            "use the live monitor for heterogeneous models")
    require([l["id"] for l in layers] == sorted({l["id"] for l in layers}), "expected ordered unique layers")
    depth = max(2, layers[-1]["id"] + 1)
    require(depth * width * (4 * width + 3 * height) <= (768 << 20), "canary model too large")
    releases = array(doc["releases"], 1, 11)
    require(3 * len(releases) * len(layers) * (world + 1) <= 4096, "too many projection stamps")
    for f in releases:
        version = integer(f["version"], 0, 2**31 - 1)
        workers = array(f["workers"], world, world)
        require([integer(w["rank"]) for w in workers] == list(range(world)), "missing or unordered workers")
        require(all(integer(w["ack"]) == version for w in workers), "missing worker acknowledgement")
    return doc


def worker_tensors(root, source, version, world, rank):
    result, names = {}, set()
    remaining = 512 << 20
    for ref in array(source["files"], 1, 16):
        fields(ref, "path", "sha256")
        relative = Path(ref["path"])
        path = (root / relative).resolve()
        require(not relative.is_absolute() and path.is_relative_to(root), "worker file outside release directory")
        data = _read(path, remaining)
        remaining -= len(data)
        require(sha256(data).hexdigest() == ref["sha256"], "worker file digest mismatch")
        end = 8 + int.from_bytes(data[:8], "little")
        require(8 < end <= len(data), "invalid safetensors header length")
        stamp = parse(data[8:end]).get("__metadata__", {}).get("weight_sync")
        if stamp is not None:
            identity = fields(parse(stamp.encode()), "version", "world", "rank")
            require(all(type(x) is int for x in identity.values()) and
                    identity == dict(version=version, world=world, rank=rank), "worker identity mismatch")
        for name, matrix in load(data).items():
            require(name not in names, "duplicate worker tensor")
            names.add(name)
            if name.endswith(("gate_up_proj.weight", "gate_proj.weight", "up_proj.weight")):
                result[name] = matrix
    return result


def install(root, frame, mlps, world):
    for worker in frame["workers"]:
        rank = worker["rank"]
        source = worker["weights"]
        tensors = worker_tensors(root, source, frame["version"], world, rank)
        for layer, mlp in mlps.items():
            name = f"model.layers.{layer}.mlp."
            layout = source["layout"]
            if layout == "split":
                values = [tensors[name + part + "_proj.weight"] for part in ("gate", "up")]
            else:
                require(layout in ("gate_up", "up_gate"), "unknown projection layout")
                values = tensors[name + "gate_up_proj.weight"].chunk(2, dim=0)
                if layout == "up_gate":
                    values = values[::-1]
            for key, tensor in zip(("gate", "up"), values, strict=True):
                target = getattr(mlp, key + "_proj").weight.chunk(world, dim=0)[rank]
                require(target.shape == tensor.shape and target.dtype == tensor.dtype, "worker dtype or shape")
                require(bool(torch.isfinite(tensor).all()), "nonfinite worker projection")
                target.copy_(tensor)
                require(torch.equal(target.view(torch.uint8), tensor.view(torch.uint8)), "copy readback mismatch")


def call(model, cache, monitor, observer, version, req, tokens):
    state = RequestState(str(req), tokens)
    with monitor.capture():
        past = state.position_offset = cache.search_prefix_match(state.request_id, tokens)
        query = len(tokens) - past
        require(cache.can_store_request_tokens(state, query), "allocation failed")
        complete = cache.count_new_complete_blocks(state, query)
        reads, writes = [[]], [[]]
        cache.extend_read_and_write_indices(state.request_id, past, query, reads, writes)
        ticket = monitor.ticket(state.request_id, reads[0], writes[0])
        reads, writes = monitor.launch(ticket, tokens, version)
        mask = torch.full((query, len(tokens)), float("-inf"), dtype=model.dtype).triu_(past + 1)
        with observer.forward(ticket.request, version):
            out = model(
                input_ids=torch.tensor([tokens[past:]]), position_ids=torch.arange(past, len(tokens))[None, :],
                attention_mask=mask[None, None, :, :], cache=cache, read_index=torch.tensor(reads),
                write_index=torch.tensor(writes), cu_seq_lens_k={ALLOCATOR: torch.tensor([0, len(tokens)])},
                max_length_k={ALLOCATOR: len(tokens)})
        require(bool(torch.isfinite(out.logits).all()), "nonfinite canary output")
        state.position_offset = len(tokens)
        cache.mark_complete_blocks(state, complete)


@torch.inference_mode()
def capture(path, case="good", *, pseudonymize=False):
    require(case in ("good", "bad", "drift"), "unsupported canary case")
    doc = manifest(path)
    torch.manual_seed(181)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    first = doc["layers"][0]
    depth = max(2, doc["layers"][-1]["id"] + 1)
    dtype = {name: t for t, name in TYPES.items()}[first["dtype"]]
    config = LlamaConfig(vocab_size=16, hidden_size=first["width"], intermediate_size=first["intermediate"],
                         num_hidden_layers=depth, num_attention_heads=1, num_key_value_heads=1,
                         max_position_embeddings=64, attn_implementation="eager")
    model = LlamaForCausalLM(config).to(dtype=dtype).eval()
    params = {l["id"]: model.model.layers[l["id"]].mlp for l in doc["layers"]}
    recorder = Recorder(params, doc["world"])
    batch = ContinuousBatchingConfig(num_blocks=6, page_size=4, max_batch_tokens=16, allow_block_sharing=True,
                                     max_memory_percent=0.1)
    cache = PagedAttentionCache(config, batch, torch.device("cpu"), DistributedHelper(None, None), dtype=dtype)
    frames = doc["releases"]
    require(case != "bad" or len(frames) >= 2, "bad requires two or more releases")
    with Monitor(cache, frames[0]["version"], model=model, pseudonymize=pseudonymize) as monitor:
        for i, frame in enumerate(frames):
            last = i == len(frames) - 1
            if i and not (last and case == "bad"):
                with monitor.capture():
                    cache.reset()
            install(path.resolve().parent, frame, params, doc["world"])
            version = frame["version"]
            recorder.mounted(version)
            if i:
                monitor.loaded(version)
            requests = [f"tenant-example-{k}" if pseudonymize else str(k) for k in (100 + 2*i, 101 + 2*i)]
            call(model, cache, monitor, recorder, version, requests[0], [1, 2, 3, 4, 5])
            if last and case == "drift":
                # Same version, same active cache. Change a single live word just before the hit.
                word = params[max(params)].up_proj.weight[-1, -1]
                word.fill_(0 if word.item() else 1)
            call(model, cache, monitor, recorder, version, requests[1], [1, 2, 3, 4, 6])
            for request in requests:
                with monitor.capture():
                    cache.free_blocks(str(request))
    return monitor.export(), recorder.export()


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", choices=("good", "bad", "drift"), default="good")
    p.add_argument("--pseudonymize", action="store_true", help="use opaque per-capture request and token labels")
    args = p.parse_args()
    try:
        audit, bindings = capture(args.manifest, args.case, pseudonymize=args.pseudonymize)
        args.out.mkdir()
        for name, doc in (("audit", audit), ("bindings", bindings)):
            (args.out / (name + ".json")).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(dict(case=args.case, versions=[m["version"] for m in bindings["mounts"]])))
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, AttributeError, IndexError, SafetensorError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
