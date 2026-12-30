# Verifying a paged cache across model releases

[中文](DEPLOYMENT.zh-CN.md) · [Install pinned packages](README.md#record-a-new-run) · [Upper trace format](FORMAT.md) · [Live adapter](scripts/hf_monitor.py) · [Worker canary](scripts/capture_deployment.py)

Start before the first allocation, preserve all transactions through the incident and drain live requests before installing the next release. For a planned upgrade, reset the drained cache or evict cached pages, then exercise a cold run followed by a second live request sharing a prefix. A hit on a prior release fails even if every observed score is unchanged. The policy permits old pages to remain unused.

## Pick the evidence you can collect

| Inputs to [verify_external.py](scripts/verify_external.py) | What acceptance establishes | Lean object and theorem in namespace `Replay` |
|---|---|---|
| `cache.json audit.json` | Complete bounded v2 payload and score replay, physical safety, exact agreement on all ordered operations | `sample : KVCache.Trace`, `audit : KVCache.Audit`, `good : KVCache.Isolated sample audit` or its negation `bad` |
| `--physical audit.json` | Physical pool, request and transfer checks with version and adapter labels | `safe : audit.Safe` or `poolRefuted` |
| `--physical audit.json --bindings bindings.json` | Physical safety plus exact ordered mount and per-forward identities for every selected layer | `bindings : KVCache.Bindings`, `bound : KVCache.Deployed audit bindings` or `unbound` |

With Lean 4.35.0 and Python 3.11+ only, verify an existing canary from the repository root.

```sh
lake build
out=$(mktemp -d)
d=examples/deployment/large
python3 -S scripts/verify_external.py --physical "$d/audit.json" --bindings "$d/bindings.json" --write "$out/Pool.lean"
python3 -S scripts/verify_external.py --physical "$d/audit.json" --bindings "$d/bindings.json" --verify "$out/Pool.lean"

# This recorded incident returns 1 with a verified counterexample
d=examples/external/aba
python3 -S scripts/verify_external.py "$d/cache.json" "$d/audit.json" --write "$out/Expired.lean"
```

Exit 0 means acceptance and exit 1 means a kernel-verified violation. Exit 2 covers malformed inputs, a certificate mismatch and tooling failures. Only 0 should pass a release gate. `--write` requires a new file. `--verify` byte-compares an existing file to regenerated code before running only the fresh code with `lean --trust=0`. The SHA-256 headers cover every input byte. They do not authenticate the producer. In paired mode, `result` or `refuted` still refers to the original v2 property alone. Check `good` or `bad` for the joint verdict. The two modes over three files can be run separately using the **same** audit bytes.

## Replay a worker publication

Install the optional CPU environment from the README. The script below generates local synthetic, stamped safetensors, including a trainer snapshot and separate files for four ranks. Replace the manifest with the one from your [WeightSync publication](https://github.com/shencebebetterme/lean-weight-sync). The canary consumes only the worker projection snapshots. Check trainer-to-worker equality, rank acknowledgement, publisher labels, schedule and probe evidence with WeightSync.

```sh
out=$(mktemp -d)
.venv/bin/python scripts/fixture_release.py "$out/files"
.venv/bin/python scripts/capture_deployment.py "$out/files/release.json" --out "$out/run"
python3 -S scripts/verify_external.py --physical "$out/run/audit.json" --bindings "$out/run/bindings.json"

# Independent recapture of the 14,336 x 4,096 BF16 projections
.venv/bin/python tests/live.py --large
```

The default fixture covers two F16 layers, each with 384 × 128 gate and up matrices. The `--large` option to [fixture_release.py](scripts/fixture_release.py) covers one BF16 layer. It writes about 896 MiB of files and needs several GiB of available CPU memory during replay. The larger test transfers 234,881,024 projection words over the two releases. Both fixtures use versions 41 and 55, synthetic prompts, a real two-layer Llama and four equal row partitions. Unselected parameters come from seeded model initialization. A single CPU model consumes the assembled slices. This test exercises the imported tensors and cache path independently of a live distributed process group.

The [consumer](scripts/capture_deployment.py) checks each relative file's SHA-256, optional `weight_sync` stamp, worker acknowledgements, coverage by ordered ranks, dtype, shape and a byte readback after loading. The normalized release manifest uses `format = weight-sync-release-v1`, `world`, ordered `layers` with `id,width,intermediate,dtype` and a `releases` list. For each `version`, supply `workers` with `rank,ack,weights`. Each `weights` object has a `layout` and a list of `files` with `path,sha256`. For layer L, `split` uses `model.layers.L.mlp.{gate,up}_proj.weight`. The two fused layouts use `model.layers.L.mlp.gate_up_proj.weight`, with gate rows first for `gate_up` and up rows first for `up_gate`. Equal contiguous row slices are assembled in ascending rank order.

The synthetic runner supports up to 11 releases, ranks 0 through 31, selected layers within the first eight, homogeneous F16, BF16 or F32 matrices, even hidden width 2–8,192 and intermediate height 1–32,768 divisible by TP size. Limits include 512 MiB of files per worker per release, 16 files per worker and 768 × 2²⁰ attention and MLP matrix elements for the seeded model. Use the in-process adapter below to observe existing models independently of these fixture limits.

| [Deployment recordings](examples/deployment) | Physical result | Mount result |
|---|---|---|
| `good`, `large` | Two cold runs and two subsequent four-token hits pass | All selected bytes were reread and their identities agree |
| `bad` | Omitting the last reset lets request 102 reuse block 7 from version 41 after version 55 is loaded | Passes |
| `drift` | Exactly the healthy history | After mounting version 55, the last word of layer 1 up changes before request 103. The mismatch is localized to partition 3 |

Use `--case bad` or `--case drift` on the **synthetic** runner to reproduce each failure. `--pseudonymize` exercises per-window relabeling of request, token and adapter IDs.

## Replay a complete bounded canary

```sh
out=$(mktemp -d)
.venv/bin/python scripts/capture_external.py --releases examples/external/releases.json --out "$out/cases" --case all
d="$out/cases/good"
python3 -S scripts/verify_external.py "$d/cache.json" "$d/audit.json"
python3 -S scripts/verify_external.py --physical "$d/audit.json" --bindings "$d/bindings.json"
```

Supply [the compact catalog](examples/external/releases.json) with exactly `projectionRows=8`, `projectionCols=4` and two strictly increasing `releases`. Each has `version` and 32 unsigned 16-bit row-major BF16 words for each of `gate` and `up`. Inputs must decode to finite values and keep recorded scores within the [v2 limits](FORMAT.md). Alternatively, use `--trainer PATH` to read layer 0 from two split BF16 trainer snapshots of this shape, each spread over at most two files. To test the joint handoff, supply matrices reconstructed from measured worker shards to `--releases` and compare them against an independently verified trainer publication.

Request 10 writes five tokens. Request 11 forks, copies its partial tail and appends a sixth token. Both are released. After the next installation, request 12 consumes five tokens and request 13 reuses its first four while 12 is still live. The complete runs observe 48 final-token logits and compare each to a cold model on the same input. The canary loads BF16 words losslessly into float64 and rereads both projections at each operator. Evidence comes from these executions with controlled caller or dispatch faults.

| [Paired recordings](examples/external) | Observation |
|---|---|
| `good`, `evict` | Reset or eviction after drain, 84 physical read rows, 48 write rows, one physical copy pair |
| `pending` | Stops after freeing request 12. Locally safe, with no evidence for request 13 |
| `bad` | No reset. Request 12 hits block 7, born at event 1 under version 7, after installing version 8. All recorded scores match |
| `stale` | Reset succeeds, then the live up word at zero-based [4, 1] reverts to 16072 from 15944. Requires different words there across releases |
| `alias` | The layer-1 V gather for request 11 reads row 108 of its parent's block instead of 92 of its private copy. The copied data still agree |
| `aba` | A queued prefix from generation 1 is reused at request 13. Block 7 has been reassigned in generation 8. All address numbers still agree |

In `aba` and `alias` the entire upper recording is byte-identical to `good`. [Concrete Lean results](tests/physical.lean.in) show why neither that file alone nor the physical recording with tickets erased can decide the corresponding safety property. The same tests show why installation snapshots alone cannot replace forward readbacks.

## Instrument an existing eager worker

Use a dedicated, serialized canary or maintenance window. The [monitor](scripts/hf_monitor.py) temporarily wraps methods on one cache instance and intercepts ATen dispatch in the calling thread. The [recorder](scripts/mount_observer.py) reads every selected gate and up weight at installation and at the corresponding linear operator's pre-hook. These reads can synchronize accelerators and add substantial latency. CPU execution is tested. Keep parameters immutable while recording each tensor and forward.

Put `scripts` on `PYTHONPATH`. In this excerpt `cache` is an empty Transformers 5.24.1 `PagedAttentionCache`, `model` an eager Llama already containing the first release, and `call` the complete single-request implementation from [capture_deployment.py](scripts/capture_deployment.py). The application supplies `install_next_release`, numeric versions and two prompts in vocabulary with a common full page followed by a distinct suffix.

```python
from hf_monitor import Monitor
from mount_observer import Recorder
from capture_deployment import call
import torch

layers = {i: layer.mlp for i, layer in enumerate(model.model.layers)}
weights = Recorder(layers, world=4)
with torch.inference_mode(), Monitor(cache, first, model=model, pseudonymize=True) as pool:
    weights.mounted(first)
    call(model, cache, pool, weights, first, "old", prompt_a)
    with pool.capture():
        cache.free_blocks("old")
    with pool.capture():
        cache.reset()
    install_next_release()
    weights.mounted(second)
    pool.loaded(second)
    call(model, cache, pool, weights, second, "cold", prompt_a)
    call(model, cache, pool, weights, second, "hit", prompt_b)
    for req in ("cold", "hit"):
        with pool.capture():
            cache.free_blocks(req)
audit, bindings = pool.export(), weights.export()
```

When integrating a different request loop, observe these boundaries.

1. Open one `with pool.capture()` per complete transaction. Probe a fresh request with `cache.search_prefix_match` even on a miss. Allocate, prepare indices and execute the forward inside the transaction. Omit the probe for a continuation.
2. Immediately after the indices are built, attach `ticket = pool.ticket(request_id, read[0], write[0])` to the queued work. Preserve the immutable object. Reconstructing it at execution would hide an expired generation. Pass the result of `read, write = pool.launch(ticket, all_tokens, version, adapter)` to the forward. With `model=model`, the pre-hook checks the real input suffix, positions and cache against the recorded call.
3. Wrap the model call with `with weights.forward(ticket.request, version)`. Register newly completed pages before leaving the pool transaction. Wrap a fork and its full cache copy in one separate transaction. Free, reset and eviction each have their own transaction. Record an installation via `weights.mounted(v)` and `pool.loaded(v)` outside those transactions. An interrupted monitor cannot be exported.
4. Serialize the two returned dictionaries as UTF-8 JSON. Use a trusted path to move the evidence. With `pseudonymize=True`, request strings, token IDs and adapter labels are independently mapped to integers by first occurrence. The maps are cleared on exit. Equality patterns, lengths, versions, addresses, ranks and weight digests remain visible. Treat the evidence as sensitive. Paired mode requires the same labels in both files.

The supported profile has one full-attention allocator, whole-page prefix matching, one request per forward, multiple live requests, serialized calls, eager copy-on-write of partial tails and full K/V gathers even on prefill. Inference on a fast path that omits gathers, batches multiple sequences, merges duplicate pages during registration, uses a custom kernel, bypasses caching on release, or mutates the pool outside the monitored transactions needs a separate adapter and specification.

## Evidence formats

Use exact keys. Event and lane indices start at zero. Each input is a regular UTF-8 JSON file of at most 4 MiB. Duplicate keys, unknown fields, booleans in numeric fields, floats and nonfinite values are rejected. Numeric labels and block IDs are unsigned through 2³¹−1. Physical row numbers are unsigned through 2⁶³−1. Export a bounded complete window. Oversized evidence or a failed Lean run produces no verdict.

### [hf-pool-v1](examples/external/good/audit.json)

The root has `schema`, `geometry`, `initial` (installed version), and 1–64 ordered `steps` including at least one forward. Geometry consists of `page` and `layers` in 1–128 and `first,count` for the nonempty allocatable block interval. Each step has the following fields.

| Field | Observation |
|---|---|
| `event` | One `op`. A `run` records `request,version,adapter,tokens,past,table`. A `fork` records `source,target,table,copies`. A `free` has `request`, a `load` has `version`, `reset` and `evict` have no other keys. Table entries are `[block,born]`. The generation is the one-based index of the step that received a fresh grant. The clock continues across resets |
| `granted`, `returned` | Physical block IDs measured from pool calls. A pool reset invalidates all outstanding grants. Returns are compared as multisets |
| `acquired`, `lookup` | Ordered IDs acquired in the sharing ledger and raw prefix probe result. Use `[]` for a miss and `null` when there was no probe |
| `copies` | Actual block pairs `[source,target]` at the underlying byte-view copy. The fork event carries the separate copy plan |
| `ticket` | Generation table retained at index preparation. Empty outside a forward |
| `lanes` | Objects with `reads,writes`, in K0, V0, K1, V1 order. Empty outside a forward. For lane j and offset t in block b the row is `(b * (2 * layers) + j) * page + t`. Observed rows include the storage offset of each shifted view. Reads cover all tokens, writes only the suffix |
| `snapshot` | Post-operation `live` pairs of request and ordered block list, full `registered` IDs, idle full `cached` IDs and `shared` pairs of block and reader count greater than one. Outer order is immaterial, duplicates count |

The [validator](scripts/pool_model.py) allows 1–256 token labels per run, up to 256 lanes, 256 rows per direction, 64 live requests, 128 entries per block or pair list and 32,768 cells across the bounded observations. The monitor observes the pool, ledger and actual ATen `index_copy_` and `index_select` calls separately. It uses storage addresses only inside the process.

### [hf-mount-v1](examples/deployment/good/bindings.json)

The root has `schema`, `mounts` and `forwards`. Each mount has `version,layers`, beginning at `initial` and continuing once per load. A forward adds `request` and follows run order exactly, including repeated requests. The same sorted nonempty selection of layers must be measured on every call. Each entry has `layer,dtype,width,intermediate,gateSha256,upSha256,digest,shards`. Each shard has `rank,gateSha256,upSha256`. The [validator](scripts/binding_model.py) allows 64 records per list, 128 layers per record, 128 ranks per layer, 4,096 total layer and shard stamps. Rank order is contiguous from zero.

Matrix and shard hashes are lowercase SHA-256 hex over logical contiguous row-major bytes, little-endian, in `BF16`, `F16` or `F32`. The combined hash uses the WeightSync format.

```python
digest = sha256(
    b"weight-sync-layer-v1\0" + dtype.encode("ascii") + b"\0" +
    struct.pack("<QQ", intermediate, width) +
    bytes.fromhex(gateSha256) + bytes.fromhex(upSha256)
).hexdigest()
```

The recorder slices host transfers into row groups of about 4 MiB. The local MLP is partitioned logically, so the per-rank labels need independent comparison to the actual worker shards. Join `bindings.coverage` in mount and layer order against the entire publisher coverage. Compare versions, layer IDs, shapes, scalar types, whole hashes, worker digest, world size and rank labels. Check the required request schedule and scope separately. Hashes are represented as big-endian hexadecimal natural-number literals in Lean.

## What to trust

[Audit](KVCache/Audit.lean) proves a checker equivalence over every cut. [Allocation provenance](KVCache/Grants.lean) and [lifetime](KVCache/Lifetime.lean) prove that a submitted hit comes from a grant that survived every intervening event, postdates every earlier return at that address and uses a whole page when another live request shares it. [Delivery](KVCache/Delivery.lean) proves prior-writer and address results including noninterference of new writes with reads of old tokens. The joint result connects the writer and reader to equal recorded operator identities. [Signals](KVCache/Signals.lean) supplies kernel-checkable counters and direct contradictions for selected incidents.

Trust the bounded recording, version and adapter announcements, transaction order, initial pool state, tensor snapshots, byte hashing, digest interpretation, and JSON-to-Lean conversion. Local acceptance covers the recorded window, selected projections and observed transfers. A coordinated omission, a consistently mislabeled model, changes to unobserved layers or other parameters, or a missing future request can escape this local check. There is no proof here of hash computation or injectivity, floating-point accuracy, hidden memory accesses, GPU races, full-model identity, causal-mask correctness or service-wide behavior. Use publication and schedule checks as separate release conditions.
