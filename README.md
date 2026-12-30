# Lean KV Cache

Which model release wrote the prefix your next request just read? Replay Transformers paged attention on CPU and check each physical block, copy and reuse with Lean 4.

[中文](README.zh-CN.md) · [Deployment guide](DEPLOYMENT.md) · [Recording](scripts/capture.py) · [Safety theorem](KVCache/Replay.lean) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-kv-cache)

> **A request reused four tokens from the previous release. All 36 recorded logits and all 256 gathered K/V coordinates still matched the flushed run. Changing the first token from 1 to 8 exposed a difference in all 12 final logits.**

Two failures deliberately omit cache invalidation in the **caller** of Hugging Face Transformers 5.24.1. A third resets the cache and then restores one stale projection after a successful weight reload. These controlled faults exercise a serving policy requiring exact version isolation. They make no claim that a stock server changes weights in this way.

## Replay offline

From the repository root with the [pinned Lean 4.35.0 toolchain](lean-toolchain) and Python 3.11+ standard library, run

```sh
lake build
python3 -S scripts/verify.py examples/good.json
python3 -S scripts/verify.py examples/alternate.json

# All three counterexamples return 1 after a successful kernel replay
python3 -S scripts/verify.py examples/bad.json
python3 -S scripts/verify.py examples/drift.json
python3 -S scripts/verify.py examples/stale.json
```

The three calls in each recording compute one vocabulary vector apiece, using the last query token. K/V values and logits are rounded to the nearest multiple of 10⁻⁵ after inference. The table counts differing logits against independent cache-free forwards over each full sequence.

| Recording | Last request | Prefix reused | Logit changes | Exit |
|---|---|---:|---:|---:|
| [Baseline](examples/baseline.json) | Keep v7, first token 1 | 4 | 0 / 36 | 0 |
| [Reset](examples/good.json) | Reset, load v8, first token 1 | 0 | 0 / 36 | 0 |
| [Stale page](examples/bad.json) | Load v8 without a reset, first token 1 | 4 | 0 / 36 | 1 |
| [Eviction](examples/alternate.json) | Evict, load v8, first token 8 | 0 | 0 / 36 | 0 |
| [Visible drift](examples/drift.json) | Load v8 without eviction, first token 8 | 4 | 12 / 36 | 1 |
| [Stale weight](examples/stale.json) | Reset, load v8, restore v7 up projection, first token 1 | 0 | 0 / 36 | 1 |

All six recordings have zero changes in greedy token choice relative to their own uncached references. [The contrast proofs](tests/observations.lean.in) show that even the release snapshots, runtime projection matrices, request identities, tokens, physical read indices, returned tensors and scores together cannot characterize this policy. The timing of writes, copies and invalidations matters.

## Catch a stale weight after a correct cache reset

In the [stale weight recording](examples/stale.json), the caller resets the cache and installs v8. After recording that installation it copies the old up projection back into the paged model. Request 12 recomputes every token. All 36 logits still match the independent cache-free model with the intended weights. The CLI reports `projection_words` at event 7. The installed word at `up[4,1]` was `15944`, but the operator saw `16072`. The kernel proves that this **one word** is the only difference from [the passing run](examples/good.json), and that no rule omitting forward readbacks can classify every trace.

The recorder reads each gate and up parameter at installation and uses PyTorch forward pre-hooks to read it again at every layer-0 linear call. Each live matrix has 8 rows and 4 columns. The model executes in float64. Each observed projection converts exactly to BF16 and back, which the recorder checks before exporting its 16-bit words. A separate model performs uncached reference calls and the recorder checks its projection readbacks against each intended release. Truncating both score vectors to the same shorter length fails the vocabulary check.

## Locate the first stale read

In [the masked failure](examples/bad.json), the CLI reports `reason = "version_reuse"`, `firstBad = 6`, `detail.block = 7`, `detail.stored = 7` and `detail.requested = 8`. Request 12 hits logical page 0. Its layer-relative offsets are 112–115. With four tokens per page and two layers, block 7 starts at 7 × 4 × 2 × 2 = 112. The layer-0 K/V and layer-1 K/V views add offsets 0, 4, 8 and 12.

| Event, starting at zero | Actual operation |
|---|---|
| 0 | Request 10 writes five tokens to blocks 7 and 6. Both allocations have generation 1. |
| 1 | Request 11 forks. It shares completed block 7 and copies the partial block 6 into private block 5. |
| 2 | The child appends one token at offset 81 and reads its private tail at 80–81. |
| 3–4 | Both requests finish. Block 7 remains initialized and eligible for prefix matching. |
| 5 | The caller loads v8 of the layer-0 gate and up projections without clearing the cache. |
| 6 | The prefix lookup returns the four v7 tokens. Request 12 writes only the new token, at offset 96 in a new generation of block 6. |
| 7 | Request 12 finishes. |

The [reset trial](examples/good.json) clears the pool before loading v8. It reuses the **same block IDs and read indices**, with new generations and fresh values. For this profile, drain live requests and call `reset()` at a version boundary, or evict all cached blocks after draining. Recompute the prefix before accepting the next incremental request.

### Why the change can be invisible

The [recorder](scripts/capture.py) runs a deterministic two-layer `LlamaForCausalLM` with nontrivial projections, width 4, MLP width 8, one head, 12 vocabulary entries and no downloaded model. Only coordinate [4, 1] of both the gate and up matrices changes between releases. The BF16 projection words match the two trainer snapshots of [lean-weight-sync](https://github.com/shencebebetterme/lean-weight-sync). These are separate executions.

The embedding and the layer-0 attention output projection leave coordinate 1 of the MLP input at zero for tokens 1–7. On this prompt the changed weights have no effect. Token 8 activates that coordinate. The first changed final score in the drift trial is 0.77940, versus the reference 0.77724. Lean checks the supplied integer observations and the cache history. The causal explanation relies on the recorded model construction and the CPU execution.

## Issue and verify certificates

```sh
out=$(mktemp -d)
python3 -S scripts/verify.py examples/baseline.json --write "$out/Baseline.lean"
python3 -S scripts/verify.py examples/baseline.json --verify "$out/Baseline.lean"
# Rejection proofs retain exit 1 on both commands
python3 -S scripts/verify.py examples/bad.json --write "$out/Stale.lean"
python3 -S scripts/verify.py examples/bad.json --verify "$out/Stale.lean"
```

Exit 0 means an accepted trace. Exit 1 means a verified violation. Exit 2 signals an invalid recording, proof mismatch, file error or failed tool run. `verified: true` applies to the replay on either exit 0 or 1. `--write` requires a new path. The [verifier](scripts/verify.py) hashes the exact input bytes, regenerates a typed Lean program and runs `lean --trust=0` on that fresh source only. Even whitespace changes invalidate an existing proof. This external byte binding does not authenticate the producer.

## What Lean establishes

The check is equivalent to [`Valid`](KVCache/Replay.lean), which requires the step policy at **every** possible cut of the event list. Acceptance invokes `KVCache.sound`. Rejection refutes the same proposition by `KVCache.complete`. A cross-version failure also carries a second refutation from the concrete exposure alone.

| Source | Result |
|---|---|
| [Model](KVCache/Model.lean) and [Policy](KVCache/Policy.lean) | A shared page must carry the same release, adapter, full causal prefix and observed K/V rows. Private appends, lease generations, table widths, unique IDs, read/write indices and complete reference vectors are checked. |
| [Replay](KVCache/Replay.lean) | `Valid.first_write` proves that a new block was vacant with the current allocation generation. `Valid.forward` matches the actual call to a catalog entry. `Valid.vocabulary` gives equal scores at every in-range vocabulary index. |
| [Provenance](KVCache/Provenance.lean) | `Valid.writer_weights` traces a page through copies to a preceding writer with identical gate and up matrices, including row boundaries. `Valid.cold_after_load` derives zero past length for a run immediately after a strict version increase. This follows from a pool invariant, without demanding a specific flush event. |
| [Address](KVCache/Address.lean) | `Layout.Table.no_alias` proves address injectivity across positions and K/V lanes. `Valid.history_disjoint` separates any recorded fresh write from every read of the prior context. |
| [Measurements](KVCache/Measurements.lean) | `Valid.isolation` rules out contradictory versions at any exposed reuse. `Valid.integrity` rules out a mismatch between installation and forward words. Either contradiction alone refutes validity. Counts include all frames, including any after the first fault. |

The model covers one full-attention group, serial operations, whole-page prefix sharing and eager private tail copies on fork. Trust the recorder, JSON decoding, event order, initial empty pool, release and adapter identities, snapshots, uncached references, and fidelity of the CPU observations. The proof covers this history. It does not certify floating-point kernels, model quality, the release labels themselves, hidden memory operations, GPU races, sliding windows, quantized KV, speculative rollback or continuous-batching scheduling. The capture uses adapter 0. A synthetic mutation tests adapter isolation.

The release catalog can include versions unused during this window. A mislabeled installation and a matching forward readback can agree locally. Check the actual sequence of consumed versions, model dimensions and catalog words against the trainer when linking separate runs. The two layer-0 projections cover only part of the model.

## Record a new run

The optional integration runs on a CPU. We tested Linux x86-64 and Python 3.13. It instantiates the upstream [paged cache](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/continuous_batching/cache.py), [full-attention allocator](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/continuous_batching/cache_allocators/full_attention.py) and [Llama](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/llama/modeling_llama.py). The wrapper records each layer's actual inputs and returns from `PagedAttentionCache.update`. Prefix lookup, fork planning and copies, allocation, freeing, eviction and reset run through the package's own methods. The caller supplies the short request schedule and causal mask. No server, training job or model download is required.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
out=$(mktemp -d)
.venv/bin/python scripts/capture.py "$out/traces"

# Offline kernel, CLI, malformed input and counterexample tests
./scripts/check.sh
# Also recapture the six original traces, seven pairs and mixed-layout deployments
PYTHON=.venv/bin/python ./scripts/check.sh --framework
```

To bring a different execution, emit a [bounded JSON recording](FORMAT.md) and run the same checker. Use coherent snapshots of all operations in the window. A history starting from a warm pool needs the earlier writes as well.

## Check an actual deployment window

The [deployment guide](DEPLOYMENT.md) covers two paths. Choose a small run with complete K/V payloads and a second physical witness, or monitor selected layers in an existing eager HF model without exporting parameter bytes, K/V values or logits. Both replay offline.

```sh
lake build
d=examples/external/good
python3 -S scripts/verify_external.py "$d/cache.json" "$d/audit.json"
d=examples/deployment/large
python3 -S scripts/verify_external.py --physical "$d/audit.json" --bindings "$d/bindings.json"
```

**A complete upper-layer trace can miss a bad read.** In the [alias experiment](examples/external/alias), the V gather for request 11 takes row 108 from its still-live parent instead of row 92 from its private copy. In the [address reuse experiment](examples/external/aba), request 13 submits a queued page from generation 1 after the same block has been reallocated at generation 8. Both `cache.json` files are byte-identical to the healthy run. The [ATen and allocator monitor](scripts/hf_monitor.py) distinguishes both executions. [Lean proves](tests/physical.lean.in) that the upper trace alone cannot decide the joint property.

A [native-precision CPU canary](scripts/capture_deployment.py) also loads `weight-sync-release-v1` worker snapshots in split and fused layouts. The large example exercises two releases of one BF16 layer with two 14,336 × 4,096 projections and four logical partitions. The [operator hooks](scripts/mount_observer.py) reread every selected matrix. [`Deployed.reuse`](KVCache/Delivery.lean) finds a preceding writer under the same version and adapter with the same recorded projection identities. The [same-version drift](examples/deployment/drift) case fails on one up-projection partition despite an unchanged cache history and installation record. Trust the instrumentation and digest computation. Check training origin and worker publication separately.
