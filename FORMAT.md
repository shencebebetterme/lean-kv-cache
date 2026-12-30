# Recording a full-attention pool

[English](README.md) · [中文](README.zh-CN.md) · [Worked example](examples/good.json)

The checker consumes a bounded, complete window beginning with an empty pool. Keep the source-order allocation, copy, release, version and execution events. When reducing a longer incident, retain the dependency chain that produced every page in use. Omitting an earlier write can cause a missing-page diagnosis. The replay cannot authenticate a truncated or synthesized capture.

This single-layer example has one two-token page, one channel per K/V row, a single adapter ID and a short synthetic projection snapshot. The two layer-relative K indices 0 and 1 refer to the same token positions as V indices 0 and 1 in the shifted V view. Within the physical block the K rows are 0 and 1 and V rows are 2 and 3.

```json
{
  "schema": "hf-paged-v2",
  "layout": {"page": 2, "layers": 1, "channels": 1, "first": 0, "count": 1,
             "projectionRows": 1, "projectionCols": 1, "vocabSize": 2},
  "releases": [{"version": 3, "gate": [16256], "up": [16384]}],
  "events": [
    {
      "op": "run", "request": 1, "version": 3, "adapter": 0,
      "tokens": [1, 0], "past": 0, "table": [[0, 1]],
      "reads": [0, 1], "writes": [0, 1],
      "fresh": [[3, -2], [1, 4]], "values": [[3, -2], [1, 4]],
      "logits": [-5, 9], "reference": [-5, 9],
      "gate": [[16256]], "up": [[16384]]
    },
    {"op": "free", "request": 1}
  ]
}
```

Save as `trace.json` and run `python3 -S scripts/verify.py trace.json` after `lake build`. Change the first read from 0 to 1 while keeping the tensor rows fixed to trigger `read_index`.

## Header

| Key | Meaning |
|---|---|
| `schema` | Exactly `hf-paged-v2`. Older captures lack independent forward readbacks. Record them again before using this checker. |
| `layout` | Positive page length in tokens, layer count and per-layer K channel count. V has the same channel count. Allocatable physical block IDs occupy `[first, first+count)`. Skip the allocator's trash blocks. The live case has four tokens per page, two layers, four channels, and blocks 2 through 7 inclusive. |
| `layout.projectionRows`, `layout.projectionCols` | Positive dimensions of each layer-0 gate and up matrix, in output-by-input order. Read the actual tensor shape. K/V channel count need not equal input width. |
| `layout.vocabSize` | Positive number of vocabulary entries from the model configuration. Both scores and token IDs are checked against this bound. |
| `releases` | Nonempty catalog in which every version ID is unique and the first entry is active initially. Each entry contains `version`, `gate` and `up`. At installation, flatten each layer-0 matrix to exactly `projectionRows * projectionCols` BF16 words in row-major order. Verify the snapshot's external origin independently. Unused catalog entries are permitted. |
| `events` | Chronological list with at least one `run`. A live request may remain when the window ends. |

## Operations

Each object has `op` and exactly the additional fields below. Event numbers in reports start at zero. A lease is the pair `[physicalBlock, born]`. The wrapper uses **event index plus one** as the generation of newly assigned blocks. A cached, shared or continued block retains its stamp. A private partial copy gets a fresh stamp. A reset preserves the logical clock.

| `op` | Other fields | Meaning |
|---|---|---|
| `run` | Listed below | Execute one request, covering one or more new query tokens in every layer. |
| `fork` | `source`, `target`, `table`, `copies` | Fork a live request to a fresh ID. Share the full pages. Copy the last partial page, if any, into a vacant block. The child table is post-fork. Capture copy pairs as `[sourceBlock, targetBlock]`. |
| `free` | `request` | Release a live request. Incomplete pages with no remaining owners return to the pool. Complete pages remain eligible for lookup. |
| `evict` | none | Forget every unreferenced complete page. Live blocks stay resident. |
| `reset` | none | Reset the empty-of-live-requests pool, including the prefix ledger. |
| `load` | `version` | Require a drained live set and activate a strictly higher catalog version. A load does not silently flush memory in the model. |

## Execution fields

| Key | Capture point |
|---|---|
| `request`, `version`, `adapter` | Integer identity of the consumer. Assign a new adapter ID when adapter contents change. |
| `tokens`, `past` | Entire ordered context **including** the new query. `past` is the number left in cache. A new request may match only whole pages. A continuation must preserve the entire preceding context and table. |
| `table` | Ordered leases after allocation, before the forward pass. There must be one block per complete or partial page, with distinct in-range block IDs. |
| `reads`, `writes` | Indices passed to the full-attention allocator, the same across layers. For logical position i the slot is `table[i // page][0] * (layers * 2 * page) + i % page`. Reads cover all token positions, writes only the suffix starting at `past`. |
| `fresh`, `values` | One row per new token in `fresh`, one per token of the whole context in `values`. Capture actual K/V inputs and returned K/V after writing. Each row concatenates all channels of K then V at layer 0, then K and V at layer 1, and so on. Flatten heads then dimensions. |
| `logits`, `reference` | All `vocabSize` scores for the final query in the paged call and a separate cache-free full-sequence call. Greedy comparison takes the first maximum. |
| `gate`, `up` | Two matrices of unsigned 16-bit words from the live layer-0 linear operators at forward entry. Keep the row boundaries. Each matrix must match the declared dimensions and its active installation snapshot. Copying the catalog into this field destroys the independence of the observations. |

The recorder rounds every numerical observation (other than the BF16 words) to signed units of 10⁻⁵. It uses actual full-attention index reads even at prefill. Other optimizations such as skipping the prefill gather, post-write deduplication that replaces a block ID, or multiple independently laid-out layer groups need a separate contract. Do not synthesize missing observations merely to fit this format.

## Limits and diagnostics

The wire budget is for small, reproducible incidents. The file is UTF-8 JSON up to 4 MiB, with no duplicate keys, trailing data, unknown fields, floats or booleans in integer fields. There are at most 64 events, 32 catalog versions, 32 layers, 128 channels, 128 tokens or block entries per event, and 512 words per numerical row, projection or score vector. The 4,096-unit budget counts projection words, one unit per forward matrix row, table/copy coordinates, tokens, slot indices, K/V values and scores. IDs are in [0, 2³¹), addresses in [0, 2⁶³), signed magnitudes below 2⁴⁰. See [the decoder](scripts/model.py) for exact bounds. Inconsistent but well-typed measurements are replayed as possible semantic violations.

The first failing event number and aggregate counts are checked in Lean, including when rejecting. The CLI also gives a Python diagnosis and, on `version_reuse`, a kernel-checked exposure with request, physical block, allocation generation, stored version and requested version. The `reused` count sums the existing prefix lengths at all calls, including an active request's prior context. It is not a count of prefix-cache lookup hits. A version mismatch takes precedence over a subsequent output discrepancy in the same frame.

On `projection_words`, the certificate includes a kernel-checked witness with request, version, projection, row, column, installed word and observed word. The [stale parameter run](examples/stale.json) changes just one such word. A matrix with incorrect row boundaries instead produces `projection_shape`. Truncating both vocabulary vectors to the same shorter length produces `vocabulary_length`. A token outside the declared vocabulary produces `token_range`.
