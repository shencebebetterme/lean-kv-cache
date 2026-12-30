"""Decode a bounded HF paged cache trace, replay its addresses and emit Lean."""
from __future__ import annotations


from verify import array, fields, integer, require

ID = 2**31 - 1
LIMIT = 2**40 - 1
LAYOUT = ("page", "layers", "channels", "first", "count", "projectionRows", "projectionCols", "vocabSize")
RUN = ("op", "request", "version", "adapter", "tokens", "past", "table", "reads",
       "writes", "values", "fresh", "logits", "reference", "gate", "up")
PROJECTIONS = ("gate", "up")


def nat(x):
    return integer(x, 0, ID)


def numbers(items, lo=0, hi=ID, least=0, most=128):
    for x in array(items, least, most):
        integer(x, lo, hi)


def pairs(items):
    for pair in array(items, 0, 128):
        numbers(pair, least=2, most=2)


def validate(doc):
    fields(doc, "schema", "layout", "releases", "events")
    require(doc["schema"] == "hf-paged-v2", "unsupported record schema")
    layout = fields(doc["layout"], *LAYOUT)
    integer(layout["page"], 1, 128)
    integer(layout["layers"], 1, 32)
    integer(layout["channels"], 1, 128)
    nat(layout["first"])
    integer(layout["count"], 1, ID)
    for key in ("projectionRows", "projectionCols", "vocabSize"):
        integer(layout[key], 1, 512)
    size = layout["projectionRows"] * layout["projectionCols"]
    words = frames = 0
    versions = set()
    for release in array(doc["releases"], 1, 32):
        fields(release, "version", "gate", "up")
        ver = nat(release["version"])
        require(ver not in versions, "ambiguous release")
        versions.add(ver)
        for name in PROJECTIONS:
            numbers(release[name], 0, 65535, 1, 512)
            require(len(release[name]) == size, "catalog projection size")
            words += len(release[name])
    for event in array(doc["events"], 1, 64):
        require(type(event) is dict and type(event.get("op")) is str, "missing operation")
        match event["op"]:
            case "run":
                frames += 1
                fields(event, *RUN)
                for key in ["request", "version", "adapter"]:
                    nat(event[key])
                integer(event["past"], 0, 128)
                numbers(event["tokens"], least=1)
                pairs(event["table"])
                for key in ["reads", "writes"]:
                    numbers(event[key], hi=2**63 - 1)
                for key in ["values", "fresh"]:
                    for row in array(event[key], 0, 128):
                        numbers(row, -LIMIT, LIMIT, 0, 512)
                        words += len(row)
                for key in ["logits", "reference"]:
                    numbers(event[key], -LIMIT, LIMIT, 1, 512)
                    words += len(event[key])
                require(len(event["logits"]) == len(event["reference"]), "incomparable logits")
                for name in PROJECTIONS:
                    used = 0
                    for row in array(event[name], maximum=512):
                        numbers(row, 0, 65535, 0, 512)
                        used += len(row)
                    require(used <= 512, "forward projection size")
                    words += used + len(event[name])
                words += len(event["tokens"]) + len(event["reads"]) + len(event["writes"])
                words += 2 * len(event["table"])
            case "fork":
                fields(event, "op", "source", "target", "table", "copies")
                nat(event["source"])
                nat(event["target"])
                pairs(event["table"])
                pairs(event["copies"])
                words += 2 * (len(event["table"]) + len(event["copies"]))
            case "free":
                fields(event, "op", "request")
                nat(event["request"])
            case "reset" | "evict":
                fields(event, "op")
            case "load":
                fields(event, "op", "version")
                nat(event["version"])
            case _:
                raise ValueError("unknown operation")
        require(words <= 4096, "trace exceeds the 4096-scalar certificate budget")
    require(frames > 0, "no model calls")


class Fault(Exception):
    def __init__(self, reason, **detail):
        super().__init__(reason)
        self.detail = detail


def expect(condition, reason, **detail):
    if not condition:
        raise Fault(reason, **detail)


def owned(requests):
    return {b for f in requests.values() for b, _ in f["table"]}


class Pool:
    """Mutable reference implementation. Lean reconstructs immutable prefixes."""

    def __init__(self, doc):
        c = doc["layout"]
        self.width = 2 * c["layers"] * c["channels"]
        self.page = c["page"]
        self.stride = 2 * c["layers"] * self.page
        self.range = range(c["first"], c["first"] + c["count"])
        self.versions = [r["version"] for r in doc["releases"]]
        self.catalog = {r["version"]: r for r in doc["releases"]}
        self.rows, self.cols = c["projectionRows"], c["projectionCols"]
        self.vocab = c["vocabSize"]
        self.model = self.versions[0]
        self.live = {}
        self.pool = {}

    def blocks(self, tokens):
        return (tokens + self.page - 1) // self.page

    def table(self, table, n):
        expect(len(table) == self.blocks(n), "table_length")
        ids = {b for b, _ in table}
        expect(len(ids) == len(table), "duplicate_block")
        expect(all(b in self.range for b in ids), "reserved_or_outside")

    def vacant(self, block, born, clock):
        expect(block not in self.pool, "occupied_block", block=block)
        expect(born == clock, "wrong_allocation", block=block, born=born, expected=clock)

    def run(self, f, clock):
        req, past = f["request"], f["past"]
        tokens, table = f["tokens"], f["table"]
        expect(f["version"] == self.model, "unpublished_version")
        expect(past < len(tokens), "no_new_token")
        expect(all(x < self.vocab for x in tokens), "token_range")
        expect(len(f["logits"]) == self.vocab, "vocabulary_length",
               expected=self.vocab, found=len(f["logits"]))
        for name in PROJECTIONS:
            matrix = f[name]
            expect(len(matrix) == self.rows and all(len(row) == self.cols for row in matrix),
                   "projection_shape", projection=name)
            installed = self.catalog[self.model][name]
            for i, row in enumerate(matrix):
                for j, observed in enumerate(row):
                    x = installed[i * self.cols + j]
                    expect(x == observed, "projection_words", request=req, version=self.model,
                           projection=name, row=i, col=j, installed=x, observed=observed)
        self.table(table, len(tokens))
        if req in self.live:
            old = self.live[req]
            expect(old["version"] == f["version"] and old["adapter"] == f["adapter"]
                   and len(old["tokens"]) == past and old["tokens"] == tokens[:past]
                   and old["table"] == table[:self.blocks(past)]
                   and old["values"] == f["values"][:past], "continuation")
        else:
            expect(past % self.page == 0, "partial_prefix_hit")
        for k, (b, born) in enumerate(table):
            start = k * self.page
            if start >= past:
                self.vacant(b, born, clock)
                continue
            end = min(start + self.page, past)
            expect(b in self.pool, "missing_block", block=b)
            page = self.pool[b]
            expect(page["born"] == born, "stale_lease", block=b, born=born, stored=page["born"])
            expect(page["version"] == f["version"], "version_reuse", request=req, logical=k, block=b,
                   born=born, stored=page["version"], requested=f["version"])
            expect(page["adapter"] == f["adapter"], "adapter_reuse", block=b)
            expect(page["tokens"] == tokens[:end], "causal_prefix", block=b)
            expect(page["values"] == f["values"][start:end], "page_payload", block=b)
            if end < start + self.page:
                others = {r: v for r, v in self.live.items() if r != req}
                expect(b not in owned(others), "shared_append", block=b)
        slots = [table[i // self.page][0] * self.stride + i % self.page for i in range(len(tokens))]
        expect(f["reads"] == slots, "read_index")
        expect(f["writes"] == slots[past:], "write_index")
        expect(len(f["values"]) == len(tokens)
               and all(len(row) == self.width for row in f["values"]), "kv_shape")
        expect(f["fresh"] == f["values"][past:], "fresh_payload")
        expect(f["logits"] == f["reference"], "reference_logits")
        for k, (b, born) in enumerate(table):
            start = k * self.page
            end = start + self.page
            if end > past:
                self.pool[b] = dict(born=born, version=self.model, adapter=f["adapter"],
                                    tokens=tokens[:end], values=f["values"][start:end])
        self.live[req] = f

    def fork(self, event, clock):
        src, dst = event["source"], event["target"]
        expect(src in self.live and dst not in self.live, "fork_requests")
        parent = self.live[src]
        n = len(parent["tokens"])
        table = event["table"]
        self.table(table, n)
        full = n // self.page
        expect(table[:full] == parent["table"][:full], "fork_shared")
        expected = []
        for (b, born), (old, _) in zip(table[full:], parent["table"][full:], strict=True):
            self.vacant(b, born, clock)
            expected.append([old, b])
        expect(event["copies"] == expected, "fork_copy")
        for old, new in expected:
            self.pool[new] = dict(self.pool[old], born=clock)
        self.live[dst] = dict(parent, request=dst, table=table)

    def apply(self, event, clock):
        match event["op"]:
            case "run":
                self.run(event, clock)
            case "fork":
                self.fork(event, clock)
            case "free":
                expect(event["request"] in self.live, "unknown_request")
                del self.live[event["request"]]
                active = owned(self.live)
                self.pool = {b: p for b, p in self.pool.items()
                             if b in active or len(p["values"]) == self.page}
            case "evict":
                active = owned(self.live)
                self.pool = {b: p for b, p in self.pool.items() if b in active}
            case "reset":
                expect(not self.live, "live_reset")
                self.pool.clear()
            case "load":
                expect(not self.live and self.model < event["version"] and event["version"] in self.versions,
                       "invalid_load")
                self.model = event["version"]


def counts(doc):
    frames = [e for e in doc["events"] if e["op"] == "run"]

    def best(values):
        return values.index(max(values))

    return dict(frames=len(frames), reads=sum(len(f["reads"]) for f in frames),
                writes=sum(len(f["writes"]) for f in frames), reused=sum(f["past"] for f in frames),
                logits=sum(len(f["logits"]) for f in frames),
                logitChanges=sum(x != y for f in frames for x, y in zip(f["logits"], f["reference"], strict=True)),
                greedyChanges=sum(best(f["logits"]) != best(f["reference"]) for f in frames))


def audit(doc):
    pool = Pool(doc)
    for i, event in enumerate(doc["events"]):
        try:
            pool.apply(event, i + 1)
        except Fault as failure:
            return dict(accepted=False, firstBad=i, reason=str(failure), detail=failure.detail, **counts(doc))
    return dict(accepted=True, firstBad=None, reason=None, detail={}, **counts(doc))


# All literals below are produced after strict schema validation. No input
# filename, arbitrary JSON text or user-chosen identifier enters Lean.
def record(*parts):
    return "⟨" + ", ".join(map(str, parts)) + "⟩"


def sequence(items):
    return "[" + ", ".join(items) + "]"


def leases(table):
    return sequence(record(*p) for p in table)


def literal(e):
    match e["op"]:
        case "run":
            view = record(e["request"], e["version"], e["adapter"], e["tokens"],
                          leases(e["table"]), e["values"])
            return ".run " + record(view, e["past"], e["reads"], e["writes"], e["fresh"],
                                    e["logits"], e["reference"], e["gate"], e["up"])
        case "fork":
            copies = sequence(f"({s}, {d})" for s, d in e["copies"])
            return f'.fork {e["source"]} {e["target"]} {leases(e["table"])} {copies}'
        case "free":
            return f'.free {e["request"]}'
        case "load":
            return f'.load {e["version"]}'
        case "evict":
            return ".evict"
        case "reset":
            return ".reset"
        case _:
            raise ValueError("unknown operation")


def issue(data):
    validate(data)
    report = audit(data)
    layout = record(*(data["layout"][k] for k in LAYOUT))
    versions = sequence(record(r["version"], r["gate"], r["up"]) for r in data["releases"])
    events = ",\n    ".join(literal(e) for e in data["events"])
    position = "none" if report["accepted"] else f'some {report["firstBad"]}'
    metrics = record(*counts(data).values())
    source = f"""import KVCache

set_option maxRecDepth 65536
set_option maxHeartbeats 20000000

namespace Replay

def sample : KVCache.Trace where
  layout := {layout}
  releases := {versions}
  events := [
    {events}]

theorem measured : sample.counts = {metrics} := by decide +kernel

theorem firstFailure : sample.firstBad = {position} := by decide +kernel
"""
    if report["accepted"]:
        source += """
theorem checked : KVCache.check sample = true := by decide +kernel

theorem result : KVCache.Valid sample := KVCache.sound checked
"""
    else:
        if report["reason"] == "version_reuse":
            d = report["detail"]
            observed = record(*(d[k] for k in ["request", "block", "born", "stored", "requested"]))
            source += f"""
theorem stale : sample.exposure {report["firstBad"]} {d["logical"]} = some {observed} :=
  by decide +kernel

theorem violation : ¬ KVCache.Valid sample := by
  intro safe
  exact absurd (safe.isolation stale) (by decide +kernel)
"""
        elif report["reason"] == "projection_words":
            d = report["detail"]
            observed = record(*(d[k] for k in ["request", "version", "installed", "observed"]))
            part = d["projection"]
            require(part in PROJECTIONS, "unknown layer-0 projection")
            source += f"""
theorem changed : sample.parameter {report["firstBad"]} .{part} {d["row"]} {d["col"]} =
    some {observed} := by decide +kernel

theorem violation : ¬ KVCache.Valid sample := by
  intro safe
  exact absurd (safe.integrity changed) (by decide +kernel)
"""
        source += """
theorem rejected : KVCache.check sample = false := by decide +kernel

theorem refuted : ¬ KVCache.Valid sample := KVCache.refute rejected
"""
    return report, source + "\nend Replay\n"
