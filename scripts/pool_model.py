"""Decode a physical pool witness. Rebuild ownership independently of the Lean ghost pool."""
from __future__ import annotations

from collections import Counter

from model import (Fault, expect, issue as issue_cache, leases, nat, numbers, pairs, record, sequence,
                   literal as event_literal)
from verify import array, fields, integer, require

GEOMETRY = ("page", "layers", "first", "count")
TAGS = {
    "run": ("request", "version", "adapter", "tokens", "past", "table"),
    "fork": ("source", "target", "table", "copies"),
    "load": ("version",),
    "free": ("request",),
    "reset": (),
    "evict": (),
}


def validate(audit):
    fields(audit, "schema", "geometry", "initial", "steps")
    require(audit["schema"] == "hf-pool-v1", "unknown physical evidence profile")
    g = fields(audit["geometry"], *GEOMETRY)
    integer(g["page"], 1, 128)
    integer(g["layers"], 1, 128)
    nat(g["first"])
    integer(g["count"], 1, 2**31 - 1)
    nat(audit["initial"])
    cells = calls = 0
    for s in array(audit["steps"], 1, 64):
        fields(s, "event", "granted", "returned", "acquired", "lookup", "copies", "ticket", "lanes", "snapshot")
        e = s["event"]
        require(type(e) is dict and type(e.get("op")) is str and e["op"] in TAGS, "unknown operation")
        fields(e, "op", *TAGS[e["op"]])
        if e["op"] == "run":
            calls += 1
        for name in TAGS[e["op"]]:
            if name in ("table", "copies"):
                pairs(e[name])
                cells += 2 * len(e[name])
            elif name == "tokens":
                numbers(e[name], least=1, most=256)
                cells += len(e[name])
            else:
                nat(e[name])
        for name in ("granted", "acquired", "returned", "lookup"):
            if name == "lookup" and s[name] is None:
                continue
            numbers(s[name])
            cells += len(s[name])
        for name in ("ticket", "copies"):
            pairs(s[name])
            cells += 2 * len(s[name])
        for lane in array(s["lanes"], 0, 256):
            fields(lane, "reads", "writes")
            for part in ("reads", "writes"):
                numbers(lane[part], hi=2**63-1, most=256)
                cells += len(lane[part]) + 1
        snapshot = fields(s["snapshot"], "live", "registered", "cached", "shared")
        for pair in array(snapshot["live"], 0, 64):
            req, blocks = array(pair, 2, 2)
            nat(req)
            numbers(blocks)
            cells += 1 + len(blocks)
        for name in ("cached", "registered"):
            numbers(snapshot[name])
            cells += len(snapshot[name])
        pairs(snapshot["shared"])
        cells += 2 * len(snapshot["shared"])
        require(cells <= 32768, "physical evidence exceeds the 32768-cell budget")
    require(calls > 0, "missing device call")


def ids(table):
    return [b for b, _ in table]


class History:
    """Use request tables and a dictionary of issued physical page instances."""
    def __init__(self, doc):
        g = doc["geometry"]
        self.page = g["page"]
        self.lanes = 2 * g["layers"]
        self.blocks = range(g["first"], g["first"] + g["count"])
        self.version = doc["initial"]
        self.live, self.pages = {}, {}

    def refs(self):
        return Counter(b for call in self.live.values() for b in ids(call["table"]))

    def bind(self, table, tokens):
        blocks = ids(table)
        expect(len(blocks) == (len(tokens) + self.page - 1) // self.page, "block_count")
        expect(len(blocks) == len(set(blocks)) and all(b in self.blocks for b in blocks), "block_ids")

    def vacant(self, lease, clock):
        b, born = lease
        expect(b not in self.pages and born == clock, "pool_epoch", block=b, observed=born, expected=clock)

    def run(self, e, s, clock):
        req, table, tokens, past = e["request"], e["table"], e["tokens"], e["past"]
        expect(e["version"] == self.version, "unpublished_version")
        expect(past < len(tokens), "empty_suffix")
        self.bind(table, tokens)
        old = (past + self.page - 1) // self.page
        previous = self.live.get(req)
        if previous is None:
            expect(past % self.page == 0, "partial_prefix")
            lookup = ids(table[:old])
        else:
            expect(previous["tokens"] == tokens[:past] and previous["table"] == table[:old] and
                   previous["adapter"] == e["adapter"] and previous["version"] == self.version, "continuation")
            lookup = None
        for i, lease in enumerate(table):
            b, born = lease
            if i < old:
                expect(b in self.pages, "missing_block", block=b)
                page = self.pages[b]
                expect(page["born"] == born, "stale_lease", block=b, observed=born, expected=page["born"])
                expect(page["version"] == self.version, "version_reuse", request=req, logical=i, block=b, born=born,
                       stored=page["version"], requested=self.version)
                expect(page["adapter"] == e["adapter"], "adapter_reuse", block=b)
                stop = min(past, (i + 1) * self.page)
                expect(page["prefix"] == tokens[:stop] and page["length"] == stop - i * self.page,
                       "causal_prefix", block=b)
                if stop % self.page:
                    expect(all(r == req or b not in ids(v["table"]) for r, v in self.live.items()),
                           "shared_append")
            else:
                self.vacant(lease, clock)
        expect(len(s["ticket"]) == len(table), "ticket_size")
        for i, (current, issued) in enumerate(zip(table, s["ticket"], strict=True)):
            expect(current == issued, "dispatch_generation", request=req, logical=i, current=current, issued=issued)
        expect(len(s["lanes"]) == self.lanes, "lane_count")
        for lane, transfer in enumerate(s["lanes"]):
            rows = [(b*self.lanes + lane)*self.page + j for b in ids(table)
                    for j in range(self.page)][:len(tokens)]
            for key, expected in (("reads", rows), ("writes", rows[past:])):
                actual = transfer[key]
                expect(len(actual) == len(expected), "transfer_size", request=req, lane=lane, direction=key)
                for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
                    expect(x == y, "physical_" + key, request=req, lane=lane, offset=i, actual=x, expected=y)
        self.live[req] = e
        for i, (b, born) in enumerate(table):
            end = min((i + 1) * self.page, len(tokens))
            if end > past:
                self.pages[b] = dict(born=born, version=self.version, adapter=e["adapter"],
                                     length=end-i*self.page, prefix=tokens[:end])
        return ids(table[old:]), lookup or [], lookup

    def step(self, s, clock):
        e = s["event"]
        before = set(self.pages)
        grants, acquisitions, lookup, copies = [], [], None, []
        if e["op"] != "run":
            expect(not s["ticket"] and not s["lanes"], "spurious_forward")
        match e["op"]:
            case "run":
                grants, acquisitions, lookup = self.run(e, s, clock)
            case "fork":
                src, dst, table = e["source"], e["target"], e["table"]
                expect(src in self.live and dst not in self.live, "fork_requests")
                parent = self.live[src]
                self.bind(table, parent["tokens"])
                n = len(parent["tokens"]) // self.page
                expect(table[:n] == parent["table"][:n], "fork_prefix")
                acquisitions, grants = ids(table[:n]), ids(table[n:])
                for pair, old in zip(table[n:], parent["table"][n:], strict=True):
                    self.vacant(pair, clock)
                    copies.append([old[0], pair[0]])
                    self.pages[pair[0]] = dict(self.pages[old[0]], born=clock)
                expect(e["copies"] == copies, "fork_plan")
                self.live[dst] = dict(parent, table=table, request=dst)
            case "free":
                expect(e["request"] in self.live, "missing_request")
                del self.live[e["request"]]
                held = self.refs()
                self.pages = {b: p for b, p in self.pages.items() if held[b] or p["length"] == self.page}
            case "evict":
                held = self.refs()
                self.pages = {b: p for b, p in self.pages.items() if held[b]}
            case "reset":
                expect(not self.live, "live_reset")
                self.pages.clear()
            case "load":
                expect(not self.live and e["version"] > self.version, "unsafe_release")
                self.version = e["version"]
        expect(s["granted"] == grants, "pool_grant")
        expect(s["acquired"] == acquisitions, "ledger_acquire")
        expect(s["lookup"] == lookup, "prefix_probe")
        expect(s["copies"] == copies, "physical_copy")
        expect(sorted(s["returned"]) == sorted(before - self.pages.keys()), "pool_return")
        snap, counts = s["snapshot"], self.refs()
        full = sorted(b for b, p in self.pages.items() if p["length"] == self.page)
        expect(sorted(snap["live"]) == sorted([r, ids(f["table"])] for r, f in self.live.items()), "live_tables")
        expect(sorted(snap["registered"]) == full, "registered_blocks")
        expect(sorted(snap["cached"]) == [b for b in full if not counts[b]], "cached_blocks")
        expect(sorted(snap["shared"]) == sorted([b, n] for b, n in counts.items() if n > 1), "reader_count")


def replay_pool(doc):
    h = History(doc)
    for i, step in enumerate(doc["steps"]):
        try:
            h.step(step, i + 1)
        except Fault as failure:
            return dict(accepted=False, firstBad=i, reason=str(failure), detail=failure.detail)
    return dict(accepted=True, firstBad=None, reason=None, detail={})


def connected(cache, audit):
    return (audit["geometry"] == {k: cache["layout"][k] for k in GEOMETRY}
            and audit["initial"] == cache["releases"][0]["version"]
            and [s["event"] for s in audit["steps"]] ==
            [{k: e[k] for k in ("op", *TAGS[e["op"]])} for e in cache["events"]])


def pairs_term(values):
    return sequence(record(x, y) for x, y in values)


def step_term(s):
    e = s["event"]
    if e["op"] == "run":
        op = ".run " + record(e["request"], e["version"], e["adapter"], e["tokens"], e["past"], leases(e["table"]))
    else:
        op = event_literal(e)
    lanes = sequence(record(l["reads"], l["writes"]) for l in s["lanes"])
    match = "none" if s["lookup"] is None else "some " + str(s["lookup"])
    observed = record(s["granted"], s["acquired"], match, pairs_term(s["copies"]), leases(s["ticket"]), lanes)
    a = s["snapshot"]
    snap = record(pairs_term(a["live"]), a["registered"], a["cached"], pairs_term(a["shared"]))
    return record(op, observed, s["returned"], snap)


def stats(audit):
    steps = audit["steps"]
    probes = [s["lookup"] for s in steps if s["lookup"] is not None]
    lanes = [l for s in steps for l in s["lanes"]]
    return dict(grants=sum(len(s["granted"]) for s in steps), returns=sum(len(s["returned"]) for s in steps),
                acquisitions=sum(len(s["acquired"]) for s in steps), lookups=len(probes),
                prefixPages=sum(map(len, probes)), copyPairs=sum(len(s["copies"]) for s in steps),
                physicalReads=sum(len(l["reads"]) for l in lanes), physicalWrites=sum(len(l["writes"]) for l in lanes))


def incident(audit, device):
    d, n, reason = device["detail"], device["firstBad"], device["reason"]
    step = audit["steps"][n]
    if reason == "dispatch_generation":
        signal = f'generation {n} {d["logical"]}'
        value = record(d["request"], record(*d["current"]), record(*d["issued"]))
        lemma = "current"
    elif reason in ("physical_reads", "physical_writes"):
        store = "true" if reason == "physical_writes" else "false"
        signal = f'transfer {n} {d["lane"]} {d["offset"]} {store}'
        value = record(d["request"], d["expected"], d["actual"])
        lemma = "address"
    elif reason == "version_reuse" and step["ticket"] == step["event"]["table"]:
        signal = f'exposure {n} {d["logical"]}'
        value = record(*(d[k] for k in ("request", "block", "born", "stored", "requested")))
        lemma = "isolation"
    else:
        return ""
    return f"""
theorem observedFailure : audit.{signal} = some {value} := by decide +kernel

theorem directViolation : ¬ KVCache.Audit.Safe audit := by
  intro valid
  exact absurd (valid.{lemma} observedFailure) (by decide +kernel)
"""


def issue(audit, cache=None):
    validate(audit)
    device = replay_pool(audit)
    report = dict(accepted=device["accepted"], physical=device, stats=stats(audit))
    source = """import KVCache

set_option maxRecDepth 65536
set_option maxHeartbeats 20000000

namespace Replay
"""
    if cache is not None:
        baseline, body = issue_cache(cache)
        source = body.removesuffix("\nend Replay\n")
        link = connected(cache, audit)
        report.update(accepted=baseline["accepted"] and device["accepted"] and link, linked=link, cache=baseline)
    steps = ",\n    ".join(step_term(s) for s in audit["steps"])
    position = "none" if device["accepted"] else f'some {device["firstBad"]}'
    source += f"""
def audit : KVCache.Audit where
  geometry := {record(*(audit["geometry"][k] for k in GEOMETRY))}
  initial := {audit["initial"]}
  steps := [
    {steps}]

theorem observedStats : audit.stats = {record(*report["stats"].values())} := by decide +kernel

theorem poolFailure : audit.firstBad = {position} := by decide +kernel
"""
    if device["accepted"]:
        source += """
theorem poolChecked : audit.check = true := by decide +kernel

theorem safe : KVCache.Audit.Safe audit := KVCache.Audit.sound poolChecked
"""
    else:
        source += """
theorem poolRejected : audit.check = false := by decide +kernel

theorem poolRefuted : ¬ KVCache.Audit.Safe audit := KVCache.Audit.refute poolRejected
"""
        source += incident(audit, device)
    if cache is not None:
        if link:
            source += """
theorem linked : audit.Linked sample := by decide +kernel
"""
        else:
            source += """
theorem unlinked : ¬ audit.Linked sample := by decide +kernel
"""
        if report["accepted"]:
            source += """
theorem good : KVCache.Isolated sample audit := ⟨result, safe, linked⟩
"""
        else:
            cause = ("refuted ok.1" if not baseline["accepted"] else
                     "poolRefuted ok.2.1" if not device["accepted"] else "unlinked ok.2.2")
            source += f"""
theorem bad : ¬ KVCache.Isolated sample audit := fun ok => {cause}
"""
    return report, source + "\nend Replay\n"
