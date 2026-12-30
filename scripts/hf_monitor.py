"""Instrument a single eager Transformers PagedAttentionCache, without a second model.

No scheduler-supplied block age, sharing flag, prefix-hit counter or read list
is used to construct the physical observations. See DEPLOYMENT.md for scope.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from functools import wraps
from inspect import signature
from threading import get_ident

import torch
from torch.utils._python_dispatch import TorchDispatchMode
import transformers


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


@dataclass(frozen=True)
class Ticket:
    """Hold this immutable table with the queued indices until the call is submitted."""
    request: int
    table: tuple[tuple[int, int], ...]
    reads: tuple[int, ...]
    writes: tuple[int, ...]


class _Storage(TorchDispatchMode):
    """Observe the tensors at ATen entry, after the scheduler and cache wrappers."""
    def __init__(self, allocator):
        super().__init__()
        self.root = allocator.cache_tensor
        self.channels = allocator.num_key_value_heads * allocator.head_dim
        self.block_bytes = allocator.bytes_per_block
        self.address = self.root.untyped_storage().data_ptr()
        self.transfers = []
        self.copies = []
        self.source = self.copy_buffer = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.index_select.default, torch.ops.aten.index_copy_.default):
            view, axis, indices = args[:3]
            if view.device == self.root.device and view.untyped_storage().data_ptr() == self.address:
                require(axis == 0 and indices.ndim == 1 and view.is_contiguous(), "unsupported cache indexing")
                rows = indices.tolist()
                store = func == torch.ops.aten.index_copy_.default
                if view.dtype == torch.uint8 and view.ndim == 2:
                    require(view.storage_offset() == 0 and view.shape[1] == self.block_bytes,
                            "shifted or partial block copy")
                    if store:
                        require(self.source is not None, "copy destination without source")
                        submitted = args[3]
                        require(submitted.data_ptr() == self.copy_buffer.data_ptr() and
                                submitted.shape == self.copy_buffer.shape and submitted.is_contiguous(),
                                "copy did not consume the gathered block buffer")
                        self.copies.extend([a, b] for a, b in zip(self.source, rows, strict=True))
                        self.source = self.copy_buffer = None
                    else:
                        require(self.source is None, "ambiguous copy source")
                        self.source = rows
                        self.copy_buffer = func(*args, **(kwargs or {}))
                        return self.copy_buffer
                else:
                    require(view.dtype == self.root.dtype and view.ndim == 3 and
                            view.stride(0) == self.channels, "unsupported K/V layout")
                    base, rem = divmod(view.storage_offset() - self.root.storage_offset(), self.channels)
                    require(base >= 0 and not rem, "unaligned K/V view")
                    self.transfers.append((store, [base + i for i in rows]))
        return func(*args, **(kwargs or {}))

    def lanes(self):
        require(self.source is None, "incomplete block copy")
        # Per layer the supported implementation stores K,V then reads K,V.
        output = []
        for i in range(0, len(self.transfers), 4):
            batch = self.transfers[i:i + 4]
            require([direction for direction, _ in batch] == [True, True, False, False],
                    "expected two stores and two gathers per layer")
            output.extend(dict(reads=r[1], writes=w[1]) for w, r in zip(batch[:2], batch[2:], strict=True))
        return output


class Monitor:
    """Observe one previously unused cache from a single, serialized host thread."""
    def __init__(self, cache, initial_version, *, model=None, pseudonymize=False):
        require(transformers.__version__ == "5.24.1" and torch.__version__.split("+")[0] == "2.9.1",
                "use the pinned Transformers and PyTorch APIs")
        require(set(cache.cache_allocators) == {"full_attention"} and cache.use_prefix_sharing,
                "need a single full-attention allocator with prefix sharing")
        self.alloc = a = cache.cache_allocators["full_attention"]
        require(a.layer_indices == list(range(len(a.layer_indices))) and
                a.block_physical_stride == 2 * len(a.layer_indices) * a.tokens_per_page,
                "unsupported physical stride or layer order")
        self.geometry = dict(page=a.tokens_per_page, layers=len(a.layer_indices),
                             first=a.pool.num_reserved_sectors * a.blocks_per_sector, count=a.num_blocks)
        self.cache, self.model = cache, model
        self.initial = initial_version
        # Separate namespaces and stable identifiers only within this capture.
        self.pseudonyms = pseudonymize
        self.requests, self.tokens, self.adapters = {}, {}, {}
        self.steps = []
        self.ages = {}
        self.step = self.stack = None
        self.failed = False

    def _request(self, req):
        require(isinstance(req, str) and req, "expected a nonempty HF request_id string")
        if self.pseudonyms:
            return self.requests.setdefault(req, len(self.requests) + 1)
        require(req.isascii() and req.isdecimal() and str(int(req)) == req,
                "enable pseudonymize=True for non-canonical request IDs")
        return int(req)

    def _observe(self, instance, name, callback):
        method = getattr(instance, name)
        sig = signature(method)
        require(name not in vars(instance), f"{name} already instrumented")

        @wraps(method)
        def logged(*args, **kwargs):
            require(self.step is not None and get_ident() == self.thread, "cache mutation outside transaction")
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            result = method(*args, **kwargs)
            callback(result, *bound.args, **bound.kwargs)
            return result

        setattr(instance, name, logged)
        self.stack.callback(delattr, instance, name)

    def __enter__(self):
        a = self.alloc
        require(self.stack is None and not self.steps and not self.failed, "monitor is single use")
        require(not a.block_table and not a.ledger.block_to_hash and not a.ledger.cached_blocks
                and not a.ledger.shared_ref_counts and a.pool.num_free_sectors == a.pool.num_sectors,
                "start before the first allocation")
        self.thread = get_ident()
        self.stack = ExitStack()
        try:
            if self.model is not None:
                hook = self.model.register_forward_pre_hook(self._forward, with_kwargs=True)
                self.stack.callback(hook.remove)
            for obj, method, callback in (
                (self.cache, "search_prefix_match", self._search),
                (a.pool, "get_free_blocks", self._grant),
                (a.pool, "free_blocks", self._return),
                (a.pool, "reset", self._reset),
                (a.ledger, "acquire", self._acquire),
                (a.ledger, "evict_cached_blocks", self._evict),
                (a, "match_prefix_blocks", self._lookup),
                (a, "allocate_cache_to_request", self._allocate),
                (a, "fork_blocks", self._fork),
                (a, "free_blocks", self._free),
            ):
                self._observe(obj, method, callback)
        except BaseException:
            self.stack.close()
            self.failed = True
            raise
        return self

    def __exit__(self, *exc):
        self.stack.close()
        self.requests.clear()
        self.tokens.clear()
        self.adapters.clear()
        self.stack = None
        if exc[0] is not None:
            self.failed = True

    def _event(self, op, **kw):
        require(self.step["event"] is None, "one cache operation per transaction")
        self.step["event"] = dict(op=op, **kw)

    def _grant(self, result, index, count):
        require(index == self.alloc.index and len(result) == count, "unexpected pool result")
        for b in result:
            require(b not in self.ages, "allocator returned a live block")
            self.ages[b] = len(self.steps) + 1
            self.step["granted"].append(b)

    def _return(self, result, index, blocks):
        require(index == self.alloc.index, "unexpected pool")
        for b in blocks:
            self.step["returned"].append(b)
            del self.ages[b]

    def _reset(self, result):
        self._event("reset")
        self.step["returned"].extend(self.ages)
        self.ages.clear()

    def _acquire(self, result, block):
        self.step["acquired"].append(block)

    def _evict(self, result):
        self._event("evict")

    def _lookup(self, result, prompt):
        require(self.step["lookup"] is None, "multiple prefix probes in one transaction")
        self.step["lookup"] = list(result)

    def _search(self, result, req, prompt):
        self.probe = (self._request(req), result, list(prompt))

    def _forward(self, model, args, kwargs):
        require(self.step is not None and get_ident() == self.thread and kwargs.get("cache") is self.cache,
                "model forward outside monitored cache transaction")
        event = self.step["event"]
        require(event and event["op"] == "run" and self.pending is not None, "unexpected model call")
        require(kwargs["input_ids"].tolist() == [self.pending], "input tokens differ from recorded suffix")
        require(kwargs["position_ids"].tolist() == [list(range(event["past"], self.length))],
                "positions differ from recorded suffix")
        self.pending = None

    def _table(self, req):
        return [[block, self.ages[block]] for block in self.alloc.block_table[req]]

    def _allocate(self, result, req, past, query):
        self._event("run", request=self._request(req), past=past, table=self._table(req))
        self.length = past + query

    def _fork(self, result, src, dst, past):
        self._event("fork", source=self._request(src), target=self._request(dst), table=self._table(dst),
                    copies=[list(pair) for pair in zip(*result, strict=True)])

    def _free(self, result, req, no_cache):
        require(not no_cache, "bypass releases need a different policy")
        self._event("free", request=self._request(req))

    def _snapshot(self):
        a, ledger = self.alloc, self.alloc.ledger
        require({h: b for b, h in ledger.block_to_hash.items()} == ledger.hash_to_block,
                "inconsistent hash ledger")
        return dict(live=[[self._request(req), list(table)] for req, table in a.block_table.items()],
                    registered=list(ledger.block_to_hash), cached=list(ledger.cached_blocks),
                    shared=[[b, n] for b, n in ledger.shared_ref_counts.items()])

    @contextmanager
    def capture(self):
        """Enclose one lookup + allocation + forward, fork + copy, free, reset, or eviction."""
        require(self.stack is not None and self.step is None and not self.failed and
                self.thread == get_ident(), "inactive or nested monitor")
        self.probe = self.pending = None
        self.step = dict(event=None, granted=[], returned=[], acquired=[], lookup=None, copies=[], ticket=[])
        try:
            with _Storage(self.alloc) as hardware:
                yield
            event = self.step["event"]
            require(event is not None, "no allocator operation")
            require(event["op"] != "run" or "tokens" in event, "forward was not submitted")
            require(self.pending is None, "missing submitted model forward")
            self.step.update(copies=hardware.copies, lanes=hardware.lanes(), snapshot=self._snapshot())
            self.steps.append(self.step)
        except BaseException:
            self.failed = True
            raise
        finally:
            self.probe = self.pending = self.step = None

    def ticket(self, req, reads, writes):
        """Call at index preparation. Preserve the object even if the queue is delayed."""
        return Ticket(self._request(req), tuple(map(tuple, self._table(req))), tuple(reads), tuple(writes))

    def launch(self, ticket, tokens, version, adapter=0):
        """Submit a prepared ticket and obtain the exact lists to use for the forward."""
        e = self.step["event"]
        require(e and e["op"] == "run" and "tokens" not in e and e["request"] == ticket.request,
                "mismatched or repeated submission")
        require(self.length == len(tokens), "context length mismatch")
        require(all(type(x) is int for x in tokens), "supply integer prompt tokens")
        if self.probe is not None:
            require(self.probe == (ticket.request, e["past"], list(tokens)), "prefix probe inputs differ")
        if self.model is not None:
            self.pending = list(tokens)[e["past"]:]
        if self.pseudonyms:
            tokens = [self.tokens.setdefault(t, len(self.tokens) + 1) for t in tokens]
            adapter = self.adapters.setdefault(adapter, len(self.adapters) + 1)
        e.update(tokens=list(tokens), version=version, adapter=adapter)
        self.step["ticket"] = [list(b) for b in ticket.table]
        return [list(ticket.reads)], [list(ticket.writes)]

    def loaded(self, version):
        """Record a completed application-level weight installation at a serialized boundary."""
        with self.capture():
            self._event("load", version=version)

    def export(self):
        require(self.step is None and self.steps and not self.failed, "incomplete monitor")
        from pool_model import validate
        doc = dict(schema="hf-pool-v1", geometry=self.geometry, initial=self.initial, steps=self.steps)
        validate(doc)
        return doc
