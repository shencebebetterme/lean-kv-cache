"""Certify the paired forward and device trace, or explicitly request the physical policy alone."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from pool_model import issue
from verify import MAX_INPUT, MAX_PROOF, ROOT, _object, _invalid_number, _read, require


def check_files(audit, cache=None, proof=None, bindings=None):
    require(cache is None or bindings is None, "supply separate paired and deployment certificates")
    names = [("input", cache), ("audit", audit)] if cache else [("input", audit)]
    if bindings:
        names.append(("bindings", bindings))
    blobs = {name: _read(path, MAX_INPUT) for name, path in names}
    header = "".join(f"-- {name}-sha256 {sha256(data).hexdigest()}\n" for name, data in blobs.items()).encode()
    if proof is not None:
        candidate = _read(proof, MAX_PROOF)
        require(candidate.startswith(header), "certificate mismatch: input changed")
    records = [json.loads(data.decode(), object_pairs_hook=_object, parse_constant=_invalid_number,
                          parse_float=_invalid_number) for data in blobs.values()]
    evidence = records[1] if cache else records[0]
    report, source = issue(evidence, records[0] if cache else None)
    if bindings:
        from binding_model import bind
        report, source = bind(evidence, records[-1], report, source)
    fresh = header + source.encode()
    require(len(fresh) <= MAX_PROOF, "certificate too large")
    if proof is not None:
        require(candidate == fresh, "certificate mismatch: proof changed")
    proc = subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true", "--stdin"],
                          cwd=ROOT, capture_output=True, input=fresh, timeout=180,
                          env={**os.environ, "LEAN_NUM_THREADS": os.environ.get("LEAN_NUM_THREADS", "4")})
    require(proc.returncode == 0, "kernel replay failed: " +
            (proc.stdout + proc.stderr).decode("utf-8", "replace")[-1800:])
    return dict(report, verified=True), fresh


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("audit", type=Path)
    p.add_argument("--physical", action="store_true", help="verify the audit alone, without cache.json")
    p.add_argument("--bindings", type=Path, help="bind the physical replay to live weight identities")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path)
    mode.add_argument("--verify", type=Path)
    args = p.parse_args()
    try:
        require(args.physical == (args.cache is None), "use CACHE AUDIT or --physical AUDIT")
        require(args.physical or not args.bindings, "--bindings requires --physical")
        report, fresh = check_files(args.audit, args.cache, args.verify, args.bindings)
        if args.write:
            with args.write.open("xb") as f:
                f.write(fresh)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        return 0 if report["accepted"] else 1
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, RuntimeError, OSError, AttributeError,
            subprocess.TimeoutExpired) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
