#!/usr/bin/env python
"""Verify the canonical dataset files against pinned SHA-256 hashes.

Guards against silent dataset drift (wrong mirror, truncated download, edited
CSVs): the reported results are only comparable when produced from byte-exact
canonical files. Idea adopted from branch ``update/methodology-v2.5``;
reimplemented against the canonical data layout.

    python scripts/verify_dataset.py            # verify data/ against the manifest
    python scripts/verify_dataset.py --write    # (re)generate the manifest
"""
from __future__ import annotations
import argparse, hashlib, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "data" / "DATASET_SHA256.txt"


def dataset_files():
    data = REPO / "data"
    files = sorted(f for f in data.glob("**/*.csv") if f.is_file() or f.is_symlink())
    return files


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the manifest instead of verifying")
    args = ap.parse_args()

    files = dataset_files()
    if not files:
        print("No CSV files found under data/; nothing to do.")
        return 1

    if args.write:
        lines = []
        for f in files:
            digest = sha256(f)
            rel = f.relative_to(REPO / "data")
            lines.append(f"{digest}  {rel}")
            print(f"  {digest[:16]}...  {rel}")
        MANIFEST.write_text("\n".join(lines) + "\n")
        print(f"Wrote {MANIFEST.relative_to(REPO)} ({len(lines)} files).")
        return 0

    if not MANIFEST.exists():
        print(f"Manifest {MANIFEST.relative_to(REPO)} not found; run with --write first.")
        return 1

    pinned = {}
    for line in MANIFEST.read_text().splitlines():
        if line.strip():
            digest, rel = line.split(None, 1)
            pinned[rel.strip()] = digest

    ok, bad, missing = 0, [], []
    seen = set()
    for f in files:
        rel = str(f.relative_to(REPO / "data"))
        seen.add(rel)
        if rel not in pinned:
            print(f"  UNPINNED: {rel} (not in manifest)")
            continue
        if sha256(f) == pinned[rel]:
            ok += 1
        else:
            bad.append(rel)
    missing = [rel for rel in pinned if rel not in seen]

    for rel in bad:
        print(f"  MISMATCH: {rel}")
    for rel in missing:
        print(f"  MISSING:  {rel}")
    print(f"Verified {ok}/{len(pinned)} pinned files"
          + ("" if not (bad or missing) else f"; {len(bad)} mismatched, {len(missing)} missing"))
    return 0 if ok == len(pinned) and not bad and not missing else 2


if __name__ == "__main__":
    sys.exit(main())
