#!/usr/bin/env python3
"""
download_data.py — Phase 1 data acquisition (run on YOUR machine, not the sandbox).

Reads ../data/catalog.yaml, downloads each dataset into data/raw/ (immutable),
computes a sha256 per file, and writes those hashes back into catalog.yaml so
every downstream run is provenance-checked.

Two download methods:
  - method: http    -> direct URL (Adult). No credentials needed.
  - method: kaggle  -> uses the Kaggle CLI. Requires a free Kaggle account +
                       an API token at ~/.kaggle/kaggle.json (Windows:
                       %USERPROFILE%\\.kaggle\\kaggle.json). Get it from
                       kaggle.com -> Account -> "Create New API Token".

Usage:
    python scripts/download_data.py                 # all datasets
    python scripts/download_data.py adult           # one dataset
    python scripts/download_data.py --check         # verify existing hashes only

Idempotent: a file that already exists with a matching sha256 is skipped.
Raw files are never modified after download.
"""
from __future__ import annotations
import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen, Request

import yaml

BENCH = Path(__file__).resolve().parents[1]          # 07_Benchmark/
DATA = BENCH / "data"
CATALOG = DATA / "catalog.yaml"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def http_get(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  GET {url}")
    req = Request(url, headers={"User-Agent": "phase1-benchmark/1.0"})
    with urlopen(req, timeout=120) as r, open(dest, "wb") as out:
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            out.write(buf)
    print(f"      -> {dest.relative_to(BENCH)} ({dest.stat().st_size:,} bytes)")


def kaggle_download(slug: str, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  kaggle datasets download -d {slug}")
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", slug, "-p", str(dest_dir), "--unzip"],
            check=True,
        )
    except FileNotFoundError:
        sys.exit(
            "ERROR: kaggle CLI not found. Install with `pip install kaggle` and place "
            "your API token at ~/.kaggle/kaggle.json (chmod 600)."
        )
    except subprocess.CalledProcessError as e:
        sys.exit(f"ERROR: kaggle download failed for {slug} ({e}). "
                 "Check your token and that you've accepted the dataset's terms on the website.")
    # --unzip leaves the .zip behind on some versions; drop it so raw/ stays clean.
    for z in dest_dir.glob("*.zip"):
        try:
            z.unlink()
        except OSError:
            pass


def ensure_dataset(ds_id: str, spec: dict, check_only: bool) -> None:
    print(f"\n[{ds_id}] {spec.get('name', ds_id)}  ({spec.get('access')})")
    dl = spec["download"]
    method = dl["method"]
    sha_map = spec.get("sha256") or {}

    if method == "kaggle" and not check_only:
        dest0 = DATA / dl["files"][0]["dest"]
        # Only hit the network if the expected file is missing.
        if not dest0.exists():
            kaggle_download(dl["slug"], dest0.parent)

    for f in dl["files"]:
        dest = DATA / f["dest"]
        if method == "http" and not check_only and not dest.exists():
            http_get(f["url"], dest)
        if not dest.exists():
            print(f"  MISSING: {dest.relative_to(BENCH)}"
                  + ("  (run without --check to download)" if check_only else ""))
            continue
        digest = sha256_of(dest)
        prev = sha_map.get(dest.name)
        if prev and prev != digest:
            print(f"  !! sha256 CHANGED for {dest.name} — raw data was modified!\n"
                  f"     was {prev}\n     now {digest}")
        else:
            print(f"  sha256 {dest.name}: {digest[:16]}…")
        sha_map[dest.name] = digest

    spec["sha256"] = sha_map


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("datasets", nargs="*", help="dataset ids to fetch (default: all)")
    ap.add_argument("--check", action="store_true", help="verify hashes, do not download")
    args = ap.parse_args()

    catalog = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    all_ds = catalog["datasets"]
    targets = args.datasets or list(all_ds)

    for ds_id in targets:
        if ds_id not in all_ds:
            print(f"skip unknown dataset '{ds_id}'")
            continue
        ensure_dataset(ds_id, all_ds[ds_id], args.check)

    if not args.check:
        CATALOG.write_text(yaml.safe_dump(catalog, sort_keys=False, allow_unicode=True),
                           encoding="utf-8")
        print(f"\nUpdated {CATALOG.relative_to(BENCH)} with sha256 hashes.")
    print("\nDone.")


if __name__ == "__main__":
    main()
