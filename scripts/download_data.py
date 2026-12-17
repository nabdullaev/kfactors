"""Download, or check, the public market data behind the kfactors benchmark.

The repository does not ship any market data. This script fetches the raw files that the
benchmark configs need into the kfactors download cache (``$KFACTORS_DATA``, default
``~/.cache/kfactors``), using the package's own loaders, so the files land exactly where
``python -m kfactors.bench real`` and the examples look for them. Files that are already cached
are not downloaded again.

Sources (all public; each keeps its own licence):

* ``jkp``: JKP Global Factor Data, US monthly factor returns (153 factors),
  https://jkpfactors.com, CC BY-NC 4.0. One zip file, about 2.7 MB.
* ``french``: Kenneth R. French Data Library, 100 portfolios formed on size and book-to-market,
  daily, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html; free for
  research use, cite the source. One zip file, about 16 MB.
* ``binance``: Binance Vision spot daily klines (USDT pairs), https://data.binance.vision,
  CC BY-NC-SA 4.0. About 19,000 monthly zip files (about 33 MB) for the 552 USDT coins with
  data in 2021-06 to 2025-12 (stablecoins, leveraged tokens and wrapped duplicates excluded);
  the top-100 universe is picked from them each day. A first download takes 10-30 minutes.

By default the panels of ``configs/default.yaml``, ``configs/statarb_sensitivity.yaml`` and
``configs/french_robustness.yaml`` are covered; together with the examples in ``examples/``
they use only the three sources above.

For every source the script then

1. checks each file against the cache ``manifest.json`` (SHA-256 and size), and
2. compares the data with the snapshot behind ``results/`` (``results/RESULTS.md``, Section
   1.4): the SHA-256 of the file (for Binance a combined digest of all files) and the
   fingerprint of the panel built from it. The publishers update their files over time, so a
   fresh download can differ from that snapshot; this is reported but is not an error.

Usage, from the repository root with kfactors installed::

    python scripts/download_data.py                 # download what is missing, then verify
    python scripts/download_data.py --check         # verify the cache only; never downloads
    python scripts/download_data.py --only jkp,french

Exit status 0 if every selected source is complete and matches the manifest, 1 otherwise.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path, PurePosixPath

from kfactors.bench import load_config
from kfactors.bench.real_bench import load_panel, panel_fingerprint
from kfactors.data import cache

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = (
    ROOT / "configs" / "default.yaml",
    ROOT / "configs" / "statarb_sensitivity.yaml",
    ROOT / "configs" / "french_robustness.yaml",
)
SOURCES = ("jkp", "french", "binance")
SOURCE_INFO = {
    "jkp": ("JKP Global Factor Data (Jensen, Kelly & Pedersen 2023)", "https://jkpfactors.com"),
    "french": ("Kenneth R. French Data Library",
               "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html"),
    "binance": ("Binance Vision public market data, spot daily klines",
                "https://data.binance.vision"),
}
#: Loader arguments that change how data are downloaded, not which data are used.
_DOWNLOAD_ONLY_ARGS = frozenset({"n_jobs"})

#: The data snapshot behind results/ (results/RESULTS.md, Section 1.4). ``digest`` is the
#: SHA-256 of the single file, or for several files the SHA-256 of the sorted lines
#: ``relpath<TAB>sha256\n``; ``fingerprint`` is ``kfactors.bench.real_bench.panel_fingerprint``.
REFERENCE = (
    {"panel": "jkp_usa_monthly", "source": "jkp",
     "args": {"region": "usa", "freq": "monthly", "weighting": "vw_cap", "start": "1971-11-30"},
     "files": 1, "bytes": 2_674_337,
     "digest": "f766aa2c7db1f97594f79f9063275161b7038e936db9ea960eac6eb7ec27ca80",
     "fingerprint": "b8bf7111882b458def72"},
    {"panel": "french_100_daily", "source": "french",
     "args": {"dataset": "100_size_bm", "freq": "daily", "weighting": "vw",
              "start": "1963-07-01"},
     "files": 1, "bytes": 15_805_142,
     "digest": "8fad24e04196408125ac739f7a065c4c799d7094f53cc48f9ee34df5405a0775",
     "fingerprint": "a431e5887d7112a1484e"},
    {"panel": "binance_top100", "source": "binance",
     "args": {"top": 100, "start": "2022-01-01", "end": "2025-12-31",
              "history_start": "2021-06-01"},
     "files": 19_021, "bytes": 32_857_813,
     "digest": "52c461ed2b33abe19fbbc1edbca95d2d279f245c307dc4bdf0d232de39d95aeb",
     "fingerprint": "af0dabbb46884f18f0e2"},
)


class OfflineError(RuntimeError):
    """Raised in ``--check`` mode when a loader would need the network."""


# --------------------------------------------------------------------------------------------
# which data do the configs need?
# --------------------------------------------------------------------------------------------
def _data_key(source: str, args: dict) -> str:
    kept = {k: v for k, v in args.items() if k not in _DOWNLOAD_ONLY_ARGS}
    return source + json.dumps(kept, sort_keys=True, default=str)


def collect_specs(config_paths, only) -> list[dict]:
    """Unique (source, loader args) pairs of the configs' real-data panels, in source order."""
    specs: dict[str, dict] = {}
    for path in config_paths:
        cfg = load_config(path)
        for p in (cfg.get("real") or {}).get("panels") or []:
            src, args = p["source"], dict(p.get("args") or {})
            if src not in SOURCES or src not in only:
                continue  # synthetic and csv panels need no download
            spec = specs.setdefault(_data_key(src, args),
                                    {"source": src, "args": args, "used_by": []})
            spec["used_by"].append(f"{Path(path).name}:{p['name']}")
    return sorted(specs.values(), key=lambda s: SOURCES.index(s["source"]))


def reference_for(spec: dict) -> dict | None:
    key = _data_key(spec["source"], spec["args"])
    return next((r for r in REFERENCE if _data_key(r["source"], r["args"]) == key), None)


# --------------------------------------------------------------------------------------------
# record the files a loader touches (and forbid the network in --check mode)
# --------------------------------------------------------------------------------------------
def _local(relpath: str) -> Path:
    return cache.cache_root().joinpath(*PurePosixPath(str(relpath).replace("\\", "/")).parts)


@contextlib.contextmanager
def recording_cache(files: dict, missing: list, calls: list, *, offline: bool):
    """Wrap ``cache.fetch``, ``cache.fetch_many`` and ``cache.http_get`` while a loader runs.

    ``files`` collects ``relpath -> url`` of every file the loader asks for, ``missing`` the
    relpaths that were not cached at that moment and ``calls`` the URLs of all HTTP requests
    (file downloads and Binance symbol listings). With ``offline=True`` every HTTP request
    raises :class:`OfflineError` instead of going out.
    """
    orig_fetch, orig_many, orig_get = cache.fetch, cache.fetch_many, cache.http_get

    def note(items):
        for url, rel in items:
            rel = str(rel)
            files[rel] = str(url)
            if not _local(rel).exists():
                missing.append(rel)

    def fetch(url, relpath, **kw):
        note([(url, relpath)])
        return orig_fetch(url, relpath, **kw)

    def fetch_many(items, **kw):
        items = list(items)
        note(items)
        return orig_many(items, **kw)

    def http_get(url, **kw):
        calls.append(url)
        if offline:
            raise OfflineError(f"needs a download, which --check never does: {url}")
        return orig_get(url, **kw)

    cache.fetch, cache.fetch_many, cache.http_get = fetch, fetch_many, http_get
    try:
        yield
    finally:
        cache.fetch, cache.fetch_many, cache.http_get = orig_fetch, orig_many, orig_get


# --------------------------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------------------------
def verify_files(relpaths) -> dict:
    """Check every file against its manifest entry (exists, size, SHA-256)."""
    man = cache.manifest()
    out = {"ok": 0, "bytes": 0, "missing": [], "unrecorded": [], "mismatch": [], "hashes": {}}
    for rel in sorted(relpaths):
        path = _local(rel)
        if not path.exists():
            out["missing"].append(rel)
            continue
        data = path.read_bytes()
        out["bytes"] += len(data)
        sha = hashlib.sha256(data).hexdigest()
        out["hashes"][rel] = sha
        entry = man.get(rel)
        if entry is None:
            out["unrecorded"].append(rel)
        elif entry.get("sha256") != sha or entry.get("bytes") != len(data):
            out["mismatch"].append(rel)
        else:
            out["ok"] += 1
    return out


def digest(hashes: dict) -> str | None:
    """SHA-256 of a single file, or of the sorted lines ``relpath<TAB>sha256\\n`` of several."""
    if not hashes:
        return None
    if len(hashes) == 1:
        return next(iter(hashes.values()))
    h = hashlib.sha256()
    for rel in sorted(hashes):
        h.update(f"{rel}\t{hashes[rel]}\n".encode())
    return h.hexdigest()


def _mb(n: int) -> str:
    return f"{n / 1e6:,.1f} MB"


def _examples(items, n=3) -> str:
    items = list(items)
    more = f" (+{len(items) - n} more)" if len(items) > n else ""
    return ", ".join(items[:n]) + more


# --------------------------------------------------------------------------------------------
# one source
# --------------------------------------------------------------------------------------------
def process(spec: dict, *, check: bool) -> dict:
    src, args = spec["source"], spec["args"]
    title, home = SOURCE_INFO[src]
    shown = ", ".join(f"{k}={v}" for k, v in args.items())
    print(f"\n[{src}] {title}")
    print(f"  source       {home}")
    print(f"  panel        load_{src}({shown})")
    print(f"  used by      {', '.join(spec['used_by'])}")
    files: dict[str, str] = {}
    missing: list[str] = []
    calls: list[str] = []
    row = {"source": src, "files": 0, "bytes": 0, "status": "ok", "snapshot": "n/a"}
    t0 = time.perf_counter()
    try:
        with recording_cache(files, missing, calls, offline=check):
            panel = load_panel({"name": src, "source": src, "args": args}, seed=0)
    except OfflineError as exc:
        absent = sorted(set(missing))
        if absent:
            print(f"  MISSING      {len(absent):,} of {len(files):,} files are not cached: "
                  f"{_examples(absent)}")
        else:  # e.g. the Binance symbol listing is not cached (or is out of date)
            print(f"  MISSING      symbol listing not cached; {exc}")
        print("               run this script without --check to download them")
        row.update(files=len(files), status="missing")
        return row
    except Exception as exc:  # report and continue with the other sources
        print(f"  FAILED       {type(exc).__name__}: {exc}")
        row.update(files=len(files), status="failed")
        return row
    elapsed = time.perf_counter() - t0

    # A file the loader asked for that is still absent answered 404: the loader treats that
    # month as unavailable and skips it (Binance only).
    unavailable = sorted(rel for rel in files if not _local(rel).exists())
    used = sorted(set(files) - set(unavailable))
    res = verify_files(used)
    n_new = len({m for m in missing if _local(m).exists()})
    row.update(files=len(used), bytes=res["bytes"])
    print(f"  files        {len(used):,} ({_mb(res['bytes'])}): "
          f"{len(used) - n_new:,} already cached, {n_new:,} downloaded "
          f"({len(calls):,} network requests); panel built in {elapsed:.0f} s")
    if unavailable:
        print(f"  note         {len(unavailable):,} listed files answered HTTP 404 and were "
              f"skipped by the loader: {_examples(unavailable)}")
    problems = [("missing", res["missing"]), ("not in manifest.json", res["unrecorded"]),
                ("SHA-256 or size differs from manifest.json", res["mismatch"])]
    if any(lst for _, lst in problems):
        for label, lst in problems:
            if lst:
                print(f"  ERROR        {len(lst):,} files {label}: {_examples(lst)}")
        if res["mismatch"]:
            print("               delete those files (and their manifest entries) and re-run "
                  "without --check")
        row["status"] = "corrupt"
    else:
        what = "the file matches its" if res["ok"] == 1 else f"all {res['ok']:,} files match their"
        print(f"  manifest     {what} recorded SHA-256 and size")

    dig, fp = digest(res["hashes"]), panel_fingerprint(panel)
    ret = panel.returns
    print(f"  panel        {ret.shape[0]:,} rows x {ret.shape[1]:,} assets, "
          f"{ret.index[0].date()} .. {ret.index[-1].date()}, fingerprint {fp}")
    if len(used) > 1:
        print(f"  digest       {dig} (combined SHA-256 of the {len(used):,} files)")
    else:
        print(f"  sha256       {dig}")
    lic = panel.meta.get("licence")
    if lic:
        print(f"  licence      {lic}")
    ref = reference_for(spec)
    if ref is None:
        print("  snapshot     no reference: this panel is not part of results/")
    elif dig == ref["digest"] and fp == ref["fingerprint"]:
        row["snapshot"] = "same"
        print(f"  snapshot     same data and panel as results/ ({ref['panel']})")
    else:
        row["snapshot"] = "differs"
        print(f"  snapshot     DIFFERS from the data behind results/ ({ref['panel']}: "
              f"{ref['files']:,} files, {_mb(ref['bytes'])}, digest {ref['digest'][:12]}.., "
              f"fingerprint {ref['fingerprint']}). The publisher has probably updated the "
              "data; the benchmark still runs, but its numbers can differ slightly from "
              "results/.")
    return row


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def _parse_only(text: str) -> tuple[str, ...]:
    names = tuple(dict.fromkeys(s.strip().lower() for s in text.split(",") if s.strip()))
    bad = [s for s in names if s not in SOURCES]
    if bad or not names:
        raise argparse.ArgumentTypeError(
            f"expected a comma-separated subset of {','.join(SOURCES)}, got {text!r}")
    return names


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="download_data.py",
        description="Download (or check) the public raw data used by the kfactors benchmark.",
    )
    p.add_argument("--only", type=_parse_only, default=SOURCES, metavar="SOURCES",
                   help="comma-separated subset of jkp,french,binance (default: all)")
    p.add_argument("--check", action="store_true",
                   help="verify the cache against manifest.json without any network access")
    p.add_argument("--config", action="append", type=Path, metavar="YAML",
                   help="benchmark config(s) whose panels to cover (repeatable; default: "
                        "configs/default.yaml, configs/statarb_sensitivity.yaml, "
                        "configs/french_robustness.yaml)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    configs = args.config or list(DEFAULT_CONFIGS)
    specs = collect_specs(configs, args.only)
    mode = "check (no downloads)" if args.check else "download missing files, then verify"
    print(f"kfactors data cache: {cache.cache_root()}  (set KFACTORS_DATA to change it)")
    print(f"mode: {mode}; sources: {','.join(args.only)}")
    print("Raw data are not part of the repository; they come from the public sources below.")
    for name in args.only:
        if not any(s["source"] == name for s in specs):
            print(f"\n[{name}] not used by {', '.join(str(Path(c).name) for c in configs)}")
    rows = [process(spec, check=args.check) for spec in specs]

    print("\nsummary")
    print(f"  {'source':<9}{'files':>8}{'size':>12}  {'cache':<9}  data behind results/")
    for r in rows:
        print(f"  {r['source']:<9}{r['files']:>8,}{_mb(r['bytes']):>12}  {r['status']:<9}  "
              f"{r['snapshot']}")
    print(f"  {'total':<9}{sum(r['files'] for r in rows):>8,}"
          f"{_mb(sum(r['bytes'] for r in rows)):>12}")
    failed = [r["source"] for r in rows if r["status"] != "ok"]
    if failed:
        print(f"\nNot ready: {', '.join(failed)}.")
        return 1
    print("\nAll selected data are in the cache and match manifest.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
