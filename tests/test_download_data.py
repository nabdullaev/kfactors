"""Offline tests of scripts/download_data.py (download, --check, --only, manifest mismatch).

A fake HTTP layer serves the tiny JKP and French fixtures of tests/fixtures/ (as in
test_loaders.py), so the real cache and loader code runs without network access.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from kfactors.data import cache, loaders

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "download_data.py"
FIX = Path(__file__).resolve().parent / "fixtures"

# The wheel job of the CI copies tests/ without scripts/.
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="scripts/download_data.py not found")

CONFIG = """
name: fixtures
real:
  panels:
    - {name: fx_jkp, source: jkp, args: {}}
    - {name: fx_french, source: french, args: {dataset: 100_size_bm, freq: daily}}
    - {name: fx_synthetic, source: synthetic, args: {}}
"""


@pytest.fixture
def dd():
    spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setenv("KFACTORS_DATA", str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "_sleep", lambda s: None)
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        if url.startswith(loaders.JKP_BASE):
            path = FIX / "jkp" / "usa_all_factors_monthly_vw_cap.zip"
        elif url.startswith(loaders.FRENCH_BASE):
            path = FIX / "french" / url[len(loaders.FRENCH_BASE):]
        else:
            return 404, b"", {}
        return (200, path.read_bytes(), {}) if path.exists() else (404, b"", {})

    monkeypatch.setattr(cache, "_http_get", fake_get)
    cfg = tmp_path / "fixtures.yaml"
    cfg.write_text(CONFIG, encoding="utf-8")
    return calls, ["--config", str(cfg)], tmp_path / "cache"


def test_download_then_check_offline_and_detect_mismatch(dd, served, capsys):
    calls, cfg, root = served
    # empty cache: --check fails and never touches the network
    assert dd.main([*cfg, "--check"]) == 1
    assert calls == []
    # a normal run downloads each file once and verifies it against the manifest
    assert dd.main(cfg) == 0
    assert len(calls) == 2
    out = capsys.readouterr().out
    assert out.count("0 already cached, 1 downloaded") == 2
    assert "no reference" in out  # the fixture panels are not part of results/
    # with a complete cache neither mode downloads anything
    assert dd.main([*cfg, "--check"]) == 0
    assert dd.main(cfg) == 0
    assert len(calls) == 2
    # a file that no longer matches its manifest entry fails the check of its source only
    man_path = root / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["jkp/usa_all_factors_monthly_vw_cap.zip"]["sha256"] = "0" * 64
    man_path.write_text(json.dumps(man), encoding="utf-8")
    capsys.readouterr()
    assert dd.main([*cfg, "--check"]) == 1
    assert "SHA-256 or size differs from manifest.json" in capsys.readouterr().out
    assert dd.main([*cfg, "--check", "--only", "french"]) == 0
    assert len(calls) == 2


def test_snapshot_difference_is_reported_but_not_an_error(dd, served, capsys, monkeypatch):
    _, cfg, _ = served
    other = {"panel": "jkp_other", "source": "jkp", "args": {}, "files": 1, "bytes": 1,
             "digest": "0" * 64, "fingerprint": "0" * 20}
    monkeypatch.setattr(dd, "REFERENCE", (other,))
    assert dd.main([*cfg, "--only", "jkp"]) == 0
    out = capsys.readouterr().out
    assert "DIFFERS from the data behind results/ (jkp_other" in out


def test_default_configs_match_the_results_snapshot(dd):
    """The panels of the shipped configs are the ones whose data hashes the script knows."""
    specs = dd.collect_specs(dd.DEFAULT_CONFIGS, dd.SOURCES)
    assert [s["source"] for s in specs] == ["jkp", "french", "binance"]
    assert all(dd.reference_for(s) is not None for s in specs)


def test_only_rejects_unknown_sources(dd):
    with pytest.raises(SystemExit):
        dd.build_parser().parse_args(["--only", "jkp,crsp"])
