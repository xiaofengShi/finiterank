import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_evidence_manifest as manifest  # noqa: E402


def test_build_hashes_every_file_and_verify_detects_a_change(tmp_path, monkeypatch):
    monkeypatch.setattr(manifest, "ROOT", tmp_path)
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "p.json").write_text("[]")
    claims = tmp_path / "claims.csv"
    claims.write_text("claim_id,section,claim,evidence,protocol,scope\nC1,s,c,a.json,p.json,x\nC2,s,c,a.json,,x\n")
    built = manifest.build(claims)
    assert sorted(built["files"]) == ["a.json", "p.json"] and built["by_claim"]["C2"] == ["a.json"]
    path = tmp_path / "m.json"
    path.write_text(json.dumps(built))
    assert manifest.verify(path) == []
    (tmp_path / "a.json").write_text("{\"x\": 1}")
    assert manifest.verify(path) == ["a.json"]


def test_missing_evidence_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(manifest, "ROOT", tmp_path)
    claims = tmp_path / "claims.csv"
    claims.write_text("claim_id,section,claim,evidence,protocol,scope\nC1,s,c,gone.json,,x\n")
    with pytest.raises(FileNotFoundError, match="C1"):
        manifest.build(claims)
