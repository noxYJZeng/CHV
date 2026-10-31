import subprocess
import sys
from pathlib import Path

from chv.scripts.compare_reports import compare

ROOT = Path(__file__).resolve().parents[1]


def test_compare_reports_flags_numbers_and_keys_but_not_paths():
    a = {"bank": "/home/a/dev.jsonl", "delta_ha": -0.016, "ci95": [-0.03, -0.0001], "decision": "evidence_of_harm"}
    assert compare(a, {**a, "bank": "results/banks/dev.jsonl"}) == []
    assert compare({**a, "delta_ha": -0.017}, a) == ["/delta_ha: -0.017 vs -0.016"]
    assert compare({**a, "decision": "inconclusive"}, a) == ["/decision: 'inconclusive' vs 'evidence_of_harm'"]
    assert compare({**a, "extra": 1}, a) == ["/extra: only in new"]
    assert compare({"x": [1, 2]}, {"x": [1]}) == ["/x: length 2 vs 1"]


def test_stage1_tables_match_committed_file(tmp_path):
    out = tmp_path / "t.md"
    subprocess.run([sys.executable, "-m", "chv.scripts.stage1_tables", "--results", str(ROOT / "results"), "--out", str(out)],
                   check=True, capture_output=True, cwd=ROOT)
    text = out.read_text()
    assert text == (ROOT / "results/STAGE1_TABLES.md").read_text()
    assert "| Delta_HA (CHV - SFT) | -0.0161 | -0.0170 |" in text and "| Decision | evidence_of_harm | evidence_of_harm |" in text


def test_reproduction_script_parses():
    subprocess.run(["bash", "-n", str(ROOT / "chv/reproduce_stage1_analysis.sh")], check=True)
