import json
from pathlib import Path

from gpu.splits_expF import grouped, main

SPLITS = Path(__file__).resolve().parents[1] / "gpu" / "splits"


def test_committed_expf_splits_are_reproducible(tmp_path):
    out = tmp_path / "out.json"
    main(SPLITS / "south-building.json", SPLITS / "south-building-uniform.json", out)
    assert json.loads(out.read_text()) == json.loads((SPLITS / "south-building-expF.json").read_text())


def test_grouped_takes_consecutive_runs():
    pool = list(range(112))
    picked = grouped(pool, 10, 5)
    assert len(set(picked)) == 50
    assert picked[:5] == [0, 1, 2, 3, 4] and picked[5] == 11
