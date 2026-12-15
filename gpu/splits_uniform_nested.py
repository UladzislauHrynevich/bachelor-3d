"""Séria C: trénovacie podmnožiny, ktoré sú zároveň vnorené aj rovnomerné.

Test: rovnaký ako v gpu/splits.py (každá 8. snímka podľa mena).
Najmenšia podmnožina = rovnomerný výber np.linspace (zhodný so sériou A, napr. expA_n50).
Každá väčšia podmnožina vznikne z menšej doplnením snímok do najväčších medzier:
opakovane sa vloží snímka do stredu najdlhšej medzery (v poradí trajektórie);
pri zhode sa vyberie medzera najďalej od snímok pridaných v tom istom kroku.

Použitie:
    python gpu/splits_uniform_nested.py <splits.json zo splits.py> <out.json> 50 75 100
"""
import json
import sys

import numpy as np


def linspace_pick(n_total, n):
    return sorted(set(np.round(np.linspace(0, n_total - 1, n)).astype(int).tolist()))


def grow(selected, n_total, target):
    """Pridáva snímky do najdlhších medzier; pri zhode medzier vyberá tú, ktorá je
    najďalej od snímok pridaných v tomto kroku (aby sa dopĺňalo rovnomerne po celej trajektórii)."""
    sel = sorted(selected)
    added = []
    while len(sel) < target:
        cands = []
        pts = [-1] + sel + [n_total]
        for a, b in zip(pts, pts[1:]):
            if b - a < 2:
                continue
            mid = (a + b) // 2
            far = min((abs(mid - x) for x in added), default=n_total)
            cands.append((b - a, far, -mid, mid))
        _, _, _, mid = max(cands)
        sel = sorted(sel + [mid])
        added.append(mid)
    return sel


def make(base, sizes):
    train = base["train"]["1.0"]
    sizes = sorted(sizes)
    cur = linspace_pick(len(train), sizes[0])
    out = {str(sizes[0]): [train[i] for i in cur]}
    for s in sizes[1:]:
        cur = grow(cur, len(train), s)
        out[str(s)] = [train[i] for i in cur]
    return {"test_every": base["test_every"], "num_images": base["num_images"], "test": base["test"],
            "train": out, "method": "uniform linspace + longest-gap midpoint growth (nested)"}


if __name__ == "__main__":
    base = json.load(open(sys.argv[1]))
    res = make(base, [int(x) for x in sys.argv[3:]])
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    print({k: len(v) for k, v in res["train"].items()})
