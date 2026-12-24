"""SK: Podmnožiny série F: tri spôsoby výberu 50 trénovacích snímok (rovnaký počet, rovnaké testovacie pohľady).

rovnomerne50   rovnomerná podmnožina zo série C/E (south-building-uniform.json, kľúč "50")
skupiny50      10 skupín po 5 po sebe idúcich snímkach, medzi skupinami medzery
nahodne50_s*   náhodný výber bez opakovania, seed 0, 1, 2

Použitie: python gpu/splits_expF.py gpu/splits/south-building.json gpu/splits/south-building-uniform.json out.json

EN: Subsets of series F: three ways to choose 50 training images (same count, same test views).

rovnomerne50   uniform subset from series C/E (south-building-uniform.json, key "50")
skupiny50      10 groups of 5 consecutive images, with gaps between the groups
nahodne50_s*   random choice without repetition, seed 0, 1, 2
"""
import json
import random
import sys
from pathlib import Path


def grouped(pool, groups, size):
    """SK: V každom z `groups` rovnakých úsekov trajektórie prvých `size` snímok.

    EN: In each of `groups` equal sections of the path, the first `size` images.
    """
    return [pool[round(g * len(pool) / groups) + i] for g in range(groups) for i in range(size)]


def main(full, uniform, out):
    base, uni = json.loads(Path(full).read_text()), json.loads(Path(uniform).read_text())
    assert base["test"] == uni["test"]
    pool = base["train"]["1.0"]
    train = {"rovnomerne50": uni["train"]["50"], "skupiny50": grouped(pool, 10, 5)}
    for s in range(3):
        train[f"nahodne50_s{s}"] = sorted(random.Random(s).sample(pool, 50))
    for key, names in train.items():
        assert len(set(names)) == 50 and not set(names) & set(base["test"]), key
    Path(out).write_text(json.dumps({"test_every": base["test_every"], "num_images": base["num_images"],
                                     "test": base["test"], "train": train}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
