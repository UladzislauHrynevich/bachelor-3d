"""SK: Séria K: H2 na South Building s novými testovacími pohľadmi (Kaggle "GPU T4 x2", 12 behov, odhad asi 5 h).

Dve rozdelenia: testovacia je každá 4. snímka od pozície 2 (K2), resp. 1 (K1), teda 2 x 32 pohľadov. Ani jeden nebol
testovacím v predošlých sériách (tie používali pozície 0, 8, 16...). Zo zvyšných 96 snímok sa trénuje na 50:
rovnomerne, alebo 10 skupín po 5 (pravidlo série F). Seed 0, 1, 2. Ostatné nastavenia ako v sérii E.

EN: Series K: H2 on South Building with new test views (12 runs, about 5 h).

Two splits: every 4th image from position 2 (K2) or 1 (K1) is a test image, 2 x 32 views. None of them was a test view
in earlier series (those used positions 0, 8, 16...). 50 of the other 96 images are used for training: evenly spaced,
or 10 groups of 5 (the rule of series F). Seeds 0, 1, 2. All other settings as in series E.

    python seria_K.py <repo b71be0f> <train_3dgs.py f8285ef>
"""
import json
import os
import sys
from pathlib import Path

OFFSETS = (2, 1)
OLD = "test_idx = set(range(0, len(items), 8))"
NEW = 'test_idx = set(range(int(os.environ["TEST_OFFSET"]), len(items), 4))'


def split(names, offset):
    test = names[offset::4]
    pool = [n for i, n in enumerate(names) if i % 4 != offset]
    even = [pool[round(i * (len(pool) - 1) / 49)] for i in range(50)]
    groups = [pool[round(g * len(pool) / 10) + i] for g in range(10) for i in range(5)]
    for chosen in (even, groups):
        assert len(set(chosen)) == 50 and not set(chosen) & set(test)
    return {"test_every": 4, "num_images": len(names), "test": test, "train": {"rovnomerne50": even, "skupiny50": groups}}


def main(repo, script):
    sys.path.insert(0, f"{repo}/gpu")
    import run_repeats as rr
    base = json.loads(Path(repo, "gpu/splits/south-building.json").read_text())
    names = sorted(base["test"] + base["train"]["1.0"])
    assert len(names) == 128
    source = Path(script).read_text()
    assert source.count(OLD) == 1
    work = Path(os.environ.get("TMP_DIR", "/kaggle/temp"))
    patched = work / "train_3dgs_K.py"
    patched.write_text(source.replace(OLD, NEW))
    model, photo, downscale, _, _ = rr.SCENES["B"]
    codes = []
    for o in OFFSETS:
        kind, file = f"K{o}", work / f"splits_K{o}.json"
        file.write_text(json.dumps(split(names, o), indent=1))
        rr.SCENES[kind] = (model, photo, downscale, 32, 0.9)
        rr.JOBS[kind] = [(f"expK{o}_{k}_s{s}_n50", s, 50, key, "")
                         for s in (0, 1, 2) for k, key in (("rovnomerne", "rovnomerne50"), ("skupiny", "skupiny50"))]
        # SK: séria v dvoch reláciách: časť 1 = K2 so seedmi 0 a 1, časť 2 = všetko ostatné; behy sa nemenia
        # EN: the series in two sessions: part 1 = K2 with seeds 0 and 1, part 2 = all the rest; the runs do not change
        rr.JOBS[kind] = [j for j in rr.JOBS[kind] if (o == 2 and j[1] < 2) == (os.environ["K_PART"] == "1")]
        if not rr.JOBS[kind]:
            continue
        os.environ["TEST_OFFSET"] = str(o)
        codes.append(rr.main(kind, str(patched), str(file)))
    return max(codes)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
