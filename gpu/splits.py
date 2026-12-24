"""SK: Pevné rozdelenie snímok na testovacie a trénovacie podmnožiny.

Test: každá 8. snímka (index % 8 == 0) zo všetkých snímok zoradených podľa mena
      — protokol Mip-NeRF 360, použitý v 3DGS [Kerbl et al. 2023].
Tréning N: zvyšné snímky. Menšie podmnožiny vznikajú postupným vyhadzovaním
      z aktuálnej množiny: každá 10. -> 0,9N, z nej každá 9. -> 0,8N, ... každá 4. -> 0,3N.
      Podmnožiny sú do seba vnorené (0,3N ⊂ 0,4N ⊂ ... ⊂ N).

Použitie:
    python gpu/splits.py <images_dir> <out.json>

EN: Fixed split of the images into test and training subsets.

Test: every 8th image (index % 8 == 0) of all images sorted by name
      (Mip-NeRF 360 protocol, used in 3DGS [Kerbl et al. 2023]).
Training N: the other images. Smaller subsets are made by gradually dropping images
      from the current set: every 10th -> 0.9N, from it every 9th -> 0.8N, ... every 4th -> 0.3N.
      The subsets are nested (0.3N ⊂ 0.4N ⊂ ... ⊂ N).
"""
import json
import sys
from pathlib import Path

TEST_EVERY = 8


def drop_every(items, k):
    """SK: Odstráni každý k-ty prvok (k-ty, 2k-ty, ...), poradie zostáva.

    EN: Removes every k-th element (k-th, 2k-th, ...), the order stays.
    """
    return [x for i, x in enumerate(items) if (i + 1) % k != 0]


def make_splits(names):
    names = sorted(names)
    test = [n for i, n in enumerate(names) if i % TEST_EVERY == 0]
    train = {"1.0": [n for i, n in enumerate(names) if i % TEST_EVERY != 0]}
    current = train["1.0"]
    for k in range(10, 3, -1):           # 10 -> 0,9N ... 4 -> 0,3N
        current = drop_every(current, k)
        train[f"0.{k - 1}"] = current
    return {"test_every": TEST_EVERY, "num_images": len(names), "test": test, "train": train}


if __name__ == "__main__":
    image_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    names = [p.name for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    splits = make_splits(names)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=1))
    print({k: len(v) for k, v in splits["train"].items()}, "test:", len(splits["test"]))
