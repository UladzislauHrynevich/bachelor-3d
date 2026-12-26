"""SK: Celý colmap_reference.py na malej syntetickej scéne (CPU) a voľba príznakov.

EN: The whole colmap_reference.py on a small synthetic scene (CPU) and the choice of features."""
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pycolmap = pytest.importorskip("pycolmap")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
import colmap_reference  # noqa: E402


def test_aliked_uses_the_colmap_program(tmp_path, monkeypatch):
    # SK: náhrada programu iba zapíše argumenty / EN: the stand-in program only records its arguments
    program, calls = tmp_path / "colmap", tmp_path / "calls"
    program.write_text(f"""#!/bin/sh
if [ "$1" = help ]; then echo "COLMAP 4.2.1 (Commit x without GPU support)"; else echo "$@" >> {calls}; fi
""")
    program.chmod(0o755)
    monkeypatch.setenv("COLMAP_BIN", str(program))
    *_, used = colmap_reference.extract_and_match("aliked", tmp_path / "database.db", "images", "masks")
    extract, match = calls.read_text().splitlines()
    assert extract.startswith("feature_extractor") and match.startswith("exhaustive_matcher")
    assert "ALIKED_N16ROT" in extract and "--ImageReader.mask_path masks" in extract
    assert "--FeatureExtraction.use_gpu 0" in extract and "--FeatureMatching.use_gpu 0" in match
    assert "ALIKED_LIGHTGLUE" in match
    assert used["program"].startswith("COLMAP 4.2.1")


def test_missing_program_and_unknown_features_are_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("COLMAP_BIN", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="COLMAP_BIN"):
        colmap_reference.extract_and_match("aliked", tmp_path / "database.db", "images")
    with pytest.raises(ValueError):
        colmap_reference.extract_and_match("orb", tmp_path / "database.db", "images")


@pytest.mark.parametrize("trials", [None, 1000])
def test_sift_reconstruction_of_a_textured_corner(tmp_path, monkeypatch, trials):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.delenv("FEATURES", raising=False)
    monkeypatch.setenv("MATCH_TRIALS", str(trials or ""))
    rng = np.random.default_rng(0)
    images = tmp_path / "images"
    images.mkdir()
    K = np.array([[500.0, 0, 240], [0, 500, 180], [0, 0, 1]])
    # SK: dve kolmé steny s náhodnou textúrou, kamera okolo nich krúži
    # EN: two perpendicular walls with random texture, the camera circles around them
    walls = [(np.array([[-2, -1.5, 4], [0, -1.5, 6], [0, 1.5, 6], [-2, 1.5, 4.0]])),
             (np.array([[0, -1.5, 6], [2, -1.5, 4], [2, 1.5, 4], [0, 1.5, 6.0]]))]
    textures = [cv2.GaussianBlur(cv2.resize(rng.integers(0, 255, (150, 140, 3), np.uint8), (560, 600),
                                            interpolation=cv2.INTER_NEAREST), (5, 5), 0) for _ in walls]
    for i in range(8):
        angle = np.radians(-10.5 + 3 * i)
        R = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]])
        t = np.array([0, 0, 5]) - R @ np.array([0, 0, 5])
        picture = np.zeros((360, 480, 3), np.uint8)
        for corners, texture in zip(walls, textures):
            p = (corners @ R.T + t) @ K.T
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [560, 0], [560, 600], [0, 600]]),
                                            np.float32(p[:, :2] / p[:, 2:]))
            layer = cv2.warpPerspective(texture, H, (480, 360))
            picture[layer.any(2)] = layer[layer.any(2)]
        cv2.imwrite(str(images / f"{i}.png"), picture)
    colmap_reference.main(images, tmp_path / "out", 2)
    run = json.loads((tmp_path / "out" / "colmap_run.json").read_text())
    assert run["features"] == "sift"
    assert run["match_trials"] == (trials or 10000)
    assert run["models"][0]["registered_images"] == 8 and run["unregistered_images"] == []
    # všetky snímky vidia ten istý kút / all images see the same corner
    assert run["models"][0]["neighbours"] == {f"{i}.png": 7 for i in range(8)}
