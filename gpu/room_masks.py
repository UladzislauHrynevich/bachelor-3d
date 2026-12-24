"""SK: Masky obrazoviek pre COLMAP (vlastná izba, video b0c8b72a, 300 snímok).

Monitor a notebook ukazovali rovnaký obraz a COLMAP ich spájal, preto bol stôl v rekonštrukcii naklonený.
Obrazovka sa hľadá podľa farby (svetlá modrá), prahy sú nastavené na túto scénu. Výstup: <snímka>.jpg.png,
0 = plocha sa nepoužije. Prepis notebooku room-screen-masks (Kaggle, 23.12.2026: 49 z 300 snímok s maskou).

    python gpu/room_masks.py priecinok_snimok masky

EN: Screen masks for COLMAP (own room, video b0c8b72a, 300 images).

The monitor and the laptop showed the same picture and COLMAP matched them, so the table was tilted in the
reconstruction. A screen is found by colour (light blue), the thresholds are set for this scene. Output:
<image>.jpg.png, 0 = the area is not used. Rewritten from the notebook room-screen-masks (Kaggle, 23.12.2026:
49 of 300 images with a mask).
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def screen(im):
    """SK: 1 tam, kde je obrazovka (rozšírená o okraj), inak 0.

    EN: 1 where there is a screen (widened by a margin), otherwise 0.
    """
    h, w = im.shape[:2]
    s = cv2.resize(im, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    H = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    area = s.shape[0] * s.shape[1]
    b = ((H[..., 0] >= 80) & (H[..., 0] <= 115) & (H[..., 1] >= 55) & (H[..., 2] >= 165)).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(b)
    out = np.zeros_like(b)
    for k in range(1, n):
        if stats[k, 4] < .012 * area:
            continue
        c, _ = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(c, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        full = cv2.contourArea(c) / max(1, cv2.contourArea(hull))
        if full > .88:
            cv2.fillConvexPoly(out, hull, 1)  # jedna obrazovka / one screen
        elif full > .55:
            # SK: dve dotýkajúce sa obrazovky: obrys s vyplnenými dierami
            # EN: two touching screens: outline with the holes filled
            cv2.drawContours(out, [c], -1, 1, -1)
    return cv2.resize(cv2.dilate(out, np.ones((9, 9), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST)


def main(images, masks):
    masks = Path(masks)
    masks.mkdir(parents=True, exist_ok=True)
    frames = sorted(Path(images).glob("*.jpg"))
    hit = []
    for p in frames:
        m = screen(cv2.imread(str(p)))
        cv2.imwrite(str(masks / (p.name + ".png")), 255 * (1 - m))
        if m.any():
            hit.append(f"{p.stem}:{m.mean() * 100:.0f}%")
    print(f"FRAMES {len(frames)} MASKED {len(hit)}", *hit)


if __name__ == "__main__":
    main(*sys.argv[1:3])
