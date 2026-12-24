"""SK: Kontrola hĺbky modelu 3DGS podľa bodov COLMAP: hľadá „hmlu“ a plávajúce gaussiány pred povrchom.

PSNR porovnáva len farbu. Gaussián visiaci pred stenou s podobnou farbou PSNR takmer nezmení, ale z iného miesta ho
používateľ vidí ako hmlu. Tu sa v každom hodnotenom pohľade porovná očakávaná hĺbka modelu so vzdialenosťou bodov
COLMAP, ktoré snímka naozaj vidí.

    fog_share     podiel bodov, kde je model aspoň o 20 % bližšie ku kamere než bod
    hole_share    podiel bodov, kde model takmer nič nevykreslil (alfa < 0,5)
    depth_error   medián |hĺbka modelu - hĺbka bodu| / hĺbka bodu (len body s alfou >= 0,5)

Obmedzenie: na stenách bez textúry COLMAP body nemá, preto sa tam hmla nemeria.

EN: Depth check of a 3DGS model against COLMAP points: finds "fog" and gaussians floating in front of a surface.

PSNR compares colour only. A gaussian hanging in front of a wall of a similar colour hardly changes PSNR, but from
another place the user sees it as fog. Here the expected depth of the model is compared in every evaluated view with
the distance of the COLMAP points that the image really sees.

    fog_share     share of points where the model is at least 20 % closer to the camera than the point
    hole_share    share of points where the model drew almost nothing (alpha < 0.5)
    depth_error   median |model depth - point depth| / point depth (only points with alpha >= 0.5)

Limitation: COLMAP has no points on walls without texture, so fog is not measured there.
"""
import numpy as np

NEAR = 0.8  # model bližšie než 80 % hĺbky bodu = hmla / model closer than 80 % of the point depth = fog
MIN_ALPHA = 0.5


def depth_errors(depth, alpha, points, viewmat, K):
    """SK: Pomer hĺbky modelu k hĺbke bodu a alfa pre každý bod, ktorý padne do obrazu.

    EN: Ratio of model depth to point depth, and alpha, for every point that falls into the image."""
    if len(points) == 0:
        return np.zeros((0, 2))
    camera = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    camera = camera[camera[:, 2] > 1e-6]
    pixel = camera @ np.asarray(K).T
    # SK: stred prvého pixelu má v COLMAP aj v gsplat súradnicu 0,5
    # EN: the centre of the first pixel is at 0.5 in both COLMAP and gsplat
    x = np.floor(pixel[:, 0] / pixel[:, 2]).astype(int)
    y = np.floor(pixel[:, 1] / pixel[:, 2]).astype(int)
    inside = (x >= 0) & (x < depth.shape[1]) & (y >= 0) & (y < depth.shape[0])
    x, y, z = x[inside], y[inside], camera[inside, 2]
    return np.stack([depth[y, x] / z, alpha[y, x]], axis=1)


def summarize_depth(views):
    """SK: Súhrn cez pohľady; None, ak v nich nie je žiadny bod COLMAP.

    EN: Summary over the views; None if they contain no COLMAP point."""
    rows = np.concatenate(views) if views else np.zeros((0, 2))
    if len(rows) == 0:
        return {"fog_share": None, "hole_share": None, "depth_error": None}
    ratio, solid = rows[:, 0], rows[:, 1] >= MIN_ALPHA
    return {
        "fog_share": round(float((solid & (ratio < NEAR)).mean()), 4),
        "hole_share": round(float((~solid).mean()), 4),
        "depth_error": round(float(np.median(np.abs(ratio[solid] - 1))), 4) if solid.any() else None,
    }
