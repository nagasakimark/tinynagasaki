"""Repack the life layer so it also carries the visible surface height (for hiding cars and boats behind things).
New channels:  R = tree sway amount (as before)
               G = height of the visible surface above sea level, 1.6 m per step (0..408 m)
               B = 128 water / 64 tree canopy / 0 other
Level 0 is rebuilt from the old life PNGs + the rendered height maps; coarser levels are downsampled
(heights averaged, classes taken from the nearest pixel)."""
import json, os, sys, math
import numpy as np
from PIL import Image

G = '/home/claude/g3d'; OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/tinynagasaki/map'
M = json.load(open(f'{G}/map_rj.json')); T, ST = M['tile_px'], M['stride_px']; OV = T - ST
meta = json.load(open(f'{OUT}/meta.json')); CH = meta['chunk']; W, H = meta['width'], meta['height']
SEA = 33.15; UNIT = 1.6
cache = {}
def tile(r, c):
    if (r, c) not in cache:
        if len(cache) > 40: cache.pop(next(iter(cache)))
        p = f'{G}/render_rj/r{r:02d}_c{c:02d}_h.npy'
        cache[(r, c)] = np.load(p).astype(np.float32) if os.path.exists(p) else None
    return cache[(r, c)]

nx, ny = math.ceil(W / CH), math.ceil(H / CH)
for j in range(ny):
    for i in range(nx):
        p = f'{OUT}/0/{i}_{j}_l.png'
        if not os.path.exists(p): continue
        old = np.asarray(Image.open(p).convert('RGB'))
        h_, w_ = old.shape[:2]; X, Y = i * CH, j * CH
        xs = np.arange(X, X + w_); ys = np.arange(Y, Y + h_)
        cs = np.clip((xs - OV // 2) // ST, 0, M['cols'] - 1); rs = np.clip((ys - OV // 2) // ST, 0, M['rows'] - 1)
        hm = np.full((h_, w_), np.nan, np.float32)
        for r in np.unique(rs):
            for c in np.unique(cs):
                t = tile(int(r), int(c))
                if t is None: continue
                yy = np.nonzero(rs == r)[0]; xx = np.nonzero(cs == c)[0]
                hm[np.ix_(yy, xx)] = t[np.ix_(ys[yy] - r * ST, xs[xx] - c * ST)]
        g = np.clip(np.round(np.nan_to_num(hm - SEA, nan=0) / UNIT), 0, 255).astype(np.uint8)
        b = np.where(old[..., 2] > 127, 128, np.where(old[..., 1] > 127, 64, 0)).astype(np.uint8)
        Image.fromarray(np.stack([old[..., 0], g, b], -1)).save(p, optimize=True)
    print('row', j, flush=True)

lv = 0
while True:
    lv += 1
    if not os.path.isdir(f'{OUT}/{lv}'): break
    pnx, pny = nx, ny; nx, ny = math.ceil(nx / 2), math.ceil(ny / 2)
    for j in range(ny):
        for i in range(nx):
            can = np.zeros((2 * CH, 2 * CH, 3), np.uint8); tw = th = 0
            for dj in range(2):
                for di in range(2):
                    q = f'{OUT}/{lv - 1}/{2 * i + di}_{2 * j + dj}_l.png'
                    if os.path.exists(q):
                        a = np.asarray(Image.open(q).convert('RGB')); can[dj * CH:dj * CH + a.shape[0], di * CH:di * CH + a.shape[1]] = a
                        tw = max(tw, di * CH + a.shape[1]); th = max(th, dj * CH + a.shape[0])
            if not tw: continue
            can = can[:th, :tw]; th2, tw2 = th // 2 * 2, tw // 2 * 2; c2 = can[:th2, :tw2].astype(np.float32)
            avg = (c2[0::2, 0::2] + c2[1::2, 0::2] + c2[0::2, 1::2] + c2[1::2, 1::2]) / 4
            out = np.stack([avg[..., 0], avg[..., 1], c2[0::2, 0::2, 2]], -1).round().astype(np.uint8)
            Image.fromarray(out).save(f'{OUT}/{lv}/{i}_{j}_l.png', optimize=True)
    print('level', lv, flush=True)
json.dump(dict(unit=UNIT, sea=SEA), open(f'{OUT}/height_info.json', 'w'))
print('DONE')
