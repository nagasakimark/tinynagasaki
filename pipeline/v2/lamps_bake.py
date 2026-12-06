"""Bake street-lamp light into the life layer's R channel (on non-tree pixels; trees keep R = sway).
Lamps every ~30 m along both kerbs of every road in roads.json (not in tunnels): a pool of light on the road
and a bright lamp head 8 m up. Rebuilds the coarser life levels afterwards."""
import json, os, math
import numpy as np
from PIL import Image
OUT = '/home/claude/tinynagasaki/map'; CH = 512
meta = json.load(open(f'{OUT}/meta.json')); W, H = meta['width'], meta['height']
R_, U_, S = np.array(meta['right']), np.array(meta['up']), meta['m_per_px']
P = lambda de, dn: (np.array([de * R_[0] + dn * R_[1]]) / S, -(de * U_[0] + dn * U_[1]) / S)
UPPX = U_[2] / S
roads = json.load(open(f'{OUT}/roads.json'))
from scipy import ndimage
G = '/home/claude/g3d'; MJ = json.load(open(f'{G}/map_rj.json')); T, ST = MJ['tile_px'], MJ['stride_px']; OV = T - ST; SEA = 33.15
_tc = {}
def rtile(r, c):
    if (r, c) not in _tc:
        if len(_tc) > 30: _tc.pop(next(iter(_tc)))
        p = f'{G}/render_rj/r{r:02d}_c{c:02d}_h.npy'
        _tc[(r, c)] = np.load(p).astype(np.float32) if os.path.exists(p) else None
    return _tc[(r, c)]
def heights(X, Y, w_, h_):
    out = np.full((h_, w_), np.nan, np.float32)
    xs = np.arange(X, X + w_); ys = np.arange(Y, Y + h_)
    cs = np.clip((xs - OV // 2) // ST, 0, MJ['cols'] - 1); rs = np.clip((ys - OV // 2) // ST, 0, MJ['rows'] - 1)
    for r in np.unique(rs):
        for c in np.unique(cs):
            t = rtile(int(r), int(c))
            if t is None: continue
            yy = np.nonzero(rs == r)[0]; xx = np.nonzero(cs == c)[0]
            yi = np.clip(ys[yy] - r * ST, 0, T - 1); xi = np.clip(xs[xx] - c * ST, 0, T - 1)
            out[np.ix_(yy, xx)] = t[np.ix_(yi, xi)]
    return out
def hsh(a, b, k=0): return ((np.sin(a * 127.1 + b * 311.7 + k * 74.7) * 43758.5453) % 1 + 1) % 1
lamps = []      # x, y (ground), strength
rng = np.random.default_rng(7)
for i, f in enumerate(roads['p']):
    if roads['t'][i]: continue
    a = np.array(f).reshape(-1, 4); w = roads['w'][i]
    seg = np.hypot(*np.diff(a[:, 2:4], axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] < 10: continue
    step = 30 if w >= 8 else 40
    for s in np.arange(rng.uniform(0, step), cum[-1], step):
        k = min(len(seg) - 1, np.searchsorted(cum, s, 'right') - 1); t = (s - cum[k]) / max(seg[k], 1e-3)
        x, y = a[k, :2] + (a[k + 1, :2] - a[k, :2]) * t
        de, dn = a[k + 1, 2:4] - a[k, 2:4]; L = math.hypot(de, dn) or 1; de /= L; dn /= L
        for side in (-1, 1):
            o = side * (w / 2 + 0.5)
            ox = (-dn * o * R_[0] + de * o * R_[1]) / S; oy = -(-dn * o * U_[0] + de * o * U_[1]) / S
            lamps.append((x + ox, y + oy, 1.0 if w >= 8 else 0.75))
lamps = np.array(lamps); print('lamps', len(lamps))
# stamps
def stamp(rx, ry):
    yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1].astype(np.float32)
    return np.clip(1 - np.hypot(xx / rx, yy / ry), 0, 1) ** 1.6
POOL = stamp(26, 16) * 0.42; HEAD = stamp(4, 4); HEADUP = int(round(8 * UPPX))
cells = {}
for x, y, st in lamps:
    cells.setdefault((int(x // CH), int(y // CH)), []).append((x, y, st))
nx, ny = math.ceil(W / CH), math.ceil(H / CH)
touched = []
for j in range(ny):
    for i in range(nx):
        p = f'{OUT}/0/{i}_{j}_l.png'
        if not os.path.exists(p): continue
        L = np.asarray(Image.open(p).convert('RGB')).copy(); h_, w_ = L.shape[:2]
        acc = np.zeros((h_ + 120, w_ + 120), np.float32)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for x, y, st in cells.get((i + di, j + dj), []):
                    for stmp, cy in ((POOL, y), (HEAD, y - HEADUP)):
                        sy, sx = stmp.shape; X = int(round(x - i * CH)) + 60 - sx // 2; Y = int(round(cy - j * CH)) + 60 - sy // 2
                        if X < 0 or Y < 0 or X + sx > acc.shape[1] or Y + sy > acc.shape[0]: continue
                        acc[Y:Y + sy, X:X + sx] = np.maximum(acc[Y:Y + sy, X:X + sx], stmp * st)
        acc = acc[60:60 + h_, 60:60 + w_]
        M_ = 72; Hm = heights(i * CH - M_, j * CH - M_, w_ + 2 * M_, h_ + 2 * M_)
        Hf = np.nan_to_num(Hm, nan=SEA)
        ground = ndimage.grey_opening(Hf, size=(121, 121))
        above = (Hf - ground)[M_:M_ + h_, M_:M_ + w_]
        drop = (Hf[M_:M_ + h_, M_:M_ + w_] - Hf[M_ + 5:M_ + 5 + h_, M_:M_ + w_])        # height falls just below = a wall facing us
        col = np.asarray(Image.open(f'{OUT}/0/{i}_{j}.webp').convert('RGB')).astype(np.int16)
        green = (col[..., 1] > col[..., 0] + 12) & (col[..., 1] > col[..., 2] + 4)
        tree = np.abs(L[..., 2].astype(int) - 64) < 20
        water = L[..., 2] > 100
        bld = (above > 4) & ~tree & ~water & ~green
        wall = bld & (drop > 1.2)
        yy, xx = np.mgrid[j * CH:j * CH + h_, i * CH:i * CH + w_].astype(np.float64)
        cx, cy = np.floor(xx / 5), np.floor(yy / 7.73); fx, fy = xx / 5 - cx, yy / 7.73 - cy
        win = (fx > .22) & (fx < .78) & (fy > .28) & (fy < .74)
        mood = hsh(np.floor(xx / 46), np.floor(yy / 60), 3)
        lit = hsh(cx, cy, 1) < .22 + .38 * mood
        windows = wall & win & lit
        ground_lvl = above < 2.5
        lampl = np.where(ground_lvl | (acc > .8), acc, 0)                                    # pools only on the road, lamp heads always
        light = np.maximum(lampl, windows * 0.85)
        L[..., 0] = np.where(tree, L[..., 0], np.where(water, 0, np.round(light * 255))).astype(np.uint8)
        Image.fromarray(L).save(p, optimize=True); touched.append((i, j))
    print('row', j, flush=True)
# coarser life levels: average R and G, nearest B
lv = 0; pnx, pny = nx, ny
while os.path.isdir(f'{OUT}/{lv + 1}'):
    lv += 1; pnx, pny = math.ceil(pnx / 2), math.ceil(pny / 2)
    for j in range(pny):
        for i in range(pnx):
            can = np.zeros((2 * CH, 2 * CH, 3), np.uint8); tw = th = 0
            for dj in range(2):
                for di in range(2):
                    q = f'{OUT}/{lv - 1}/{2 * i + di}_{2 * j + dj}_l.png'
                    if os.path.exists(q):
                        a = np.asarray(Image.open(q).convert('RGB')); can[dj * CH:dj * CH + a.shape[0], di * CH:di * CH + a.shape[1]] = a
                        tw = max(tw, di * CH + a.shape[1]); th = max(th, dj * CH + a.shape[0])
            if not tw: continue
            c2 = can[:th // 2 * 2, :tw // 2 * 2].astype(np.float32)
            avg = (c2[0::2, 0::2] + c2[1::2, 0::2] + c2[0::2, 1::2] + c2[1::2, 1::2]) / 4
            mx = np.maximum(np.maximum(c2[0::2, 0::2, 0], c2[1::2, 0::2, 0]), np.maximum(c2[0::2, 1::2, 0], c2[1::2, 1::2, 0]))
            r = np.where(np.abs(c2[0::2, 0::2, 2] - 64) < 20, avg[..., 0], (avg[..., 0] + mx) / 2)     # keep lamps visible when zoomed out
            Image.fromarray(np.stack([r, avg[..., 1], c2[0::2, 0::2, 2]], -1).round().astype(np.uint8)).save(f'{OUT}/{lv}/{i}_{j}_l.png', optimize=True)
    print('level', lv, flush=True)
print('DONE')
