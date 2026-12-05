"""Stitch the tinyRJ-angle map into a tile pyramid.

- AI tiles (gen_rj) are colour-matched to each other, then feather-blended across their 128 px overlaps.
- Where no AI tile exists, the Google 3D render shows through (lightly brightened), and sea is painted flat.
- Also writes a 'life' pyramid (R = tree sway amount, G = canopy, B = water) and outline.json of the AI area.

usage: python stitch_rj.py [out_dir]
"""
import sys, os, json, math, glob
from functools import lru_cache
import numpy as np
from PIL import Image
from scipy import ndimage

G = '/home/claude/g3d'
OUT = sys.argv[1] if len(sys.argv) > 1 else f'{G}/pyr_rj'
MAP = json.load(open(f'{G}/map_rj.json'))
T, ST = MAP['tile_px'], MAP['stride_px']; OV = T - ST
W, H = MAP['width_px'], MAP['height_px']; ROWS, COLS = MAP['rows'], MAP['cols']
SEA = float(open(f'{G}/sea_level.txt').read())
CH = 512
EMPTY = np.array([214, 228, 236], np.float32)          # light sky-blue paper where there is no 3D data

gen_ids = {os.path.basename(p)[:-4] for p in glob.glob(f'{G}/gen_rj/*.png')}
sea_ids = set()
for l in open(f'{G}/gen_rj.jsonl'):
    j = json.loads(l)
    if j.get('skip') and j.get('sea', 0) > 0.5: sea_ids.add(j['id'])

# ---------- colour matching between AI tiles (Lab mean/std, 60% toward the median) ----------
def to_lab(rgb):
    c = rgb / 255.0; c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

def from_lab(lab):
    fy = (lab[..., 0] + 16) / 116; fx = fy + lab[..., 1] / 500; fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1); xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    c = xyz @ M.T; c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(c * 255, 0, 255)

stats_f = f'{G}/gen_rj_stats.json'
stats = json.load(open(stats_f)) if os.path.exists(stats_f) else {}
for tid in sorted(gen_ids):
    if tid in stats: continue
    a = np.asarray(Image.open(f'{G}/gen_rj/{tid}.png').convert('RGB').resize((256, 256)), np.float32)
    lab = to_lab(a).reshape(-1, 3); stats[tid] = [lab.mean(0).tolist(), lab.std(0).tolist()]
json.dump(stats, open(stats_f, 'w'))
if stats:
    med_m = np.median([stats[t][0] for t in gen_ids], 0); med_s = np.median([stats[t][1] for t in gen_ids], 0)

ren_stats = []
for p in sorted(glob.glob(f'{G}/render_rj/*.png'))[::6]:
    a = np.asarray(Image.open(p).convert('RGB').resize((128, 128)), np.float32)
    if a.std() < 5: continue
    lab = to_lab(a).reshape(-1, 3); ren_stats.append((lab.mean(0), lab.std(0)))
REN_M = np.median([r[0] for r in ren_stats], 0); REN_S = np.median([r[1] for r in ren_stats], 0)

def ramp(n):
    x = np.clip((np.arange(n) + 0.5) / OV, 0, 1); return x * x * (3 - 2 * x)
R1 = ramp(T); WTILE = np.minimum.outer(np.minimum(R1, R1[::-1]), np.minimum(R1, R1[::-1])).astype(np.float32)

def edge_weight(r, c):
    """Feather only on sides that have a neighbouring tile; map-border sides stay at full weight."""
    w = WTILE.copy()
    one = np.ones(T, np.float32)
    rx = np.minimum(R1 if c > 0 else one, R1[::-1] if c < COLS - 1 else one)
    ry = np.minimum(R1 if r > 0 else one, R1[::-1] if r < ROWS - 1 else one)
    return np.minimum.outer(ry, rx).astype(np.float32)

@lru_cache(maxsize=96)
def gen_img(tid):
    g = np.asarray(Image.open(f'{G}/gen_rj/{tid}.png').convert('RGB').resize((T, T), Image.LANCZOS), np.float32)
    m, s = np.array(stats[tid][0]), np.array(stats[tid][1])
    lab = to_lab(g); k = 0.6
    tm = m + (med_m - m) * k; ts = s + (med_s - s) * k
    lab = (lab - m) / np.maximum(s, 1e-3) * ts + tm
    return from_lab(lab).astype(np.float32)

def best_path(cost):
    """Min-cost top-to-bottom path through cost[rows, cols], moving at most 1 column per row. Returns column per row."""
    n, m = cost.shape; acc = cost.copy(); back = np.zeros((n, m), np.int8)
    for i in range(1, n):
        prev = acc[i - 1]; l = np.r_[np.inf, prev[:-1]]; r = np.r_[prev[1:], np.inf]
        st = np.stack([l, prev, r]); k = st.argmin(0); acc[i] += st[k, np.arange(m)]; back[i] = k - 1
    path = np.zeros(n, np.int32); path[-1] = int(acc[-1].argmin())
    for i in range(n - 1, 0, -1): path[i - 1] = path[i] + back[i, path[i]]
    return path

def seam_cost(a, b):
    d = np.abs(a - b).sum(-1)
    d = ndimage.uniform_filter(d, 7)
    m = d.shape[1]; edge = np.minimum(np.arange(m), np.arange(m)[::-1])
    d = d + np.where(edge < 10, 400.0, 0.0)[None, :]     # keep the cut away from the overlap's outer edges
    return d

@lru_cache(maxsize=None)
def seam_v(r, c):
    """Cut between (r,c) and (r,c+1): column inside the overlap (0..OV-1) for each row of the tiles."""
    a = gen_img(f'r{r:02d}_c{c:02d}')[:, ST:]; b = gen_img(f'r{r:02d}_c{c + 1:02d}')[:, :OV]
    return best_path(seam_cost(a, b))

@lru_cache(maxsize=None)
def seam_h(r, c):
    """Cut between (r,c) and (r+1,c): row inside the overlap for each column."""
    a = gen_img(f'r{r:02d}_c{c:02d}')[ST:, :]; b = gen_img(f'r{r + 1:02d}_c{c:02d}')[:OV, :]
    return best_path(seam_cost(a.transpose(1, 0, 2), b.transpose(1, 0, 2)))

def gen_weight(r, c):
    """Ownership mask from the cut paths toward AI neighbours, softened by 2 px; feathered toward non-AI neighbours."""
    has = lambda rr, cc: 0 <= rr < ROWS and 0 <= cc < COLS and f'r{rr:02d}_c{cc:02d}' in gen_ids
    M = np.ones((T, T), np.float32); X = np.arange(T)[None, :]; Y = np.arange(T)[:, None]
    if has(r, c + 1): M *= (X < ST + seam_v(r, c)[:, None])
    if has(r, c - 1): M *= (X >= seam_v(r, c - 1)[:, None])
    if has(r + 1, c): M *= (Y < ST + seam_h(r, c)[None, :])
    if has(r - 1, c): M *= (Y >= seam_h(r - 1, c)[None, :])
    M = ndimage.gaussian_filter(M, 2.0)
    one = np.ones(T, np.float32)
    rx = np.minimum(R1 if (c > 0 and not has(r, c - 1)) else one, R1[::-1] if (c < COLS - 1 and not has(r, c + 1)) else one)
    ry = np.minimum(R1 if (r > 0 and not has(r - 1, c)) else one, R1[::-1] if (r < ROWS - 1 and not has(r + 1, c)) else one)
    return (M * np.minimum.outer(ry, rx)).astype(np.float32)

@lru_cache(maxsize=64)
def load(tid):
    r, c = int(tid[1:3]), int(tid[5:7])
    hp = f'{G}/render_rj/{tid}_h.npy'
    if not os.path.exists(hp): return None
    h = np.load(hp).astype(np.float32)
    ren = np.asarray(Image.open(f'{G}/render_rj/{tid}.png').convert('RGB'), np.float32)
    gen = gen_img(tid) if tid in gen_ids else None
    gw = gen_weight(r, c) if tid in gen_ids else None
    # fill layer: the Google render, moved halfway toward the AI tiles' colours; sea painted flat
    lab = to_lab(ren)
    lab = (lab - REN_M) / np.maximum(REN_S, 1e-3) * (REN_S + (med_s - REN_S) * 0.2) + (REN_M + (med_m - REN_M) * 0.5)
    fill = from_lab(lab).astype(np.float32)
    hh = np.nan_to_num(h, nan=SEA)
    flat = np.abs(hh - ndimage.uniform_filter(hh, 7)) < 0.5
    water = (hh < SEA + 2.0) & flat & ~np.isnan(h)
    water = ndimage.binary_closing(water, iterations=3) & (hh < SEA + 2.5)
    water = ndimage.binary_opening(water, iterations=1)
    WATER = np.array([46, 128, 196], np.float32)
    fill[water] = WATER * 0.88 + fill[water] * 0.12
    empty = np.isnan(h)
    fill[empty] = EMPTY
    return dict(r=r, c=c, h=h, fill=fill, gen=gen, gw=gw, water=water, empty=empty, w=edge_weight(r, c))

def chunk(X, Y):
    w_, h_ = min(CH, W - X), min(CH, H - Y)
    accG = np.zeros((h_, w_, 3), np.float32); wG = np.zeros((h_, w_), np.float32)
    accF = np.zeros((h_, w_, 3), np.float32); wF = np.zeros((h_, w_), np.float32)
    emp = np.zeros((h_, w_), np.float32); water = np.zeros((h_, w_), np.float32); hmap = np.full((h_, w_), np.nan, np.float32); hw = np.zeros((h_, w_), np.float32)
    for r in range(max(0, (Y - T) // ST), min(ROWS, (Y + h_) // ST + 1)):
        for c in range(max(0, (X - T) // ST), min(COLS, (X + w_) // ST + 1)):
            tx, ty = c * ST, r * ST
            x0, x1 = max(X, tx), min(X + w_, tx + T); y0, y1 = max(Y, ty), min(Y + h_, ty + T)
            if x0 >= x1 or y0 >= y1: continue
            d = load(f'r{r:02d}_c{c:02d}')
            if d is None: continue
            sl = (slice(y0 - ty, y1 - ty), slice(x0 - tx, x1 - tx)); dl = (slice(y0 - Y, y1 - Y), slice(x0 - X, x1 - X))
            w = d['w'][sl]
            accF[dl] += d['fill'][sl] * w[..., None]; wF[dl] += w
            water[dl] += d['water'][sl] * w; emp[dl] += d['empty'][sl] * w
            better = w > hw[dl]; hh = hmap[dl]; hh[better] = d['h'][sl][better]; hmap[dl] = hh; hw[dl] = np.maximum(hw[dl], w)
            if d['gen'] is not None:
                gw = d['gw'][sl] * ~d['empty'][sl]; accG[dl] += d['gen'][sl] * gw[..., None]; wG[dl] += gw
    F = np.where(wF[..., None] > 0, accF / np.maximum(wF, 1e-6)[..., None], EMPTY)
    Gn = accG / np.maximum(wG, 1e-6)[..., None]
    a = np.clip(wG, 0, 1)[..., None]
    img = Gn * a + F * (1 - a)
    wat = (water / np.maximum(wF, 1e-6)) > 0.5
    alpha = np.where(wF > 0, 1 - emp / np.maximum(wF, 1e-6), 0.0)
    alpha = np.clip(np.maximum(alpha, a[..., 0]), 0, 1)
    img = np.concatenate([img, alpha[..., None] * 255], -1)
    return img, a[..., 0], wat, hmap

def life(img, gen_a, wat):
    hsv = np.asarray(Image.fromarray(img[..., :3].astype(np.uint8)).convert('HSV'), np.float32)
    hue = hsv[..., 0] * 360 / 255; sat = hsv[..., 1] / 255; val = hsv[..., 2] / 255
    canopy = (hue > 60) & (hue < 165) & (sat > 0.35) & (val > 0.16) & (gen_a > 0.5) & ~wat
    canopy = ndimage.binary_opening(canopy, iterations=1)
    core = ndimage.binary_erosion(canopy, iterations=3)        # hold still at canopy edges (next to roofs and roads)
    sway = np.where(core, 1.0, np.where(canopy, 0.35, 0.0))
    blue = (img[..., 2] > img[..., 0] + 25) & (img[..., 2] > 90)
    water = wat & blue
    return np.stack([sway * 255, canopy * 255, water * 255], -1).astype(np.uint8)

def build():
    os.makedirs(f'{OUT}/0', exist_ok=True)
    nx, ny = math.ceil(W / CH), math.ceil(H / CH)
    for j in range(ny):
        for i in range(nx):
            img, ga, wat, hm = chunk(i * CH, j * CH)
            Image.fromarray(img.round().astype(np.uint8), 'RGBA').save(f'{OUT}/0/{i}_{j}.webp', quality=86, method=4, alpha_quality=60)
            Image.fromarray(life(img, ga, wat)).save(f'{OUT}/0/{i}_{j}_l.png', optimize=True)
        print('row', j, '/', ny, flush=True)
    # coarser levels by 2x2 downsampling
    lv = 0
    while max(nx, ny) > 1:
        lv += 1; os.makedirs(f'{OUT}/{lv}', exist_ok=True)
        px, py = nx, ny; nx, ny = math.ceil(nx / 2), math.ceil(ny / 2)
        for j in range(ny):
            for i in range(nx):
                for suf, ext in (('', 'webp'), ('_l', 'png')):
                    tiles = [[None, None], [None, None]]; tw = th = 0
                    canvas = Image.new('RGBA' if suf == '' else 'RGB', (CH * 2, CH * 2), (0, 0, 0, 0) if suf == '' else (0, 0, 0))
                    for dj in range(2):
                        for di in range(2):
                            p = f'{OUT}/{lv - 1}/{2 * i + di}_{2 * j + dj}{suf}.{ext}'
                            if os.path.exists(p):
                                im = Image.open(p).convert('RGBA' if suf == '' else 'RGB'); canvas.paste(im, (di * CH, dj * CH))
                                tw = max(tw, di * CH + im.width); th = max(th, dj * CH + im.height)
                    canvas = canvas.crop((0, 0, tw, th))
                    out = canvas.resize((max(1, tw // 2), max(1, th // 2)), Image.LANCZOS if suf == '' else Image.BILINEAR)
                    if suf == '': out.save(f'{OUT}/{lv}/{i}_{j}.webp', quality=86, method=4, alpha_quality=60)
                    else: out.save(f'{OUT}/{lv}/{i}_{j}_l.png', optimize=True)
    meta = dict(width=W, height=H, chunk=CH, levels=lv + 1, m_per_px=MAP['m_per_px'], heading_deg=MAP['heading_deg'],
                pitch_deg=MAP['pitch_deg'], right=MAP['right'], up=MAP['up'], x0=MAP['x0'], v1=MAP['v1'],
                lat0=MAP['lat0'], lon0=MAP['lon0'], empty=[int(v) for v in EMPTY],
                data_poly=[[round((np.array([e, n, SEA]) @ np.array(MAP['right']) - MAP['x0']) / MAP['m_per_px']),
                            round((MAP['v1'] - np.array([e, n, SEA]) @ np.array(MAP['up'])) / MAP['m_per_px'])]
                           for e, n in ((-2250, -2780), (2250, -2780), (2250, 2780), (-2250, 2780))])
    json.dump(meta, open(f'{OUT}/meta.json', 'w'))

def outline():
    """Edges of the AI-drawn area, in level-0 pixels (each tile owns its core between overlap midlines)."""
    have = lambda r, c: f'r{r:02d}_c{c:02d}' in gen_ids
    segs = []
    def core(r, c):
        x0 = c * ST + (OV // 2 if c > 0 else 0); y0 = r * ST + (OV // 2 if r > 0 else 0)
        x1 = (c + 1) * ST + OV // 2 if c < COLS - 1 else W; y1 = (r + 1) * ST + OV // 2 if r < ROWS - 1 else H
        return x0, y0, x1, y1
    for r in range(ROWS):
        for c in range(COLS):
            if not have(r, c): continue
            x0, y0, x1, y1 = core(r, c)
            if r == 0 or not have(r - 1, c): segs.append([x0, y0, x1, y0])
            if r == ROWS - 1 or not have(r + 1, c): segs.append([x0, y1, x1, y1])
            if c == 0 or not have(r, c - 1): segs.append([x0, y0, x0, y1])
            if c == COLS - 1 or not have(r, c + 1): segs.append([x1, y0, x1, y1])
    json.dump(dict(segments=segs, tiles=len(gen_ids)), open(f'{OUT}/outline.json', 'w'))

if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2] == 'test':
        os.makedirs(OUT, exist_ok=True)
        X, Y = int(sys.argv[3]), int(sys.argv[4])
        img, ga, wat, hm = chunk(X, Y)
        Image.fromarray(img.round().astype(np.uint8), 'RGBA').save(f'{OUT}/test.png'); Image.fromarray(life(img, ga, wat)).save(f'{OUT}/test_l.png')
        print('test done')
    else:
        build(); outline(); print('DONE')
