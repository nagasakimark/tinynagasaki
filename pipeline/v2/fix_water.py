"""Clean sea: where the 3D render says sea (flat, at sea level, sea-coloured) but the AI drawing is purple or dark
instead of the map's sea, paint the standard sea texture. Run after stitch (and after bridge patches)."""
import json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage
G = '/home/claude/g3d'; OUT = '/home/claude/tinynagasaki/map'; CH = 512; SEA = 33.15
M = json.load(open(f'{G}/map_rj.json')); T, ST = M['tile_px'], M['stride_px']; OV = T - ST
src = open('/home/claude/scripts/stitch_rj.py').read(); ns = {'np': np}; exec(src[src.index('def _hash'):src.index('RELIEF =')], ns); water_tex = ns['water_tex']
DRY = '--dry' in sys.argv; only = [a for a in sys.argv[1:] if not a.startswith('--')]
cache = {}
def tile(r, c):
    if (r, c) not in cache:
        if len(cache) > 12: cache.pop(next(iter(cache)))
        p = f'{G}/render_rj/r{r:02d}_c{c:02d}'
        if not os.path.exists(p + '.png'): cache[(r, c)] = None
        else:
            ren = np.asarray(Image.open(p + '.png').convert('RGB'), np.float32); h = np.load(p + '_h.npy').astype(np.float32)
            hh = np.nan_to_num(h, nan=SEA); flat = np.abs(hh - ndimage.uniform_filter(hh, 7)) < 0.5
            w = (hh < SEA + 2.0) & flat & ~np.isnan(h)
            rl = ren @ np.array([0.299, 0.587, 0.114], np.float32)
            looks = ndimage.binary_closing(ndimage.binary_opening((ren[..., 2] > ren[..., 0] + 4) & (rl < 135), iterations=2), iterations=4)
            w = ndimage.binary_opening(ndimage.binary_closing(w, iterations=3) & (hh < SEA + 2.5) & looks, iterations=2)
            lab, n = ndimage.label(w)
            if n: w = np.isin(lab, 1 + np.flatnonzero(ndimage.sum(w, lab, range(1, n + 1)) >= 3000))
            cache[(r, c)] = ndimage.binary_erosion(w, iterations=4)
    return cache[(r, c)]
FORCE = [(13110, 4445, 175, 285), (9830, 6460, 110, 110), (13290, 6212, 60, 45)]   # purple shadows left by ships in the 3D data, open water
def render_water(X, Y, w_, h_):
    out = np.zeros((h_, w_), bool)
    yy, xx = np.mgrid[Y:Y + h_, X:X + w_]
    for fx, fy, rx, ry in FORCE: out |= ((xx - fx) / rx) ** 2 + ((yy - fy) / ry) ** 2 < 1
    for r in range(max(0, (Y - OV // 2) // ST), min(M['rows'], (Y + h_ - OV // 2) // ST + 1)):
        for c in range(max(0, (X - OV // 2) // ST), min(M['cols'], (X + w_ - OV // 2) // ST + 1)):
            t = tile(r, c)
            if t is None: continue
            cx0, cy0 = c * ST + OV // 2, r * ST + OV // 2
            ax0, ay0, ax1, ay1 = max(X, cx0), max(Y, cy0), min(X + w_, cx0 + ST), min(Y + h_, cy0 + ST)
            if ax0 >= ax1 or ay0 >= ay1: continue
            out[ay0 - Y:ay1 - Y, ax0 - X:ax1 - X] |= t[ay0 - r * ST:ay1 - r * ST, ax0 - c * ST:ax1 - c * ST]
    return out
touched = []; total = 0
for f in sorted(os.listdir(f'{OUT}/0'), key=lambda f: (int(f.split('_')[1].split('.')[0]) if f.endswith('.webp') else 0, f)):
    if not f.endswith('.webp'): continue
    i, j = map(int, f[:-5].split('_'))
    if only and f'{i}_{j}' not in only: continue
    if 8 <= i <= 12 and 18 <= j <= 22: continue          # Megami Ohashi: keep the bridge's shadow on the sea
    im = np.asarray(Image.open(f'{OUT}/0/{f}').convert('RGBA'), np.float32).copy(); h_, w_ = im.shape[:2]
    rw = render_water(i * CH, j * CH, w_, h_)
    if not rw.any(): continue
    rgb = im[..., :3]; R_, G_, B_ = rgb[..., 0], rgb[..., 1], rgb[..., 2]; lum = rgb @ np.array([.299, .587, .114], np.float32)
    tex = water_tex(i * CH, j * CH, w_, h_)
    odd = ((R_ > G_ + 5) & (B_ > G_ - 5)) | (lum < 60)   # purple or very dark
    fz = np.zeros((h_, w_), bool); yy_, xx_ = np.mgrid[j * CH:j * CH + h_, i * CH:i * CH + w_]
    for fx, fy, rx, ry in FORCE: fz |= ((xx_ - fx) / rx) ** 2 + ((yy_ - fy) / ry) ** 2 < 1
    odd |= fz & (lum < 150)                                   # the ship shadows: dark blue-purple ovals, all of it
    bad = rw & odd
    bad = ndimage.binary_opening(bad, iterations=1)
    lab, n = ndimage.label(bad)
    if n: bad = np.isin(lab, 1 + np.flatnonzero(ndimage.sum(bad, lab, range(1, n + 1)) >= 60))
    if bad.sum() < 60: continue
    reg = ndimage.binary_dilation(bad, iterations=3) & rw
    total += int(reg.sum())
    if DRY: touched.append((i, j, int(reg.sum()))); continue
    wgt = ndimage.gaussian_filter(reg.astype(np.float32), 1.5)[..., None]
    im[..., :3] = rgb * (1 - wgt) + tex * wgt
    Image.fromarray(im.round().clip(0, 255).astype(np.uint8), 'RGBA').save(f'{OUT}/0/{f}', quality=88, method=4, alpha_quality=60)
    L = np.asarray(Image.open(f'{OUT}/0/{i}_{j}_l.png').convert('RGB')).copy(); L[..., 2] = np.where(reg, 128, L[..., 2]); L[..., 0] = np.where(reg, 0, L[..., 0])
    Image.fromarray(L).save(f'{OUT}/0/{i}_{j}_l.png', optimize=True)
    touched.append((i, j))
print('chunks', len(touched), 'pixels', total)
if DRY: print(sorted(touched, key=lambda t: -t[2])[:25]); sys.exit()
exec(open('/home/claude/scripts/bridge_patch.py').read().split('# rebuild coarser levels above the touched chunks')[1])
