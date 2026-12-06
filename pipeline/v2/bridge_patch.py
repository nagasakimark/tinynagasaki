"""Replace the AI drawing of Megami Ohashi (span, towers, cables) with the accurate 3D render, styled to match,
and clean sea around it. Runs after stitch_rj.py on the finished level-0 chunks, then rebuilds coarser levels
for the chunks it touched. No AI generation needed."""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
sys.path.insert(0, '/home/claude/scripts')

G = '/home/claude/g3d'; OUT = '/home/claude/tinynagasaki/map'
M = json.load(open(f'{G}/map_rj.json')); T, ST = M['tile_px'], M['stride_px']; OV = T - ST
meta = json.load(open(f'{OUT}/meta.json')); CH = meta['chunk']
SEA = 33.15
BX0, BY0, BX1, BY1 = 4096, 9216, 6656, 11776           # whole chunks (512) around the span

src = open('/home/claude/scripts/stitch_rj.py').read()
ns = {'np': np}; exec(src[src.index('def _hash'):src.index('RELIEF =')], ns); water_tex = ns['water_tex']

def mosaic(suffix):
    w, h = BX1 - BX0, BY1 - BY0
    out = np.zeros((h, w, 3), np.float32) if suffix == '' else np.full((h, w), np.nan, np.float32)
    for r in range(M['rows']):
        for c in range(M['cols']):
            x0, y0 = c * ST + OV // 2, r * ST + OV // 2
            if x0 > BX1 or y0 > BY1 or x0 + ST < BX0 or y0 + ST < BY0: continue
            p = f'{G}/render_rj/r{r:02d}_c{c:02d}' + ('.png' if suffix == '' else '_h.npy')
            if not os.path.exists(p): continue
            a = np.asarray(Image.open(p).convert('RGB'), np.float32) if suffix == '' else np.load(p).astype(np.float32)
            a = a[OV // 2:OV // 2 + ST, OV // 2:OV // 2 + ST]
            ax0, ay0 = max(x0, BX0), max(y0, BY0); ax1, ay1 = min(x0 + ST, BX1), min(y0 + ST, BY1)
            out[ay0 - BY0:ay1 - BY0, ax0 - BX0:ax1 - BX0] = a[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    return out

ren = mosaic(''); hgt = mosaic('h')
H_, W_ = ren.shape[:2]
yy, xx = np.mgrid[BY0:BY1, BX0:BX1].astype(np.float32)

# region: a band along the deck (centre line measured on the render), plus the two towers' legs below it
cy = 10024 + (xx - 4300) * 0.55
band = (xx > 4200) & (xx < 6180) & (yy > cy - 290) & (yy < cy + 230)
region_soft = None
towers = ((xx > 4470) & (xx < 4620) & (yy > cy) & (yy < 10420)) | ((xx > 5760) & (xx < 5900) & (yy > cy) & (yy < 11130))
region = band | towers
fade = np.clip(np.minimum(6180 - xx, xx - 4200) / 60, 0, 1)    # blend into the drawn approaches at both ends

lum = ren @ np.array([.299, .587, .114], np.float32)
sat = ren.max(-1) - ren.min(-1)
ren_water = (ren[..., 2] > ren[..., 0] + 25) & (lum < 150)
structure = region & ~ren_water & (sat < 40) & (lum > 70)
structure = ndimage.binary_opening(structure, np.ones((2, 2))) | (region & ~ren_water & (sat < 40) & (lum > 150))   # keep thin cables
deep = region & ren_water

# style the render: crisper, brighter whites, cooler shadows, dark outline like the drawn buildings
st = ren.copy()
st = np.clip((st - 128) * 1.25 + 140, 0, 255)
st = st * np.array([0.97, 1.0, 1.05], np.float32)
blur = ndimage.gaussian_filter(st, (1.2, 1.2, 0)); st = np.clip(st + (st - blur) * 1.2, 0, 255)
edge = structure & ~ndimage.binary_erosion(structure, iterations=1)
outline = ndimage.binary_dilation(structure, iterations=1) & ~structure & ~ndimage.binary_dilation(edge & (lum < 200), iterations=0)
sea = water_tex(BX0, BY0, W_, H_)
# soft shadow of the deck on the sea below it (light from the upper left, as in the drawings)
deck = structure & (hgt - SEA > 30)
shadow = ndimage.shift(deck.astype(np.float32), (70, 20), order=0) > 0
shadow = ndimage.gaussian_filter(shadow.astype(np.float32), 3)
sea = sea * (1 - 0.35 * shadow[..., None])

# assemble per chunk
touched = []
for j in range(BY0 // CH, BY1 // CH):
    for i in range(BX0 // CH, BX1 // CH):
        p = f'{OUT}/0/{i}_{j}.webp'
        if not os.path.exists(p): continue
        im = np.asarray(Image.open(p).convert('RGBA'), np.float32).copy()
        lp = f'{OUT}/0/{i}_{j}_l.png'; L = np.asarray(Image.open(lp).convert('RGB')).copy()
        sl = (slice(j * CH - BY0, j * CH - BY0 + im.shape[0]), slice(i * CH - BX0, i * CH - BX0 + im.shape[1]))
        rg, sc, dp, sea_ = region[sl], structure[sl], deep[sl], sea[sl]
        # where the old drawing is water-ish (or the render says water) inside the region -> clean sea
        old = im[..., :3]
        old_blue = (old[..., 2] > old[..., 0] + 40) & (old[..., 2] > old[..., 1] + 15)
        to_sea = rg & ~sc & (old_blue | (dp & (old[..., 1] < old[..., 2] - 10)))
        f = ndimage.gaussian_filter(to_sea.astype(np.float32), 1.0)[..., None]
        out = old * (1 - f) + sea_ * f
        fs = (ndimage.gaussian_filter(sc.astype(np.float32), 0.6) * rg * fade[sl])[..., None]
        out = out * (1 - fs) + st[sl] * fs
        out = np.where(outline[sl][..., None] & ~to_sea[..., None] & False, out * .6, out)
        im[..., :3] = out
        if not (rg.any()): continue
        Image.fromarray(im.round().clip(0, 255).astype(np.uint8), 'RGBA').save(p, quality=86, method=4, alpha_quality=60)
        L[..., 2] = np.where(rg & sc, 0, np.where(rg & to_sea, 128, L[..., 2]))
        L[..., 0] = np.where(rg & sc, 0, L[..., 0])
        Image.fromarray(L).save(lp, optimize=True)
        touched.append((i, j))
print('chunks', len(touched))

# rebuild coarser levels above the touched chunks
cur = set(touched); lv = 0
while os.path.isdir(f'{OUT}/{lv + 1}'):
    lv += 1; nxt = set((i // 2, j // 2) for i, j in cur)
    for i, j in nxt:
        for suf, ext in (('', 'webp'), ('_l', 'png')):
            canvas = Image.new('RGBA' if suf == '' else 'RGB', (CH * 2, CH * 2), (0, 0, 0, 0) if suf == '' else (0, 0, 0)); tw = th = 0
            for dj in range(2):
                for di in range(2):
                    q = f'{OUT}/{lv - 1}/{2 * i + di}_{2 * j + dj}{suf}.{ext}'
                    if os.path.exists(q):
                        a = Image.open(q).convert('RGBA' if suf == '' else 'RGB'); canvas.paste(a, (di * CH, dj * CH))
                        tw = max(tw, di * CH + a.width); th = max(th, dj * CH + a.height)
            if not tw: continue
            canvas = canvas.crop((0, 0, tw, th))
            if suf == '':
                canvas.resize((max(1, tw // 2), max(1, th // 2)), Image.LANCZOS).save(f'{OUT}/{lv}/{i}_{j}.webp', quality=86, method=4, alpha_quality=60)
            else:
                c2 = np.asarray(canvas, np.float32)[:th // 2 * 2, :tw // 2 * 2]
                avg = (c2[0::2, 0::2] + c2[1::2, 0::2] + c2[0::2, 1::2] + c2[1::2, 1::2]) / 4
                Image.fromarray(np.stack([avg[..., 0], avg[..., 1], c2[0::2, 0::2, 2]], -1).round().astype(np.uint8)).save(f'{OUT}/{lv}/{i}_{j}_l.png', optimize=True)
    cur = nxt
print('DONE')
