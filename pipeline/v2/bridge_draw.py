"""Megami Ohashi drawn as clean pixel art from its real dimensions (measured from the 3D data):
deck, two towers with two legs each, cable fans, lane markings and a shadow on the sea.
Small 3D model -> projected with the map camera -> depth-tested polygons -> pasted over the map with clean sea around it.
Run after stitch_rj.py (restores nothing itself)."""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

src = open('/home/claude/scripts/bridge_patch.py').read()
exec(src[:src.index('# region:')])                     # ren, hgt (render mosaics), water_tex, BX0.., OUT, CH
M = json.load(open(f'{G}/map_rj.json')); RV, UV, S = np.array(M['right']), np.array(M['up']), M['m_per_px']
VIEW = np.cross(RV, UV); VIEW = -VIEW if VIEW[2] > 0 else VIEW      # the way the camera looks (down and north-ish)
SS = 2                                                                # supersampling
Wc, Hc = (BX1 - BX0) * SS, (BY1 - BY0) * SS
def proj(P):
    P = np.asarray(P, float)
    x = (P[..., 0] * RV[0] + P[..., 1] * RV[1] + P[..., 2] * RV[2] - M['x0']) / S
    y = (M['v1'] - (P[..., 0] * UV[0] + P[..., 1] * UV[1] + P[..., 2] * UV[2])) / S
    return np.stack([(x - BX0) * SS, (y - BY0) * SS], -1)
depth = lambda P: np.asarray(P, float) @ VIEW

# ---- measured geometry (ground metres east/north, height above sea)
C = np.array([-1080.22, -1404.03]); D = np.array([0.91376, -0.40625]); Wd = np.array([-D[1], D[0]])   # along / across (+ = away from camera)
WOFF = -1.0                                                          # deck centre line offset across
deck_z = lambda t: 70.8 - 1.4e-5 * np.asarray(t, float) ** 2
TOWERS = [-189.0, 282.0]; LEG_W = [-17.0, 15.0]; TOP = 176.0
def P3(t, w, z): return np.array([*(C + D * t + Wd * (w + WOFF)), z])

img = np.zeros((Hc, Wc, 3), np.float32); zb = np.full((Hc, Wc), np.inf, np.float32); oid = np.zeros((Hc, Wc), np.int32)
LIGHT = np.array([-0.55, 0.25, 0.8]); LIGHT /= np.linalg.norm(LIGHT)
nid = [0]
def poly(pts3, col, obj, shade=True, normal=None):
    pts3 = np.asarray(pts3, float); q = proj(pts3)
    if normal is not None:
        if normal @ VIEW > 0: return                                  # facing away
        if shade: col = np.asarray(col, float) * (0.72 + 0.32 * max(0., normal @ LIGHT))
    x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int) + 1
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, Wc), min(y1, Hc)
    if x0 >= x1 or y0 >= y1: return
    m = Image.new('L', (x1 - x0, y1 - y0)); ImageDraw.Draw(m).polygon([tuple(p) for p in (q - [x0, y0])], fill=255)
    m = np.asarray(m) > 0; d = depth(pts3.mean(0))
    zs = zb[y0:y1, x0:x1]; win = m & (d < zs)
    zs[win] = d; img[y0:y1, x0:x1][win] = col; oid[y0:y1, x0:x1][win] = obj
def line(a3, b3, col, obj, width=1, pieces=None):
    a3, b3 = np.asarray(a3, float), np.asarray(b3, float); L = np.linalg.norm(b3 - a3); n = pieces or max(1, int(L / 4))
    for i in range(n):
        p, q = a3 + (b3 - a3) * i / n, a3 + (b3 - a3) * (i + 1) / n
        pa, pb = proj(p), proj(q); x0, y0 = np.floor(np.minimum(pa, pb)).astype(int) - width; x1, y1 = np.ceil(np.maximum(pa, pb)).astype(int) + width + 1
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, Wc), min(y1, Hc)
        if x0 >= x1 or y0 >= y1: continue
        m = Image.new('L', (x1 - x0, y1 - y0)); ImageDraw.Draw(m).line([tuple(pa - [x0, y0]), tuple(pb - [x0, y0])], fill=255, width=width)
        m = np.asarray(m) > 0; d = depth((p + q) / 2) - 0.3
        zs = zb[y0:y1, x0:x1]; win = m & (d < zs); zs[win] = d; img[y0:y1, x0:x1][win] = col; oid[y0:y1, x0:x1][win] = obj
def box(t0, t1, w0, w1, z0, z1, cols, obj, step=6.0):
    """a box along the bridge; z0/z1 may be functions of t (the deck follows its arch)."""
    zf0 = z0 if callable(z0) else (lambda t: z0); zf1 = z1 if callable(z1) else (lambda t: z1)
    ts = np.linspace(t0, t1, max(2, int(abs(t1 - t0) / step) + 1))
    up = np.array([0, 0, 1.]); al = np.array([*D, 0.]); ac = np.array([*Wd, 0.])
    for a, b in zip(ts[:-1], ts[1:]):
        za0, za1, zb0, zb1 = zf0(a), zf1(a), zf0(b), zf1(b)
        poly([P3(a, w0, za1), P3(b, w0, zb1), P3(b, w1, zb1), P3(a, w1, za1)], cols['top'], obj, normal=up)
        poly([P3(a, w0, za0), P3(b, w0, zb0), P3(b, w0, zb1), P3(a, w0, za1)], cols['side'], obj, normal=-ac)
        poly([P3(a, w1, za0), P3(b, w1, zb0), P3(b, w1, zb1), P3(a, w1, za1)], cols['side'], obj, normal=ac)
        poly([P3(a, w0, za0), P3(b, w0, zb0), P3(b, w1, zb0), P3(a, w1, za0)], cols['under'], obj, normal=-up, shade=False)
    for t, sgn in ((t0, -1), (t1, 1)):
        za0, za1 = zf0(t), zf1(t)
        poly([P3(t, w0, za0), P3(t, w1, za0), P3(t, w1, za1), P3(t, w0, za1)], cols['side'], obj, normal=al * sgn)

WHITE = np.array([242, 245, 248.]); STEEL = np.array([226, 231, 237.]); ASPH = np.array([92, 97, 108.]); WALK = np.array([184, 189, 196.])
T0, T1 = -560.0, 640.0
# deck: girder box, walkways, asphalt, railings
box(T0, T1, -15.5, 15.5, lambda t: deck_z(t) - 3.6, lambda t: deck_z(t) - 0.3, dict(top=STEEL, side=STEEL, under=np.array([128, 138, 152.])), 1)
box(T0, T1, -15.5, 15.5, lambda t: deck_z(t) - 0.3, deck_z, dict(top=WALK, side=STEEL, under=STEEL), 1)
box(T0, T1, -11.0, 11.0, deck_z, lambda t: deck_z(t) + 0.05, dict(top=ASPH, side=ASPH, under=ASPH), 1)
for w in (-15.3, 15.3):
    box(T0, T1, w - 0.2, w + 0.2, deck_z, lambda t: deck_z(t) + 1.1, dict(top=WHITE, side=WHITE * .93, under=WHITE), 1)
# lane markings
for w, dash in ((-10.5, False), (10.5, False), (-0.25, False), (0.25, False), (-5.5, True), (5.5, True)):
    ts = np.arange(T0, T1, 12.0)
    for a in ts:
        b = a + (6.0 if dash else 12.0)
        poly([P3(a, w - .3, deck_z(a) + .08), P3(b, w - .3, deck_z(b) + .08), P3(b, w + .3, deck_z(b) + .08), P3(a, w + .3, deck_z(a) + .08)], [240, 240, 236], 1, shade=False)
# towers: two legs each, a cross beam under the deck and a strut high up
for k, tc in enumerate(TOWERS):
    for w in LEG_W:
        box(tc - 2.6, tc + 2.6, w - 1.6, w + 1.6, 2.0, TOP, dict(top=WHITE, side=WHITE, under=WHITE), 10 + k, step=3.5)
    box(tc - 3.0, tc + 3.0, LEG_W[0], LEG_W[1], deck_z(tc) - 8.0, deck_z(tc) - 3.6, dict(top=WHITE, side=WHITE * .97, under=WHITE * .8), 10 + k, step=3)
    box(tc - 2.2, tc + 2.2, LEG_W[0], LEG_W[1], 128.0, 133.0, dict(top=WHITE, side=WHITE * .97, under=WHITE * .8), 10 + k, step=3)
    # concrete foot
    box(tc - 6, tc + 6, LEG_W[0] - 4, LEG_W[1] + 4, 0.0, 3.0, dict(top=np.array([196, 196, 190.]), side=np.array([170, 170, 166.]), under=np.array([150, 150, 150.])), 20 + k, step=4)
# cables: a fan from each leg down to its own deck edge, both ways
NC = 13
for tc in TOWERS:
    for w in LEG_W:
        we = -14.5 if w < 0 else 14.5
        for i in range(NC):
            za = 112 + (TOP - 6 - 112) * i / (NC - 1)
            for sgn in (-1, 1):
                td = tc + sgn * (22 + i * 17.5)
                line(P3(tc + sgn * 2.5, w, za), P3(td, we, deck_z(td) + 1.0), [234, 238, 243], 30, width=SS)

# ---- outline: a dark line where the bridge meets the background or one part meets another
solid = oid > 0
edge = (solid & ~ndimage.binary_erosion(solid, iterations=SS)) & (oid != 30)
img[edge] *= 0.62
# downsample to map pixels
def down(a): return a.reshape(Hc // SS, SS, Wc // SS, SS, *a.shape[2:]).mean((1, 3))
col = down(img); alpha = down(solid.astype(np.float32)); cab = down((oid == 30).astype(np.float32))
col = np.where(alpha[..., None] > 0, col / np.maximum(alpha, 1e-6)[..., None], 0)
alpha = np.where(cab > 0, np.minimum(alpha, 0.85), alpha)
deckmask = down((oid == 1).astype(np.float32)) > .5

# ---- the region we take over, the sea around it and the shadow
yy, xx = np.mgrid[BY0:BY1, BX0:BX1].astype(np.float32)
cy = 10024 + (xx - 4300) * 0.55
region = ((xx > 4200) & (xx < 6180) & (yy > cy - 300) & (yy < cy + 240)) | \
         ((xx > 4440) & (xx < 4650) & (yy > cy) & (yy < 10440)) | ((xx > 5740) & (xx < 5920) & (yy > cy) & (yy < 11150))
fade = np.clip(np.minimum(6180 - xx, xx - 4200) / 60, 0, 1)
zr = hgt - SEA
# is there sea behind each pixel? follow the view ray down to sea level and look at the real ground there
Dm = np.load(f'{G}/geo/dsm.npz'); dsm = Dm['dsm'].astype(np.float32); cell = float(Dm['cell']); e0d, n1d = int(Dm['e0']), int(Dm['n1'])
dsm = ndimage.grey_opening(np.where(np.isfinite(dsm), dsm, 0), size=(3, 3))
a_ = xx * S + M['x0']; b_ = M['v1'] - yy * S - SEA * UV[2]; det = RV[0] * UV[1] - RV[1] * UV[0]
ee = (a_ * UV[1] - RV[1] * b_) / det; nn = (RV[0] * b_ - a_ * UV[0]) / det
gz = dsm[np.clip(((n1d - nn) / cell).astype(int), 0, dsm.shape[0] - 1), np.clip(((ee - e0d) / cell).astype(int), 0, dsm.shape[1] - 1)]
tt = (ee - C[0]) * D[0] + (nn - C[1]) * D[1]; ww = (ee - C[0]) * Wd[0] + (nn - C[1]) * Wd[1] - WOFF
under_span = (tt > TOWERS[0] + 6) & (tt < TOWERS[1] - 6) & (np.abs(ww) < 26)      # the surface model counts the deck as ground here
sea_behind = ndimage.binary_erosion(gz < SEA + 2.0, iterations=2) | under_span
lum = ren @ np.array([.299, .587, .114], np.float32)
ren_water = (ren[..., 2] > ren[..., 0] + 25) & (lum < 150)
sea = water_tex(BX0, BY0, BX1 - BX0, BY1 - BY0)
sh = ndimage.shift(deckmask.astype(np.float32), (70, 22), order=0)
for tc in TOWERS:                                        # tower shadows too
    pass
sh = ndimage.gaussian_filter(np.clip(sh, 0, 1), 2.5)
sea = sea * (1 - 0.33 * sh[..., None])

touched = []
for j in range(BY0 // CH, BY1 // CH):
    for i in range(BX0 // CH, BX1 // CH):
        p = f'{OUT}/0/{i}_{j}.webp'
        if not os.path.exists(p): continue
        sl = (slice(j * CH - BY0, j * CH - BY0 + CH), slice(i * CH - BX0, i * CH - BX0 + CH))
        rg = region[sl]
        if not rg.any(): continue
        im = np.asarray(Image.open(p).convert('RGBA'), np.float32).copy(); old = im[..., :3]
        lp = f'{OUT}/0/{i}_{j}_l.png'; L = np.asarray(Image.open(lp).convert('RGB')).copy()
        green = (old[..., 1] > old[..., 2] + 5) & (old[..., 1] > old[..., 0])
        old_blue = (old[..., 2] > old[..., 0] + 40) & (old[..., 2] > old[..., 1] + 15)
        to_sea = rg & (fade[sl] > 0) & (old_blue | sea_behind[sl])
        f = ndimage.gaussian_filter(to_sea.astype(np.float32), 0.8)[..., None]
        out = old * (1 - f) + sea[sl] * f
        a = (alpha[sl] * rg * fade[sl])[..., None]
        out = out * (1 - a) + col[sl] * a
        im[..., :3] = out
        Image.fromarray(im.round().clip(0, 255).astype(np.uint8), 'RGBA').save(p, quality=88, method=4, alpha_quality=60)
        bridge = a[..., 0] > .5
        L[..., 2] = np.where(bridge, 0, np.where(to_sea, 128, L[..., 2])); L[..., 0] = np.where(bridge | to_sea, 0, L[..., 0])
        Image.fromarray(L).save(lp, optimize=True)
        touched.append((i, j))
print('chunks', len(touched))
exec(open('/home/claude/scripts/bridge_patch.py').read().split('# rebuild coarser levels above the touched chunks')[1])
