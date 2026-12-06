"""Pre-drawn cloud sheet (after tiny.london's method, with our own shapes).
puffs.png  RGBA, 1024x1024, tiles seamlessly: four signed distance fields in texels, 128 + 16*d
           R silhouette, G mid-tone area, B highlight area, A outline stroke (all positive inside)
ids.png    R random id per cloud (0 = none), G/B the cloud's centre in tile uv, stored over [-0.5, 1.5]"""
import numpy as np, math
from PIL import Image
N = 1024; GAIN = 16.0; rng = np.random.default_rng(20261206)
# poisson-disc cloud centres on a torus
cent = []; tries = 0
while tries < 60000 and len(cent) < 400:
    tries += 1; p = rng.random(2) * N; rad = rng.uniform(26, 50)
    ok = True
    for q, rq in cent:
        d = np.abs(p - q); d = np.minimum(d, N - d)
        if (d[0] / (1.45 * (rad + rq) + 8)) ** 2 + (d[1] / (0.72 * (rad + rq) + 8)) ** 2 < 1: ok = False; break
    if ok: cent.append((p, rad))
print('clouds', len(cent))
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32) + 0.5
SUN = np.array([-0.6, -0.8])
def cloud_sd(dx, dy, R, h):
    """signed distance (texels, negative inside) of one cartoon cloud: bumpy top, flatter bottom"""
    q = np.stack([dx / R, dy / R], -1)
    blobs = [(-.95, .12, .40), (-.48, -.08 + .1 * h[0], .55), (.06, -.28 + .1 * h[1], .68), (.60, -.06, .54), (1.0, .14, .38),
             (-.2, .14, .50), (.42, .16, .48)]
    s = np.full(dx.shape, 1e9, np.float32)
    for bx, by, br in blobs: s = np.minimum(s, np.hypot(q[..., 0] - bx, q[..., 1] - by) - br)
    s = np.maximum(s, q[..., 1] - .44)
    return s * R
BIG = 1e9
best_r = np.full((N, N), -BIG, np.float32); fg = np.zeros((N, N), np.float32); fb = np.zeros((N, N), np.float32)
idr = np.zeros((N, N), np.uint8); cxs = np.zeros((N, N), np.float32); cys = np.zeros((N, N), np.float32); zbuf = np.full((N, N), -1.0)
near = np.full((N, N), -BIG, np.float32)
order = rng.permutation(len(cent)); zs = rng.random(len(cent))
for k in order:
    (p, rad) = cent[k]; h = rng.random(2); cid = int(rng.integers(1, 256)); z = zs[k]
    for ox in (-N, 0, N):
        for oy in (-N, 0, N):
            cx, cy = p[0] + ox, p[1] + oy
            x0, x1 = int(max(0, cx - 2.4 * rad)), int(min(N, cx + 2.4 * rad)); y0, y1 = int(max(0, cy - 2.0 * rad)), int(min(N, cy + 2.0 * rad))
            if x0 >= x1 or y0 >= y1: continue
            sl = (slice(y0, y1), slice(x0, x1)); dx = xx[sl] - cx; dy = yy[sl] - cy
            sd = -cloud_sd(dx, dy, rad, h)                     # positive inside
            sg = -cloud_sd(dx + SUN[0] * .16 * rad, dy + SUN[1] * .16 * rad, rad, h)
            sb = -cloud_sd(dx + SUN[0] * .32 * rad, dy + SUN[1] * .32 * rad, rad, h) - .06 * rad
            inside = sd > -1.5
            front = inside & (z > zbuf[sl])                    # front-most cloud owns the texel
            nearer = (~inside) & (zbuf[sl] < 0) & (sd > near[sl])   # outside every cloud: the nearest owns the halo
            for arr, val in ((best_r, sd), (fg, sg), (fb, sb)):
                a = arr[sl]; a[front | nearer] = val[front | nearer]
            for arr, val in ((cxs, cx / N), (cys, cy / N)):
                a = arr[sl]; a[front | nearer] = val
            a = idr[sl]; a[front | nearer] = cid
            zz = zbuf[sl]; zz[front] = z
            nn = near[sl]; nn[nearer] = sd[nearer]
idr[best_r < -6] = 0                                          # far from any cloud: none
line = 1.25 - np.abs(best_r)
enc = lambda d: np.clip(np.round(128 + GAIN * d), 0, 255).astype(np.uint8)
Image.fromarray(np.stack([enc(best_r), enc(fg), enc(fb), enc(line)], -1), 'RGBA').save('tinynagasaki/map/clouds_puffs.png', optimize=True)
encc = lambda v: np.clip(np.round((v + .5) / 2 * 255), 0, 255).astype(np.uint8)
Image.fromarray(np.stack([idr, encc(cxs), encc(cys), np.full((N, N), 255, np.uint8)], -1), 'RGBA').save('tinynagasaki/map/clouds_ids.png', optimize=True)
prev = np.where((best_r > 0)[..., None], np.array([220, 235, 248]), np.array([90, 130, 170])).astype(np.uint8)
prev[np.abs(best_r) < 1.2] = 30
Image.fromarray(prev).resize((512, 512)).save('/tmp/puffs_prev.png')
print('coverage', (best_r > 0).mean())
