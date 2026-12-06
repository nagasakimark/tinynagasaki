"""Paste the AI-restyled bridge (g3d/bridge_ai/genN.png) back into the map: aligned, only the bridge corridor, feathered."""
import sys, os, json
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.registration import phase_cross_correlation
X0, Y0, X1, Y1 = 4096, 9600, 6400, 11264
OUT = '/home/claude/tinynagasaki/map'; CH = 512; D = '/home/claude/g3d/bridge_ai'
gen = np.asarray(Image.open(sys.argv[1]).convert('RGB'), np.float32)
src = np.asarray(Image.open(f'{D}/input.png').convert('RGB'), np.float32)
g = lambda a: ndimage.sobel(a.mean(-1), 0) ** 2 + ndimage.sobel(a.mean(-1), 1) ** 2
sh, err, _ = phase_cross_correlation(g(src), g(gen), upsample_factor=4); print('shift', sh)
gen = ndimage.shift(gen, (sh[0], sh[1], 0), order=1, mode='nearest')
yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
cy = 10024 + (xx - 4300) * 0.55
region = ((xx > 4180) & (xx < 6200) & (yy > cy - 300) & (yy < cy + 230)) | \
         ((xx > 4440) & (xx < 4650) & (yy > cy) & (yy < 10440)) | ((xx > 5740) & (xx < 5920) & (yy > cy) & (yy < 11150))
fade = np.clip(np.minimum(6200 - xx, xx - 4180) / 80, 0, 1)
w = ndimage.gaussian_filter(region.astype(np.float32), 6) * fade
touched = []
for j in range(Y0 // CH, (Y1 - 1) // CH + 1):
    for i in range(X0 // CH, (X1 - 1) // CH + 1):
        p = f'{OUT}/0/{i}_{j}.webp'
        if not os.path.exists(p): continue
        im = np.asarray(Image.open(p).convert('RGBA'), np.float32).copy()
        ax0, ay0 = max(i * CH, X0), max(j * CH, Y0); ax1, ay1 = min(i * CH + im.shape[1], X1), min(j * CH + im.shape[0], Y1)
        if ax0 >= ax1 or ay0 >= ay1: continue
        ws = w[ay0 - Y0:ay1 - Y0, ax0 - X0:ax1 - X0]
        if ws.max() <= 0: continue
        dst = im[ay0 - j * CH:ay1 - j * CH, ax0 - i * CH:ax1 - i * CH, :3]
        dst[:] = dst * (1 - ws[..., None]) + gen[ay0 - Y0:ay1 - Y0, ax0 - X0:ax1 - X0] * ws[..., None]
        Image.fromarray(im.round().clip(0, 255).astype(np.uint8), 'RGBA').save(p, quality=88, method=4, alpha_quality=60)
        touched.append((i, j))
print('chunks', len(touched))
exec(open('/home/claude/scripts/bridge_patch.py').read().split('# rebuild coarser levels above the touched chunks')[1])
