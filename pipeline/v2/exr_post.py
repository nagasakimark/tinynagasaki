"""Convert rendered EXRs into <id>.png (colour) and <id>_h.npy (surface height in metres, float16, NaN = nothing),
then delete the EXR to save disk. usage: python exr_post.py <dir> [map_json]"""
import sys, os, glob, json, math
import numpy as np, OpenEXR
from PIL import Image
D = sys.argv[1]; MAP = json.load(open(sys.argv[2] if len(sys.argv) > 2 else '/home/claude/g3d/map_rj.json'))
S, T, ST = MAP['m_per_px'], MAP['tile_px'], MAP['stride_px']
P = math.radians(MAP['pitch_deg']); upz, fwdz = math.cos(P), -math.sin(P)
for p in sorted(glob.glob(f'{D}/*.exr')):
    tid = os.path.basename(p)[:-4]; r, c = int(tid[1:3]), int(tid[5:7])
    f = OpenEXR.File(p); col = dep = None
    for part in f.parts:
        for k, v in part.channels.items():
            if 'Combined' in k: col = v.pixels
            if 'Depth' in k: dep = v.pixels
    rgb = np.clip(col[..., :3], 0, 1); rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(f'{D}/{tid}.png')
    v1 = MAP['v1'] - r * ST * S; cv = v1 - T * S / 2
    yoff = (T / 2 - (np.arange(T) + 0.5)) * S
    d = dep.astype(np.float64); d[d > 1e5] = np.nan
    h = upz * (cv + yoff)[:, None] - fwdz * 6000 + fwdz * d
    np.save(f'{D}/{tid}_h.npy', h.astype(np.float16)); os.remove(p)
    print(tid, 'h range', np.nanmin(h).round(1), np.nanmax(h).round(1), 'empty', round(float(np.isnan(h).mean()), 3), flush=True)
