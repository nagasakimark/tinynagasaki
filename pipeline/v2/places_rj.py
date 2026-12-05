"""Place lat/lon -> map pixels (iterating the ground height from the rendered height maps)."""
import json, math, os, sys
import numpy as np
G = '/home/claude/g3d'; M = json.load(open(f'{G}/map_rj.json'))
R, U = np.array(M['right']), np.array(M['up']); S, T, ST = M['m_per_px'], M['tile_px'], M['stride_px']
def ll_to_en(lat, lon):
    a = 6378137.0; e2 = 6.69437999014e-3; la = math.radians(M['lat0'])
    Mr = a * (1 - e2) / (1 - e2 * math.sin(la) ** 2) ** 1.5; N = a / math.sqrt(1 - e2 * math.sin(la) ** 2)
    return math.radians(lon - M['lon0']) * N * math.cos(la), math.radians(lat - M['lat0']) * Mr
def height_at(px, py):
    c = min(M['cols'] - 1, max(0, int((px - 64) // ST))); r = min(M['rows'] - 1, max(0, int((py - 64) // ST)))
    p = f'{G}/render_rj/r{r:02d}_c{c:02d}_h.npy'
    if not os.path.exists(p): return None
    h = np.load(p).astype(np.float32); x, y = int(px - c * ST), int(py - r * ST)
    if not (0 <= x < T and 0 <= y < T): return None
    win = h[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
    return float(np.nanmedian(win)) if np.isfinite(win).any() else None
src = json.load(open('/home/claude/poi/places_src.json'))
out = []
for p in src:
    e, n = ll_to_en(p['lat'], p['lon']); z = 40.0
    for _ in range(6):
        v = np.array([e, n, z]); px = (v @ R - M['x0']) / S; py = (M['v1'] - v @ U) / S
        hz = height_at(px, py)
        if hz is None: break
        # the surface seen at this pixel may be in front of/behind the place; move along the view ray
        z = 0.5 * z + 0.5 * hz
    q = dict(p); q.update(x=round(float(px)), y=round(float(py)), z=round(z, 1)); del q['lat'], q['lon']
    out.append(q); print(p['id'], q['x'], q['y'], q['z'])
json.dump(out, open('/home/claude/poi/places_px.json', 'w'), ensure_ascii=False, indent=1)
