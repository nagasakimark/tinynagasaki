"""Tile grid at tinyRJ's camera: orthographic, 45 deg tilt, heading +15 deg, 0.29296875 m/px, 1024 px tiles,
128 px overlap (stride 896). Screen coords: x = p.right, v = p.up (metres), p = ENU point at lat0/lon0.
Tiles are ordered by priority (Tomachi, Megami Ohashi, port, Inasayama, then outward)."""
import json, math, sys
sys.path.insert(0, '/home/claude/scripts')
from glbload import enu_to_latlon
import numpy as np
LAT0, LON0 = 32.7345, 129.8605
P, A = math.radians(45), math.radians(15)
R = np.array([math.cos(A), math.sin(A), 0]); U = np.array([-math.sin(P) * math.sin(A), math.sin(P) * math.cos(A), math.cos(P)])
MPP, T, STRIDE = 0.29296875, 1024, 896

def ll_to_en(lat, lon):
    a = 6378137.0; e2 = 6.69437999014e-3; la = math.radians(LAT0)
    M = a * (1 - e2) / (1 - e2 * math.sin(la) ** 2) ** 1.5; N = a / math.sqrt(1 - e2 * math.sin(la) ** 2)
    return math.radians(lon - LON0) * N * math.cos(la), math.radians(lat - LAT0) * M

# ground area we have 3D data for (from the crawl), trimmed a little
e0, e1, n0, n1 = -2250, 2250, -2780, 2780
corn = [np.array([e, n, z]) for e in (e0, e1) for n in (n0, n1) for z in (0, 60)]
xs = [c @ R for c in corn]; vs = [c @ U for c in corn]
x0, x1, v0, v1 = min(xs), max(xs), min(vs), max(vs)
cols = math.ceil(((x1 - x0) / MPP - T) / STRIDE) + 1; rows = math.ceil(((v1 - v0) / MPP - T) / STRIDE) + 1
PRI = [  # (name, lat, lon, radius m, tier)
 ('tomachi_es', 32.721308, 129.864672, 650, 0), ('tomachi_jhs', 32.714214, 129.866697, 500, 0),
 ('megami', 32.721381, 129.849491, 700, 1),
 ('dejima', 32.743377, 129.872920, 650, 2), ('glover', 32.734071, 129.869058, 450, 2), ('station', 32.752414, 129.869090, 450, 2),
 ('inasayama', 32.754442, 129.848105, 550, 3)]
pts = []
for name, la, lo, rad, tier in PRI:
    e, n = ll_to_en(la, lo); z = 30 if name != 'inasayama' else 300
    p = np.array([e, n, z]); pts.append((p @ R, p @ U, rad, tier))
tiles = []
for r in range(rows):
    for c in range(cols):
        tx0 = x0 + c * STRIDE * MPP; tv1 = v1 - r * STRIDE * MPP
        cx, cv = tx0 + T * MPP / 2, tv1 - T * MPP / 2
        best = (9, 1e9)
        for px, pv, rad, tier in pts:
            d = math.hypot(cx - px, cv - pv)
            best = min(best, (tier if d < rad else 5, d))
        tiles.append({'id': f'r{r:02d}_c{c:02d}', 'row': r, 'col': c, 'tier': best[0], 'dist': round(best[1])})
tiles.sort(key=lambda t: (t['tier'], t['dist']))
M = {'lat0': LAT0, 'lon0': LON0, 'm_per_px': MPP, 'tile_px': T, 'stride_px': STRIDE, 'pitch_deg': 45, 'heading_deg': 15,
     'right': R.round(6).tolist(), 'up': U.round(6).tolist(), 'x0': x0, 'x1': x1, 'v0': v0, 'v1': v1, 'rows': rows, 'cols': cols,
     'width_px': (cols - 1) * STRIDE + T, 'height_px': (rows - 1) * STRIDE + T,
     'note': 'screen x_m = p.right, v_m = p.up for ENU p; pixel = ((x_m-x0)/m_per_px, (v1-v_m)/m_per_px); tile (r,c) covers pixels [c*stride, c*stride+tile) x [r*stride, r*stride+tile)'}
json.dump(M, open('/home/claude/g3d/map_rj.json', 'w'), indent=1)
json.dump(tiles, open('/home/claude/g3d/tiles_rj.json', 'w'))
print(rows, cols, len(tiles), M['width_px'], M['height_px'], 'tiers', {t: sum(1 for x in tiles if x['tier'] == t) for t in range(6)})
