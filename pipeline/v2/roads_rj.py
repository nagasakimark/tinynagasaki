"""Road network for moving cars, in tinyRJ-angle map pixels.

Reads GSI road centrelines (g3d/geo/roads.json), keeps roads at least 4.5 m wide (normal, bridge and tunnel),
projects every vertex onto the map using the rendered surface heights, and joins the pieces into a graph.
Output: tinynagasaki/map/roads.json
  {"p": [[x, y, e, n, x, y, e, n, ...], ...]   per road: map px and ground metres (east, north) per vertex
   "w": [width_m, ...], "t": [1 if tunnel, ...], "a": [start node, ...], "b": [end node, ...]}
"""
import json, math, os
import numpy as np

G = '/home/claude/g3d'
M = json.load(open(f'{G}/map_rj.json'))
R, U = np.array(M['right']), np.array(M['up']); S, T, ST = M['m_per_px'], M['tile_px'], M['stride_px']
la0 = math.radians(M['lat0']); a = 6378137.0; e2 = 6.69437999014e-3
MR = a * (1 - e2) / (1 - e2 * math.sin(la0) ** 2) ** 1.5; NR = a / math.sqrt(1 - e2 * math.sin(la0) ** 2)

def ll_to_en(lat, lon):
    return np.radians(lon - M['lon0']) * NR * math.cos(la0), np.radians(lat - M['lat0']) * MR

DS = 4
cache = {}
def tile_h(r, c):
    k = (r, c)
    if k not in cache:
        p = f'{G}/render_rj/r{r:02d}_c{c:02d}_h.npy'
        cache[k] = np.load(p).astype(np.float32)[DS // 2::DS, DS // 2::DS] if os.path.exists(p) else None
    return cache[k]

def heights(px, py):
    out = np.full(px.shape, np.nan, np.float32)
    c = np.clip(((px - 64) // ST).astype(int), 0, M['cols'] - 1); r = np.clip(((py - 64) // ST).astype(int), 0, M['rows'] - 1)
    for rr, cc in set(zip(r.tolist(), c.tolist())):
        h = tile_h(rr, cc)
        if h is None: continue
        m = (r == rr) & (c == cc)
        x = ((px[m] - cc * ST) / DS).astype(int); y = ((py[m] - rr * ST) / DS).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < h.shape[1]) & (y < h.shape[0])
        v = np.full(m.sum(), np.nan, np.float32); v[ok] = h[y[ok], x[ok]]; out[m] = v
    return out

def project(e, n, z):
    return (e * R[0] + n * R[1] + z * R[2] - M['x0']) / S, (M['v1'] - (e * U[0] + n * U[1] + z * U[2])) / S

roads = json.load(open(f'{G}/geo/roads.json'))
keep = [r for r in roads if r['ftCode'] in (2701, 2703, 2704) and r['width_m'] >= 4.5]
print('roads kept', len(keep))
allpts = np.concatenate([np.array([[q[2], q[3]] for q in r['pts']]) for r in keep])
E, N = ll_to_en(allpts[:, 0], allpts[:, 1])
Z = np.full(E.shape, 40.0)
for it in range(6):
    px, py = project(E, N, Z); h = heights(px, py)
    Z = np.where(np.isnan(h), Z, 0.5 * Z + 0.5 * h)
px, py = project(E, N, Z); valid = ~np.isnan(heights(px, py))

out = dict(p=[], w=[], t=[], a=[], b=[])
nodes = {}
def node(x, y):
    k = (round(x / 3), round(y / 3))          # endpoints within ~1 m join
    if k not in nodes: nodes[k] = len(nodes)
    return nodes[k]

i = 0
for r in keep:
    n = len(r['pts']); sl = slice(i, i + n); i += n
    tunnel = r['ftCode'] == 2704
    ok = valid[sl] | tunnel
    # split where the road leaves the map
    run = []
    def flush(run):
        if len(run) < 2: return
        idx = np.array(run)
        xs, ys, es, ns = px[sl][idx], py[sl][idx], E[sl][idx], N[sl][idx]
        if np.hypot(np.diff(es), np.diff(ns)).sum() < 15: return
        flat = np.stack([xs, ys, es, ns], 1).round(1).ravel().tolist()
        out['p'].append(flat); out['w'].append(r['width_m']); out['t'].append(1 if tunnel else 0)
        out['a'].append(0)
        out['b'].append(0)
    for j in range(n):
        if ok[j]: run.append(j)
        else: flush(run); run = []
    flush(run)

# tunnels' projected ends must meet the roads they join: nodes are matched by ground position instead
nodes.clear(); out['a'] = []; out['b'] = []
def gnode(e, n):
    k = (round(e / 1.5), round(n / 1.5))
    if k not in nodes: nodes[k] = len(nodes)
    return nodes[k]
for flat in out['p']:
    out['a'].append(gnode(flat[2], flat[3])); out['b'].append(gnode(flat[-2], flat[-1]))
deg = np.bincount(np.array(out['a'] + out['b']), minlength=len(nodes))
print('pieces', len(out['p']), 'nodes', len(nodes), 'dead ends', int((deg == 1).sum()), 'km', round(sum(np.hypot(np.diff(np.array(f[2::4])), np.diff(np.array(f[3::4]))).sum() for f in out['p']) / 1000, 1))
json.dump(out, open('/home/claude/tinynagasaki/map/roads.json', 'w'), separators=(',', ':'))
print('size', os.path.getsize('/home/claude/tinynagasaki/map/roads.json'))
