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
# road height: ground level for ordinary roads (the surface model with buildings and trees opened away),
# the bridge deck for bridges (the highest height that agrees with what the render shows there)
from scipy import ndimage
D = np.load(f'{G}/geo/dsm.npz'); dsm = D['dsm'].astype(np.float32); cell = float(D['cell']); e0, n1 = int(D['e0']), int(D['n1'])
dsm = np.where(np.isfinite(dsm), dsm, np.nanmin(dsm))
k = max(3, int(round(36 / cell)) | 1)
ground = ndimage.grey_opening(dsm, size=(k, k)); ground = ndimage.gaussian_filter(ground, 1.0)
def ground_at(e, n):
    ci = np.clip(((e - e0) / cell).astype(int), 0, dsm.shape[1] - 1); ri = np.clip(((n1 - n) / cell).astype(int), 0, dsm.shape[0] - 1)
    return ground[ri, ci]
Zg = ground_at(E, N)
code = np.concatenate([np.full(len(r['pts']), r['ftCode']) for r in keep])
Z = Zg.copy()
# ordinary roads: the lowest height near the ground estimate at which the render shows a surface (the road itself)
nb = ~(code == 2703); En, Nn, Zn = E[nb], N[nb], Zg[nb]; found = np.zeros(En.shape, bool); zf = Zn.copy()
for dz in np.arange(-20, 20.1, 0.5):
    z = Zn + dz; px_, py_ = project(En, Nn, z); hh = heights(px_, py_)
    hit = ~found & (np.abs(hh - z) < 1.2); zf[hit] = z[hit]; found |= hit
print('roads seen in the render', round(found.mean(), 3))
Z[nb] = zf
br = code == 2703
if br.any():
    best = Zg[br].copy(); Eb, Nb = E[br], N[br]
    for z in np.arange(140, 30, -1.0):                # from the top down: first height where the render's surface matches
        px_, py_ = project(Eb, Nb, np.full(Eb.shape, z)); hh = heights(px_, py_)
        hit = (np.abs(hh - z) < 2.5) & (best == Zg[br]) & (z > Zg[br] + 4)
        best[hit] = z
    Z[br] = best
i0 = 0
for r in keep:
    n = len(r['pts'])
    if n >= 3: Z[i0:i0 + n] = ndimage.median_filter(Z[i0:i0 + n], size=3, mode='nearest')
    i0 += n
px, py = project(E, N, Z); valid = ~np.isnan(heights(px, py))
out = dict(p=[], w=[], t=[], a=[], b=[], z=[])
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
        out['z'].append([round(float(q), 1) for q in (Z[sl][idx] - 33.15)])
        out['p'].append(flat); out['w'].append(r['width_m']); out['t'].append(1 if tunnel else 0)
        out['a'].append(0)
        out['b'].append(0)
    for j in range(n):
        if ok[j]: run.append(j)
        else: flush(run); run = []
    flush(run)

# --- tidy the network: join loose ends, split roads at T-junctions, drop dead-end spurs (cars never get stuck)
from scipy.spatial import cKDTree
def topology(JOIN=4.0):
    P = [np.array(f, np.float64).reshape(-1, 4) for f in out['p']]; Zs = [np.array(z, np.float64) for z in out['z']]
    # 1) ends within JOIN metres become one junction
    ends = np.array([P[i][k, 2:4] for i in range(len(P)) for k in (0, -1)])
    par = list(range(len(ends)))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in cKDTree(ends).query_pairs(JOIN): par[find(a)] = find(b)
    groups = {}
    for i in range(len(ends)): groups.setdefault(find(i), []).append(i)
    for g in groups.values():
        c = np.mean([np.r_[P[i // 2][0 if i % 2 == 0 else -1]] for i in g], 0)
        for i in g: P[i // 2][0 if i % 2 == 0 else -1] = c
    centres = np.array([np.mean([ends[i] for i in g], 0) for g in groups.values()])
    # 2) a road end that touches the middle of another road splits that road there
    allv = np.concatenate([p[:, 2:4] for p in P]); owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(P)])
    vt = cKDTree(allv); cuts = {}
    for c in centres:
        for vi in vt.query_ball_point(c, 40):
            pi = owner[vi]; p = P[pi]
            if pi in cuts and any(np.hypot(*(cc - c)) < 1 for _, _, cc in cuts[pi]): continue
            # nearest point on this road's segments
            a, b = p[:-1, 2:4], p[1:, 2:4]; d = b - a; L2 = np.maximum((d * d).sum(1), 1e-9)
            t = np.clip(((c - a) * d).sum(1) / L2, 0, 1); q = a + d * t[:, None]; dist = np.hypot(*(q - c).T)
            k = int(np.argmin(dist))
            if dist[k] > JOIN: continue
            s_ = np.concatenate([[0], np.cumsum(np.sqrt(L2))]); at = s_[k] + t[k] * np.sqrt(L2[k])
            if at < 3 or at > s_[-1] - 3: continue        # already an end
            cuts.setdefault(pi, []).append((k, t[k], c))
    NP, NZ, NW, NT = [], [], [], []
    for pi, p in enumerate(P):
        z = Zs[pi]
        if pi not in cuts:
            NP.append(p); NZ.append(z); NW.append(out['w'][pi]); NT.append(out['t'][pi]); continue
        pts = [(k + t, None) for k, t, c in cuts[pi]]
        rows, zz = list(p), list(z); ins = []
        for k, t, c in sorted(cuts[pi], key=lambda x: -(x[0] + x[1])):
            v = p[k] + (p[k + 1] - p[k]) * t; v[2:4] = c; zv = z[k] + (z[k + 1] - z[k]) * t
            rows.insert(k + 1, v); zz.insert(k + 1, zv); ins.append(k + 1)
        # indices of inserted vertices after all inserts
        rows = np.array(rows); zz = np.array(zz)
        cutpos = sorted(i for i in range(len(rows)) if any(np.allclose(rows[i, 2:4], c) for _, _, c in cuts[pi]) and 0 < i < len(rows) - 1)
        prev = 0
        for i in cutpos + [len(rows) - 1]:
            if i - prev >= 1:
                NP.append(rows[prev:i + 1]); NZ.append(zz[prev:i + 1]); NW.append(out['w'][pi]); NT.append(out['t'][pi])
            prev = i
    # 3) prune spurs and small islands of road
    key = lambda v: (round(v[2] / 1.5), round(v[3] / 1.5))
    alive = [True] * len(NP)
    while True:
        deg = {}
        for i, p in enumerate(NP):
            if alive[i]:
                for k in (key(p[0]), key(p[-1])): deg[k] = deg.get(k, 0) + 1
        kill = [i for i, p in enumerate(NP) if alive[i] and (deg[key(p[0])] == 1 or deg[key(p[-1])] == 1 or key(p[0]) == key(p[-1]))]
        if not kill: break
        for i in kill: alive[i] = False
    # connected components: keep big ones
    par2 = {}
    def f2(a):
        par2.setdefault(a, a)
        while par2[a] != a: par2[a] = par2[par2[a]]; a = par2[a]
        return a
    for i, p in enumerate(NP):
        if alive[i]: par2[f2(key(p[0]))] = f2(key(p[-1]))
    comp = {}
    for i, p in enumerate(NP):
        if alive[i]:
            L = np.hypot(*np.diff(p[:, 2:4], axis=0).T).sum(); r = f2(key(p[0])); comp[r] = comp.get(r, 0) + L
    for i, p in enumerate(NP):
        if alive[i] and comp[f2(key(p[0]))] < 1500: alive[i] = False
    out['p'] = [[round(float(q), 1) for q in p.ravel()] for i, p in enumerate(NP) if alive[i]]
    out['z'] = [[round(float(q), 1) for q in z] for i, z in enumerate(NZ) if alive[i]]
    out['w'] = [w for i, w in enumerate(NW) if alive[i]]; out['t'] = [t for i, t in enumerate(NT) if alive[i]]
    print('network: pieces', len(out['p']), 'cut at T-junctions', sum(len(v) for v in cuts.values()))
topology()
def gnode(e, n):
    k = (round(e / 1.5), round(n / 1.5))
    if k not in nodes: nodes[k] = len(nodes)
    return nodes[k]
# --- snap each road sideways onto the asphalt seen in the render (GSI centrelines can be several metres off)
from PIL import Image
rcache = {}
def rtile(r, c):
    if (r, c) not in rcache:
        if len(rcache) > 60: rcache.pop(next(iter(rcache)))
        p = f'{G}/render_rj/r{r:02d}_c{c:02d}.png'
        if os.path.exists(p):
            a_ = np.asarray(Image.open(p).convert('RGB'), np.float32)
            lum = a_ @ np.array([.299, .587, .114], np.float32); sat = a_.max(-1) - a_.min(-1)
            asp = np.exp(-sat / 14.0) * ((lum > 50) & (lum < 175)) * (1 - ((a_[..., 2] > a_[..., 0] + 18) & (lum < 120)))
            rcache[(r, c)] = ndimage.gaussian_filter(asp.astype(np.float32), 2.0)
        else: rcache[(r, c)] = None
    return rcache[(r, c)]
def asphalt(x, y):
    c = np.clip(((x - 64) // ST).astype(int), 0, M['cols'] - 1); r = np.clip(((y - 64) // ST).astype(int), 0, M['rows'] - 1)
    out = np.zeros(x.shape, np.float32)
    for rr, cc in set(zip(r.ravel().tolist(), c.ravel().tolist())):
        t = rtile(rr, cc)
        if t is None: continue
        m = (r == rr) & (c == cc); xi = np.clip((x[m] - cc * ST).astype(int), 0, T - 1); yi = np.clip((y[m] - rr * ST).astype(int), 0, T - 1)
        out[m] = t[yi, xi]
    return out
OFF = np.arange(-27, 28, 3, dtype=np.float32)
moves = []
for pi, flat in enumerate(out['p']):
    if out['t'][pi]: moves.append(None); continue
    v = np.array(flat, np.float32).reshape(-1, 4); xy = v[:, :2]
    d = np.diff(xy, axis=0); L = np.hypot(d[:, 0], d[:, 1]); cum = np.concatenate([[0], np.cumsum(L)])
    if cum[-1] < 20: moves.append(None); continue
    ss = np.arange(0, cum[-1], 4.0); seg = np.clip(np.searchsorted(cum, ss, 'right') - 1, 0, len(L) - 1)
    k = ((ss - cum[seg]) / np.maximum(L[seg], 1e-3))[:, None]; pts = xy[seg] + d[seg] * k
    nrm = np.stack([-d[seg, 1], d[seg, 0]], 1) / np.maximum(L[seg], 1e-3)[:, None]
    hw = 0.35 * out['w'][pi] / M['m_per_px']                       # look for asphalt across the road's width, so lines centre on it
    A = lambda o: asphalt(pts[:, 0] + nrm[:, 0] * o, pts[:, 1] + nrm[:, 1] * o)
    sc = np.stack([(A(o) + np.minimum(A(o - hw), A(o + hw))) / 2 for o in OFF], 1)   # samples x offsets
    win = max(3, int(160 / 4))                                                                        # judge over ~45 m
    scs = ndimage.uniform_filter1d(sc, win, axis=0, mode='nearest') - 0.0015 * np.abs(OFF)[None]       # prefer small moves
    best = OFF[np.argmax(scs, 1)]; gain = scs.max(1) - scs[:, len(OFF) // 2]
    best = np.where(gain > 0.06, best, 0)
    best = ndimage.gaussian_filter1d(ndimage.median_filter(best, 9, mode='nearest'), 6, mode='nearest')
    # per vertex
    vo = np.interp(cum, ss, best)
    vn = np.zeros((len(xy), 2), np.float32)
    for q in range(len(xy)):
        dd = (d[min(q, len(d) - 1)] + d[max(q - 1, 0)]); vn[q] = [-dd[1], dd[0]] / max(np.hypot(*dd), 1e-3)
    moves.append((vo[:, None] * vn, cum))
# junctions: every road meeting at a junction gets the same shift there
nodes.clear()
ends = {}
for pi, flat in enumerate(out['p']):
    for at, (e_, n_) in ((0, (flat[2], flat[3])), (-1, (flat[-2], flat[-1]))):
        if moves[pi] is not None: ends.setdefault(gnode(e_, n_), []).append(moves[pi][0][at])
nshift = {k: np.mean(v, 0) for k, v in ends.items()}
for pi, flat in enumerate(out['p']):
    if moves[pi] is None: continue
    mv, cum = moves[pi]; v = np.array(flat, np.float32).reshape(-1, 4)
    a0 = nshift[gnode(flat[2], flat[3])]; a1 = nshift[gnode(flat[-2], flat[-1])]
    wa = np.clip(1 - cum / 60, 0, 1)[:, None]; wb = np.clip(1 - (cum[-1] - cum) / 60, 0, 1)[:, None]
    mv = mv * (1 - wa) * (1 - wb) + a0 * wa * (1 - wb) + a1 * wb * (1 - wa) + (a0 + a1) / 2 * wa * wb
    mv[0] = a0; mv[-1] = a1
    v[:, :2] += mv; out['p'][pi] = [round(float(q), 1) for q in v.ravel()]
print('snapped')
nodes.clear()
# tunnels' projected ends must meet the roads they join: nodes are matched by ground position instead
nodes.clear(); out['a'] = []; out['b'] = []
for flat in out['p']:
    out['a'].append(gnode(flat[2], flat[3])); out['b'].append(gnode(flat[-2], flat[-1]))
deg = np.bincount(np.array(out['a'] + out['b']), minlength=len(nodes))
print('pieces', len(out['p']), 'nodes', len(nodes), 'dead ends', int((deg == 1).sum()), 'km', round(sum(np.hypot(np.diff(np.array(f[2::4])), np.diff(np.array(f[3::4]))).sum() for f in out['p']) / 1000, 1))
json.dump(out, open('/home/claude/tinynagasaki/map/roads.json', 'w'), separators=(',', ':'))
print('size', os.path.getsize('/home/claude/tinynagasaki/map/roads.json'))
