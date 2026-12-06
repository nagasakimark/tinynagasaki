"""Tram network for the viewer: GSI tram centrelines (ftCode 2831) and tram stops (8201 next to them),
projected onto the map at the height where the render shows the street. Output tinynagasaki/map/trams.json
  {"p": [[x, y, e, n, ...]], "z": [[...]], "a": [...], "b": [...], "stops": [[piece, s_metres], ...]}"""
import json, math, os, sys
import numpy as np
src = open('/home/claude/scripts/roads_rj.py').read()
exec(src[:src.index("roads = json.load")])          # M, project, heights, ll_to_en ...
from scipy import ndimage
from scipy.spatial import cKDTree
rail = json.load(open(f'{G}/geo/rail.json'))
lines = [r for r in rail if r['ftCode'] == 2831]
def en_of(r): ll = np.array([[q[2], q[3]] for q in r['pts']]); e, n = ll_to_en(ll[:, 0], ll[:, 1]); return np.stack([np.asarray(e, float), np.asarray(n, float)], 1)
tend = cKDTree(np.array([en_of(r)[k] for r in lines for k in (0, -1)]))
stops = [r for r in rail if r['ftCode'] == 8201 and min(tend.query(en_of(r)[0])[0], tend.query(en_of(r)[-1])[0]) < 4]
pass
D = np.load(f'{G}/geo/dsm.npz'); dsm = D['dsm'].astype(np.float32); cell = float(D['cell']); e0, n1 = int(D['e0']), int(D['n1'])
dsm = np.where(np.isfinite(dsm), dsm, np.nanmin(dsm)); ground = ndimage.gaussian_filter(ndimage.grey_opening(dsm, size=(19, 19)), 1.0)
def ground_at(e, n):
    ci = np.clip(((e - e0) / cell).astype(int), 0, dsm.shape[1] - 1); ri = np.clip(((n1 - n) / cell).astype(int), 0, dsm.shape[0] - 1)
    return ground[ri, ci]
P, Z = [], []
for r in lines:
    ll = np.array([[q[2], q[3]] for q in r['pts']]); E, N = ll_to_en(ll[:, 0], ll[:, 1])
    E = np.asarray(E, float); N = np.asarray(N, float); Zg = ground_at(E, N); zf = Zg.copy(); found = np.zeros(len(E), bool)
    for dz in np.arange(-15, 15.1, 0.5):
        z = Zg + dz; px, py = project(E, N, z); hh = heights(px, py); hit = ~found & (np.abs(hh - z) < 1.2); zf[hit] = z[hit]; found |= hit
    if len(zf) >= 3: zf = ndimage.median_filter(zf, 3, mode='nearest')
    px, py = project(E, N, zf)
    if np.isnan(heights(px, py)).all(): continue
    P.append(np.stack([px, py, E, N], 1)); Z.append(zf - 33.15)

# --- snap tracks sideways onto the street (as for roads), keeping the two tracks together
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

OFF = np.arange(-36, 37, 3, dtype=np.float64)
def snap(p):
    xy = p[:, :2]; d = np.diff(xy, axis=0); L = np.hypot(d[:, 0], d[:, 1]); cum_ = np.concatenate([[0], np.cumsum(L)])
    if cum_[-1] < 10: return np.zeros(len(p))
    ss = np.arange(0, cum_[-1], 4.0); seg = np.clip(np.searchsorted(cum_, ss, 'right') - 1, 0, len(L) - 1)
    k = ((ss - cum_[seg]) / np.maximum(L[seg], 1e-3))[:, None]; pts = xy[seg] + d[seg] * k
    nrm = np.stack([-d[seg, 1], d[seg, 0]], 1) / np.maximum(L[seg], 1e-3)[:, None]; hw = 0.35 * 14 / M['m_per_px']
    A = lambda o: asphalt(pts[:, 0] + nrm[:, 0] * o, pts[:, 1] + nrm[:, 1] * o)
    sc = np.stack([(A(o) + np.minimum(A(o - hw), A(o + hw))) / 2 for o in OFF], 1)
    scs = ndimage.uniform_filter1d(sc, 40, axis=0, mode='nearest') - 0.0015 * np.abs(OFF)[None]
    best = OFF[np.argmax(scs, 1)]; gain = scs.max(1) - scs[:, len(OFF) // 2]; best = np.where(gain > 0.05, best, 0)
    best = ndimage.gaussian_filter1d(ndimage.median_filter(best, 9, mode='nearest'), 6, mode='nearest')
    return np.interp(cum_, ss, best)
# join ends within 3 m
ends = np.array([p[k, 2:4] for p in P for k in (0, -1)]); par = list(range(len(ends)))
def find(a):
    while par[a] != a: par[a] = par[par[a]]; a = par[a]
    return a
for a, b in cKDTree(ends).query_pairs(15.0): par[find(a)] = find(b)
cid = {}; A, B = [], []
for i in range(len(P)):
    for k, L in ((0, A), (1, B)): L.append(cid.setdefault(find(2 * i + k), len(cid)))
for i, p in enumerate(P):       # make the joined ends meet exactly
    for k, j in ((0, 0), (-1, 1)):
        g = [q for q in range(len(ends)) if find(q) == find(2 * i + j)]; c = ends[g].mean(0); p[k, 2:4] = c
shifts = []
for p in P:
    o = snap(p); d = np.gradient(p[:, :2], axis=0); n_ = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    shifts.append(o[:, None] * n_)
nodeshift = {}
for i in range(len(P)):
    for k, nd in ((0, A[i]), (-1, B[i])): nodeshift.setdefault(nd, []).append(shifts[i][k])
nodeshift = {k: np.mean(v, 0) for k, v in nodeshift.items()}
for i, p in enumerate(P):
    sh = shifts[i]; cl = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[:, 2:4], axis=0).T))])
    wa = np.clip(1 - cl / 50, 0, 1)[:, None]; wb = np.clip(1 - (cl[-1] - cl) / 50, 0, 1)[:, None]
    sh = sh * (1 - wa) * (1 - wb) + nodeshift[A[i]] * wa * (1 - wb) + nodeshift[B[i]] * wb * (1 - wa) + (nodeshift[A[i]] + nodeshift[B[i]]) / 2 * wa * wb
    p[:, :2] += sh
# which way each track runs: trams keep left, so a track with its partner on the right runs forwards
okdir = []
allv2 = np.concatenate([p[:, 2:4] for p in P]); own2 = np.concatenate([np.full(len(p), i) for i, p in enumerate(P)]); tr2 = cKDTree(allv2)
for i, p in enumerate(P):
    votes = 0
    for k in range(len(p)):
        m = p[k, 2:4]; t = p[min(k + 1, len(p) - 1), 2:4] - p[max(k - 1, 0), 2:4]
        for j in tr2.query_ball_point(m, 7):
            if own2[j] == i: continue
            v = allv2[j] - m; cr = t[0] * v[1] - t[1] * v[0]
            if np.hypot(*v) > 1.5: votes += 1 if cr < 0 else -1
    okdir.append(1 if votes > 2 else -1 if votes < -2 else 0)
print('one-way tracks', sum(1 for o in okdir if o), 'of', len(okdir))
cum = [np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[:, 2:4], axis=0).T))]) for p in P]
# stops: centre of each stop marker, placed on the nearest tram piece
allv = np.concatenate([p[:, 2:4] for p in P]); own = np.concatenate([np.full(len(p), i) for i, p in enumerate(P)]); idx = np.concatenate([np.arange(len(p)) for p in P])
tree = cKDTree(allv); S = []
for st in stops:
    ll = np.array([[q[2], q[3]] for q in st['pts']]); E, N = ll_to_en(ll[:, 0], ll[:, 1]); c = np.array([np.mean(E), np.mean(N)])
    d, vi = tree.query(c)
    if d > 25: continue
    pi, k = own[vi], idx[vi]; S.append([int(pi), round(float(cum[pi][k]), 1)])
S = sorted(set(map(tuple, S)))
deg = np.bincount(A + B); print('tram pieces', len(P), 'nodes', len(cid), 'terminals', int((deg == 1).sum()), 'stops', len(S), 'km', round(sum(c[-1] for c in cum) / 1000, 1))
json.dump(dict(p=[[round(float(v), 1) for v in p.ravel()] for p in P], z=[[round(float(v), 1) for v in z] for z in Z], a=A, b=B, stops=S, ok=okdir),
          open('/home/claude/tinynagasaki/map/trams.json', 'w'), separators=(',', ':'))
