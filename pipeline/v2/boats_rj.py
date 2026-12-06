"""Boat routes through the harbour: shortest water paths between real piers, kept away from the shore.
Output: tinynagasaki/map/boats.json  {"routes": [[x, y, ...] level-0 px], "boats": [{r, kind, speed, phase}]}"""
import json, math, numpy as np
from scipy import ndimage
from skimage.graph import route_through_array
from skimage.measure import approximate_polygon

M = json.load(open('/home/claude/g3d/map_rj.json'))
R, U = np.array(M['right']), np.array(M['up']); S = M['m_per_px']; SEA = 33.15; F = 8
la0 = math.radians(M['lat0']); a = 6378137.0; e2 = 6.69437999014e-3
MR = a * (1 - e2) / (1 - e2 * math.sin(la0) ** 2) ** 1.5; NR = a / math.sqrt(1 - e2 * math.sin(la0) ** 2)
def px(lat, lon):
    e = math.radians(lon - M['lon0']) * NR * math.cos(la0); n = math.radians(lat - M['lat0']) * MR
    v = np.array([e, n, SEA]); return (v @ R - M['x0']) / S, (M['v1'] - v @ U) / S

water = np.load('/tmp/water8.npy')
water = ndimage.binary_opening(water, iterations=1)
dist = ndimage.distance_transform_edt(water)
cost = np.where(water, 1 + 40 * np.exp(-dist / 5), 4000.0)

def snap(x, y, need=4):
    gx, gy = int(x / F), int(y / F)
    ys, xs = np.nonzero(dist >= need)
    k = np.argmin((xs - gx) ** 2 + (ys - gy) ** 2); return int(ys[k]), int(xs[k])

W = {
    'mouth': (1400, 12600), 'mouth2': (2400, 13600), 'megami': px(32.7213, 129.8495),
    'ohato': px(32.7455, 129.8705), 'dejima': px(32.7438, 129.8703), 'matsugae': px(32.7385, 129.8676),
    'yard': px(32.7425, 129.8590), 'asahi': px(32.7500, 129.8655), 'kosuge': px(32.7282, 129.8595),
    'tomachi': px(32.7240, 129.8625), 'akunoura': px(32.7390, 129.8570), 'mizube': px(32.7408, 129.8685),
}
G = {k: snap(*v) for k, v in W.items()}
routes = []
def route(a, b):
    path, _ = route_through_array(cost, G[a], G[b], fully_connected=True, geometric=True)
    p = np.array(path, float)[:, ::-1] * F + F / 2
    p = approximate_polygon(p, tolerance=6)
    # smooth corners (Chaikin, 2 passes)
    for _ in range(2):
        q = [p[0]]
        for i in range(len(p) - 1):
            q += [p[i] * .75 + p[i + 1] * .25, p[i] * .25 + p[i + 1] * .75]
        q.append(p[-1]); p = np.array(q)
    routes.append(p.round(1).ravel().tolist()); return len(routes) - 1

boats = []
def add(a, b, kind, speed, n=1):
    r = route(a, b)
    for i in range(n): boats.append(dict(r=r, kind=kind, speed=speed, phase=round((i + 0.37 * len(boats)) % 1, 3)))
# kinds: 0 small motor boat, 1 ferry, 2 jetfoil, 3 cruise ship, 4 tug, 5 harbour cruise
add('mouth', 'ohato', 1, 5.5)
add('mouth2', 'ohato', 2, 11)
add('mouth', 'matsugae', 3, 3.2)
add('ohato', 'megami', 5, 5)
add('yard', 'kosuge', 4, 3.5)
add('dejima', 'tomachi', 0, 7)
add('asahi', 'akunoura', 0, 6.5)
add('mizube', 'mouth2', 0, 8)
add('tomachi', 'yard', 0, 6)
add('akunoura', 'megami', 0, 7.5)
add('asahi', 'matsugae', 0, 6)
json.dump(dict(routes=routes, boats=boats), open('/home/claude/tinynagasaki/map/boats.json', 'w'), separators=(',', ':'))
print(len(routes), 'routes', [len(r) // 2 for r in routes])
from PIL import Image, ImageDraw
im = Image.fromarray((water * 120).astype(np.uint8)).convert('RGB'); d = ImageDraw.Draw(im)
for r in routes: d.line([(r[i] / F, r[i + 1] / F) for i in range(0, len(r), 2)], fill=(255, 80, 60), width=3)
for k, (y, x) in G.items(): d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 230, 0)); d.text((x + 8, y - 6), k, fill=(255, 255, 255))
im.resize((im.width // 2, im.height // 2)).save('/tmp/boats.png')
