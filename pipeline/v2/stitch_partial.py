"""Re-stitch only part of the map (after adding or redrawing tiles), straight into the live pyramid.
Old tiles keep their colour offsets; only new tiles are balanced against them.
usage: python stitch_partial.py x0 y0 x1 y1   (level-0 pixels; whole 512 chunks covering this box are rebuilt)"""
import sys, os, json, math
args = sys.argv[1:5]; sys.argv = [sys.argv[0], '/home/claude/tinynagasaki/map']
src = open('/home/claude/scripts/stitch_rj.py').read()
exec(src[:src.index("if __name__ == '__main__':")])
X0, Y0, X1, Y1 = map(int, args)
# colour offsets: keep the old ones, solve only for new tiles
f = f'{G}/gen_rj_offsets.json'; d = json.load(open(f)); old = {k: np.array(v) for k, v in d['off'].items()}
new = [t for t in sorted(gen_ids) if t not in old]
redo = [t for t in ('r01_c12', 'r01_c13') if t in gen_ids]       # redrawn tiles are new too
for t in redo: old.pop(t, None); new.append(t)
off = dict(old); off.update({t: np.zeros(3) for t in new})
edges = []
for t in new:
    r, c = int(t[1:3]), int(t[5:7])
    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        n = f'r{r + dr:02d}_c{c + dc:02d}'
        if n not in gen_ids: continue
        A, B = gen_base(t), gen_base(n)
        if dc == 1: a, b = A[:, ST:], B[:, :OV]
        elif dc == -1: a, b = A[:, :OV], B[:, ST:]
        elif dr == 1: a, b = A[ST:, :], B[:OV, :]
        else: a, b = A[:OV, :], B[ST:, :]
        a = a.reshape(-1, 3); b = b.reshape(-1, 3); land = (a[:, 2] > -25) & (b[:, 2] > -25)
        if land.mean() < 0.15: continue
        edges.append((t, n, a[land].mean(0) - b[land].mean(0)))
for _ in range(200):
    acc = {t: np.zeros(3) for t in new}; deg = {t: 0 for t in new}
    for t, n, dd in edges: acc[t] += off[n] - dd; deg[t] += 1
    for t in new: off[t] = np.clip(acc[t] / (deg[t] + 0.3), -12, 12) if deg[t] else np.zeros(3)
OFF = off
json.dump({'ids': sorted(gen_ids), 'off': {k: v.tolist() for k, v in off.items()}}, open(f, 'w'))
print('new tiles', new)
touched = []
for j in range(Y0 // CH, (Y1 - 1) // CH + 1):
    for i in range(X0 // CH, (X1 - 1) // CH + 1):
        if i * CH >= W or j * CH >= H: continue
        img, ga, wat, hm = chunk(i * CH, j * CH)
        Image.fromarray(img.round().astype(np.uint8), 'RGBA').save(f'{OUT}/0/{i}_{j}.webp', quality=86, method=4, alpha_quality=60)
        Image.fromarray(life(img, ga, wat)).save(f'{OUT}/0/{i}_{j}_l.png', optimize=True)
        touched.append((i, j))
    print('row', j, flush=True)
outline()
json.dump(touched, open('/tmp/stitch_partial_touched.json', 'w'))
print('chunks', len(touched))
