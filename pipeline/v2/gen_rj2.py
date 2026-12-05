"""Second generation round with neighbour context.

Each tile's input is its Google render, with the overlap strips next to already-finished AI neighbours replaced by
those neighbours' pixels (and protected with a mask), so roads and coastlines continue across the join.
Order: Megami Ohashi bridge tiles, Inasayama redo, then town tiles (medium), then forest tiles (low quality).
Tiles that ignore their input (copying the style picture) are retried once without the style picture, then dropped.
"""
import sys, os, json, time, threading, io, base64
sys.path.insert(0, '/home/claude/scripts')
import fal, numpy as np
from PIL import Image, ImageFilter
from concurrent.futures import ThreadPoolExecutor

G = '/home/claude/g3d'; R = f'{G}/render_rj'; OUT = f'{G}/gen_rj'; REJ = f'{G}/gen_rj_rejected2'
os.makedirs(REJ, exist_ok=True)
LOG = f'{G}/gen_rj2.jsonl'
M = json.load(open(f'{G}/map_rj.json')); T, ST = M['tile_px'], M['stride_px']; OV = T - ST
info = json.load(open(f'{G}/tile_info_rj.json'))
lock = threading.Lock(); stop = threading.Event()

s = open('/home/claude/scripts/faltest_v2.py').read()
BASE = s.split('PROMPT = """')[1].split('"""')[0].replace('Tomachi, Nagasaki, Japan', 'Nagasaki, Japan, about 300 m across')
BASE = BASE.replace('Match the art style, colour richness, outline weight and level of detail of the SECOND image. Use the first image for ALL content and layout; use the second image only for style.',
  'Match the art style, colour richness, outline weight and level of detail of the SECOND image. Use the SECOND image ONLY as a sample of colours and drawing style: never copy any of its content, layout, buildings, parks, water or shoreline. Everything you draw must come from the FIRST image.')
EDGE = ('\n\nSome edge strips of the FIRST image are already finished illustration from the neighbouring map tiles. '
        'Keep those strips exactly as they are, and continue every road, path, railway, river, shoreline, wall and building smoothly into them, '
        'matching their colours, line positions and widths, so the tiles join without a visible seam.')
NOREF = BASE.split('STYLE:')[0].replace(' Match the art style, colour richness, outline weight and level of detail of the SECOND image. Use the SECOND image ONLY as a sample of colours and drawing style: never copy any of its content, layout, buildings, parks, water or shoreline. Everything you draw must come from the FIRST image.', '') + 'STYLE:' + BASE.split('STYLE:')[1]
NOREF = NOREF.replace(' like the SECOND image', '').replace('the SECOND image', 'a bright modern city-builder game')
REF = fal.data_uri('/mnt/user-data/uploads/ace11ab8-image.png', max_side=1024)

def png_uri(im):
    b = io.BytesIO(); im.save(b, 'PNG'); return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()

def gen_path(r, c): return f'{OUT}/r{r:02d}_c{c:02d}.png'

def build_input(tid):
    r, c = info[tid]['row'], info[tid]['col']
    img = Image.open(f'{R}/{tid}.png').convert('RGB'); keep = np.zeros((T, T), bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0: continue
            p = gen_path(r + dr, c + dc)
            if not os.path.exists(p): continue
            n = Image.open(p).convert('RGB').resize((T, T))
            # region of this tile covered by the neighbour, in this tile's pixels
            x0 = ST if dc == 1 else 0; x1 = OV if dc == -1 else T
            y0 = ST if dr == 1 else 0; y1 = OV if dr == -1 else T
            nx0, ny0 = x0 - dc * ST, y0 - dr * ST
            img.paste(n.crop((nx0, ny0, nx0 + (x1 - x0), ny0 + (y1 - y0))), (x0, y0))
            keep[y0:y1, x0:x1] = True
    mask = Image.fromarray(np.where(keep, 255, 0).astype(np.uint8))
    rgba = Image.new('RGBA', (T, T), (0, 0, 0, 0)); rgba.putalpha(mask)   # opaque = keep, transparent = draw
    return img, rgba, int(keep.sum())

def fidelity(tid, gen):
    def feat(im):
        g = im.convert('L').resize((128, 128), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1)); a = np.asarray(g, np.float32)
        gx = np.diff(a, axis=1)[:-1]; gy = np.diff(a, axis=0)[:, :-1]; m = np.hypot(gx, gy)
        return (m - m.mean()) / (m.std() + 1e-6), (a - a.mean()) / (a.std() + 1e-6)
    e1, l1 = feat(Image.open(f'{R}/{tid}.png')); e2, l2 = feat(gen)
    return float((e1 * e2).mean()), float((l1 * l2).mean())

def log(**k):
    with lock, open(LOG, 'a') as f: f.write(json.dumps(dict(t=time.time(), **k)) + '\n')

def one(job):
    tid, quality = job
    if stop.is_set() or os.path.exists(f'{OUT}/{tid}.png'): return
    cost = 0.065 if quality == 'medium' else 0.016
    for attempt, use_ref in ((0, True), (1, False)):
        if stop.is_set(): return
        img, mask, kept = build_input(tid)
        args = dict(prompt=(BASE if use_ref else NOREF) + (EDGE if kept else ''), image_urls=[png_uri(img)] + ([REF] if use_ref else []),
                    num_images=1, image_size={'width': T, 'height': T}, quality=quality, output_format='png')
        if kept: args['mask_url'] = png_uri(mask)
        try:
            r = fal.run('openai/gpt-image-2/edit', args, cost)
        except Exception as e:
            msg = str(e); log(id=tid, err=msg[:400])
            if 'balance' in msg.lower() or 'locked' in msg.lower() or ' 402 ' in msg or ' 403 ' in msg:
                print('OUT OF CREDIT', flush=True); stop.set()
            return
        tmp = f'{REJ}/{tid}_try{attempt}.png'; fal.download(r['images'][0]['url'], tmp)
        g = Image.open(tmp).convert('RGB'); fe, fl = fidelity(tid, g)
        bad = fl < 0.28 and fe < 0.25
        log(id=tid, quality=quality, attempt=attempt, ref=use_ref, kept=kept, fe=round(fe, 3), fl=round(fl, 3), bad=bad)
        print(('BAD ' if bad else 'ok  ') + tid, quality, attempt, round(fe, 2), round(fl, 2), flush=True)
        if not bad:
            os.replace(tmp, f'{OUT}/{tid}.png'); return

if __name__ == '__main__':
    have = {f[:-4] for f in os.listdir(OUT)}
    todo = [k for k, v in info.items() if k not in have and v['e'] <= 0.5]
    bridge = ['r12_c05', 'r11_c06', 'r11_c08', 'r09_c09', 'r06_c11', 'r08_c09']
    land = [k for k in todo if not (info[k]['s'] > 0.85 or info[k]['e'] + info[k]['s'] > 0.9)]
    inasa = [k for k in land if info[k]['tier'] == 3]
    def ring(k):   # distance (in tiles) to the nearest already-drawn tile, so the map grows outward
        r, c = info[k]['row'], info[k]['col']
        return min([max(abs(r - int(h[1:3])), abs(c - int(h[5:7]))) for h in have] + [99])
    jobs = [(k, 'medium') for k in bridge if k in todo]
    jobs += [(k, 'medium' if info[k]['bright'] >= 0.1 else 'low') for k in sorted(inasa, key=ring)]
    rest = [k for k in land if k not in inasa]
    jobs += [(k, 'medium') for k in sorted([k for k in rest if info[k]['bright'] >= 0.1], key=lambda k: (ring(k), info[k]['dist']))]
    jobs += [(k, 'low') for k in sorted([k for k in rest if info[k]['bright'] < 0.1], key=lambda k: (ring(k), info[k]['dist']))]
    print('jobs', len(jobs), sum(q == 'medium' for _, q in jobs), 'medium', flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, jobs))
    print('DONE', 'stopped' if stop.is_set() else 'all', flush=True)
