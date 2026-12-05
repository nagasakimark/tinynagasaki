"""Generate tinyRJ-style tiles with GPT Image 2 (medium) in priority order until fal credit runs out.
Skips tiles that are mostly empty or mostly sea (painted for free later)."""
import sys, os, json, time, threading
sys.path.insert(0, '/home/claude/scripts')
import fal, numpy as np
from concurrent.futures import ThreadPoolExecutor
R = '/home/claude/g3d/render_rj'; OUT = '/home/claude/g3d/gen_rj'; os.makedirs(OUT, exist_ok=True)
LOG = '/home/claude/g3d/gen_rj.jsonl'
SEA = float(open('/home/claude/g3d/sea_level.txt').read())
s = open('/home/claude/scripts/faltest_v2.py').read()
PROMPT = s.split('PROMPT = """')[1].split('"""')[0].replace('Tomachi, Nagasaki, Japan', 'Nagasaki, Japan, about 300 m across')
PROMPT = PROMPT.replace('- Roads: clean grey asphalt', '- Sea and harbour water: clean bright blue with gentle lighter ripples; boats and ships stay exactly where they are.\n- Roads: clean grey asphalt')
ref = fal.data_uri('/mnt/user-data/uploads/ace11ab8-image.png', max_side=1024)
tiles = json.load(open('/home/claude/g3d/tiles_rj.json'))
stop = threading.Event()

def log(**k):
    with open(LOG, 'a') as f: f.write(json.dumps(dict(t=time.time(), **k)) + '\n')

def one(t):
    tid = t['id']; out = f'{OUT}/{tid}.png'
    if stop.is_set() or os.path.exists(out): return
    while not os.path.exists(f'{R}/{tid}_h.npy'):      # wait for the render
        if stop.is_set(): return
        time.sleep(10)
    h = np.load(f'{R}/{tid}_h.npy').astype(np.float32)
    empty = np.isnan(h).mean(); sea = np.nan_to_num(h < SEA + 1.5, nan=0).mean()
    if empty > 0.5 or sea > 0.85 or empty + sea > 0.9:
        log(id=tid, skip=True, empty=round(float(empty), 3), sea=round(float(sea), 3)); return
    for attempt in range(2):
        try:
            r = fal.run('openai/gpt-image-2/edit', dict(prompt=PROMPT, image_urls=[fal.data_uri(f'{R}/{tid}.png', fmt='PNG'), ref],
                        num_images=1, image_size={'width': 1024, 'height': 1024}, quality='medium', output_format='png'), 0.05)
            fal.download(r['images'][0]['url'], out); log(id=tid, ok=True, tier=t['tier']); print('ok', tid, t['tier'], flush=True); return
        except Exception as e:
            msg = str(e); log(id=tid, err=msg[:400])
            if any(k in msg.lower() for k in ('balance', 'credit', 'exhausted', 'payment', 'locked', 'insufficient')) or ' 402 ' in msg or ' 403 ' in msg:
                print('OUT OF CREDIT / ACCOUNT STOP:', msg[:300], flush=True); stop.set(); return
            print('err', tid, msg[:200], flush=True); time.sleep(5)

with ThreadPoolExecutor(4) as ex:
    list(ex.map(one, tiles))
print('DONE', 'stopped' if stop.is_set() else 'all tiles', flush=True)
