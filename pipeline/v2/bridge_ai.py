"""Megami Ohashi restyled by the image model: one generation over the whole bridge, guided by the clean geometric
drawing (bridge_draw.py) already in the map; only the bridge corridor is taken back, aligned and feathered."""
import sys, os, json, io, base64
sys.path.insert(0, '/home/claude/scripts')
import numpy as np, fal
from PIL import Image
X0, Y0, X1, Y1 = 4096, 9600, 6400, 11264        # 2304 x 1664
OUT = '/home/claude/tinynagasaki/map'; D = '/home/claude/g3d/bridge_ai'
def crop():
    im = Image.new('RGB', (X1 - X0, Y1 - Y0))
    for j in range(Y0 // 512, (Y1 - 1) // 512 + 1):
        for i in range(X0 // 512, (X1 - 1) // 512 + 1):
            p = f'{OUT}/0/{i}_{j}.webp'
            if os.path.exists(p): im.paste(Image.open(p).convert('RGB'), (i * 512 - X0, j * 512 - Y0))
    return im
src = crop(); src.save(f'{D}/input.png')
PROMPT = ("This is a section of a hand-drawn isometric pixel-art map of Nagasaki, Japan, in the bright, saturated style of a city-builder game. "
  "In the middle is Megami Ohashi, a long white cable-stayed bridge with two tall white towers (each with two legs and a cross beam), fans of thin white cables, "
  "and a four-lane road deck with white lane markings. Right now the bridge looks flat and computer-generated. "
  "Redraw ONLY the bridge so it matches the hand-drawn pixel-art style of the rest of the image: crisp dark outlines, soft shading on the sides of the deck and towers, "
  "a subtle shadow under the deck, and fine, evenly spaced cables. The road on the bridge must be completely empty: no cars or vehicles at all. "
  "Keep the bridge exactly where it is, with the same length, deck width and angle, the same tower positions and heights, and the same cable layout. "
  "Do not change anything else: keep the sea, the shorelines, the forests, the buildings and the roads at both ends exactly as they are. Do not add text, labels or new objects.")
q = sys.argv[1] if len(sys.argv) > 1 else 'medium'
b = io.BytesIO(); src.save(b, 'PNG'); uri = 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()
args = dict(prompt=PROMPT, image_urls=[uri], num_images=1, image_size={'width': X1 - X0, 'height': Y1 - Y0}, quality=q, output_format='png')
r = fal.run('openai/gpt-image-2/edit', args, 0.25 if q == 'medium' else 0.07)
n = len([f for f in os.listdir(D) if f.startswith('gen')])
fal.download(r['images'][0]['url'], f'{D}/gen{n}.png'); print('saved', f'{D}/gen{n}.png', Image.open(f'{D}/gen{n}.png').size)
