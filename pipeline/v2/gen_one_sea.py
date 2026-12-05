import sys, os
sys.argv = ['x']
exec(open('/home/claude/scripts/gen_rj2.py').read().split("if __name__")[0])
P = ('Redraw the FIRST image (an aerial 45-degree view of the mouth of Nagasaki Harbour, about 300 m across) as a detailed isometric pixel-art '
     'illustration in the colours and drawing style of the SECOND image. This tile is OPEN SEA with part of a large cable-stayed bridge (Megami Bridge) and its cables. '
     'Draw ONLY: deep blue sea with small light ripples, the bridge deck, tower and cables exactly where they are in the FIRST image, and any boat that is in the FIRST image. '
     'Do NOT add any land, island, buildings, houses, roads or trees anywhere. Never copy anything from the SECOND image except its colours and style. '
     'Keep the camera angle and framing exactly. No text, no borders.')
tid = 'r11_c06'
for attempt in range(2):
    img, mask, kept = build_input(tid)
    args = dict(prompt=P + (EDGE if kept else ''), image_urls=[png_uri(img), REF], num_images=1, image_size={'width': T, 'height': T}, quality='medium', output_format='png')
    if kept: args['mask_url'] = png_uri(mask)
    r = fal.run('openai/gpt-image-2/edit', args, 0.065)
    tmp = f'{REJ}/{tid}_sea{attempt}.png'; fal.download(r['images'][0]['url'], tmp)
    g = np.asarray(Image.open(tmp).convert('RGB').resize((256, 256)), np.float32)
    blue = float(((g[..., 2] > g[..., 0] + 30) & (g[..., 2] > g[..., 1] + 15)).mean())
    log(id=tid, quality='medium', attempt=20 + attempt, sea=True, blue=round(blue, 3)); print(attempt, 'blue', round(blue, 2), flush=True)
    if blue > 0.75: os.replace(tmp, f'{OUT}/{tid}.png'); break
