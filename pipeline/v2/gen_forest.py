import sys, os, json
sys.argv = ['x']
exec(open('/home/claude/scripts/gen_rj2.py').read().split("if __name__")[0])
FREF = fal.data_uri(f'{OUT}/r02_c05.png', max_side=1024)
FPROMPT = ('Redraw the FIRST image (an aerial 45-degree view of a forested hillside near Nagasaki, Japan, about 300 m across) as a detailed isometric pixel-art '
  'illustration in exactly the same style as the SECOND image, which is an already-finished tile of the same map. '
  'This tile is forest: draw ONLY trees (rounded puffy clusters in 3-4 shades of bright green), following the ridges, valleys and slopes of the FIRST image, '
  'plus any bare ground, rocks or existing road that is clearly visible in the FIRST image. Do NOT add any roads, paths, buildings, houses, water or fields '
  'that are not in the FIRST image. Keep the camera angle and framing exactly. No text, no borders.')
def forest(tid):
    for attempt in range(2):
        img, mask, kept = build_input(tid)
        args = dict(prompt=FPROMPT + (EDGE if kept else ''), image_urls=[png_uri(img), FREF], num_images=1,
                    image_size={'width': T, 'height': T}, quality='low', output_format='png')
        if kept: args['mask_url'] = png_uri(mask)
        r = fal.run('openai/gpt-image-2/edit', args, 0.016)
        tmp = f'{REJ}/{tid}_forest{attempt}.png'; fal.download(r['images'][0]['url'], tmp)
        a = np.asarray(Image.open(tmp).convert('HSV').resize((256, 256)), np.float32); h = a[..., 0] * 360 / 255; s_ = a[..., 1] / 255
        g = float(((h > 60) & (h < 160) & (s_ > 0.3)).mean())
        log(id=tid, quality='low', attempt=10 + attempt, forest=True, green=round(g, 3))
        print(tid, attempt, round(g, 2), flush=True)
        if g > 0.85: os.replace(tmp, f'{OUT}/{tid}.png'); return
with ThreadPoolExecutor(4) as ex: list(ex.map(forest, ['r00_c05', 'r00_c06', 'r01_c05', 'r01_c06', 'r03_c05', 'r03_c06', 'r13_c14', 'r14_c06']))
