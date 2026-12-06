"""Draw the new northern tiles (Stadium City, CocoWalk) one at a time, growing out from the finished edge,
with the same prompts, style picture and neighbour-edge masks as gen_rj2.py."""
import sys, os, json
sys.path.insert(0, '/home/claude/scripts')
src = open('/home/claude/scripts/gen_rj2.py').read()
exec(src[:src.index("if __name__ == '__main__':")])
jobs = sys.argv[1:]
have = {f[:-4] for f in os.listdir(OUT)}
for tid in jobs:
    if tid in have: print('have', tid); continue
    one((tid, 'medium'))
    if stop.is_set(): break
print('DONE')
