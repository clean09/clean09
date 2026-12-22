"""Builds header.webp and header.png: the name as a window onto real loopscope effects.

Usage: python make_header.py <path to loopscope/docs/screenshots>
"""
import glob
import os
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

W, H, NAME = 1600, 500, "clean09"
BG = (236, 232, 222)
FONT = "C:/Windows/Fonts/seguibl.ttf"
# bright, dense effects only: thin line effects do not fill a letter
USE = ["lava", "fire", "tunnel", "ember-waves", "light-storm", "mosaic", "neon-rings", "spectrum",
       "laser-grid", "star-swirl", "neon-tubes", "horizon", "retro-eq", "rain"]


def letters():
    """One mask and x range per letter, scaled so the name runs edge to edge."""
    size, gap = 100, -0.035
    def layout(f):
        x, out = 0, []
        for c in NAME:
            l, t, r, b = f.getbbox(c)
            out.append((c, x - l, x, x + r - l))
            x += r - l + gap * f.size + 0.012 * f.size
        return out, out[-1][3]
    while layout(ImageFont.truetype(FONT, size + 2))[1] < W - 48:
        size += 2
    f = ImageFont.truetype(FONT, size)
    pos, width = layout(f)
    off = (W - width) / 2
    _, top, _, bottom = f.getbbox(NAME)
    y = 28 - top
    masks = []
    for c, dx, x0, x1 in pos:
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).text((dx + off, y), c, font=f, fill=255)
        masks.append((m, int(x0 + off) - 2, int(x1 + off) + 2))
    return masks, y + bottom


def main(folder):
    shots = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(folder, "*.png"))}
    names = [n for n in USE if n in shots]
    masks, base = letters()
    pics = {n: Image.open(shots[n]).convert("RGB") for n in names}

    def frame(state):
        im = Image.new("RGB", (W, H), BG)
        for (m, x0, x1), n in zip(masks, state):
            box = m.getbbox()
            w, h = box[2] - box[0], box[3] - box[1]
            tile = ImageOps.fit(pics[n], (w, h), Image.LANCZOS)
            im.paste(tile, box[:2], m.crop(box))
        return im.crop((0, 0, W, base + 28))

    k = len(NAME)
    state = names[:k]
    frames, order, nxt = [frame(state)], [2, 5, 0, 4, 6, 1, 3], k
    first = list(state)
    # one letter changes at a time, later every letter returns to its first picture
    for i in range(k):
        state[order[i]] = names[nxt % len(names)]
        nxt += 1
        frames.append(frame(state))
    for i in range(k - 1):
        state[order[i]] = first[order[i]]
        frames.append(frame(state))
    frames[0].save("header.png", optimize=True)
    frames[0].save("header.webp", save_all=True, append_images=frames[1:], duration=900, loop=0, quality=72, method=6)
    print(frames[0].size, len(frames), os.path.getsize("header.webp") // 1024, "KB")


main(sys.argv[1])
