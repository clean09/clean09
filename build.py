"""Builds the pictures of the profile page, wherever possible from real output of the projects.

    python build.py <material folder> [scene ...]

Material: <effect>_NN.jpg   frames recorded from loopscope
          s/kNN.png         Saturn, rendered by PrimSieb
          segue.json        two transitions planned by Segue for its demo songs
          mel.npy           loudness per pitch and moment of the Hörbild demo track
New project? Write one function that returns a list of frames and add it to SCENES.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import ndimage
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

W = 1600
INK, BONE, ACID = (11, 11, 12), (236, 232, 222), (205, 246, 70)
BLACK = "C:/Windows/Fonts/seguibl.ttf"
SERIF = "C:/Windows/Fonts/georgiai.ttf"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
SRC = "."


# ---------- type ----------
def word_mask(text, size, width, track=-0.02):
    """The word as one tightly set mask, scaled to an exact width."""
    f = ImageFont.truetype(BLACK, 500)
    x, parts = 0, []
    for c in text:
        l, _, r, _ = f.getbbox(c)
        parts.append((c, x - l))
        x += r - l + (0.05 + track) * 500
    m = Image.new("L", (int(x) + 40, 900), 0)
    for c, px in parts:
        layer = Image.new("L", m.size, 0)
        ImageDraw.Draw(layer).text((px, 0), c, font=f, fill=255)
        m = ImageChops.lighter(m, layer)
    m = m.crop(m.getbbox())
    h = size or round(m.height * width / m.width)
    return m.resize((width, h), Image.LANCZOS)


def line(im, xy, text, size, fill, anchor="ls"):
    ImageDraw.Draw(im).text(xy, text, font=ImageFont.truetype(SERIF, size), fill=fill, anchor=anchor)


def film(effect):
    return [Image.open(p).convert("RGB") for p in sorted(glob.glob(os.path.join(SRC, effect + "_*.jpg")))]


def save(name, frames, ms, quality=74, lossless=False, still=0):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    frames[still].save(path + ".png", optimize=True)
    frames[0].save(path + ".webp", save_all=True, append_images=frames[1:], duration=ms, loop=0,
                   quality=quality, method=4, lossless=lossless)
    print(name, frames[0].size, len(frames), os.path.getsize(path + ".webp") // 1024, "KB")


# ---------- scenes ----------
def name():
    """The account name: every letter is a window onto a running loopscope effect."""
    tour = ["lava", "fire", "tunnel", "ember-waves", "neon-rings", "mosaic", "horizon", "laser-grid", "neon-tubes", "star-swirl"]
    films = {t: film(t) for t in tour}
    m = word_mask("clean09", None, W - 60, -0.03)
    H = m.height + 60
    full = Image.new("L", (W, H), 0)
    full.paste(m, (30, 30))
    cols = np.asarray(full).max(0) > 0
    edges = np.flatnonzero(np.diff(np.r_[0, cols.astype(int), 0]))
    spans = list(zip(edges[::2], edges[1::2]))
    n, frames = 56, []
    for i in range(n):
        im = Image.new("RGB", (W, H), BONE)
        for k, (a, b) in enumerate(spans):
            # hard cut every 28 frames, a different moment for every letter
            shot = ((i + n - k * 4) // 28) % 2
            clip = films[tour[(k + 7 * shot) % len(tour)]]
            j = i % 26
            pic = clip[j if j < 14 else 26 - j]
            box = full.crop((a, 0, b, H)).getbbox()
            w, h = b - a, box[3] - box[1]
            im.paste(ImageOps.fit(pic, (w, h), Image.LANCZOS), (a, box[1]), full.crop((a, box[1], b, box[3])))
        frames.append(im)
    save("name", frames, 90, 70)


def loopscope():
    """Full-bleed effects, cut hard on a beat, with the name cropped by the edge."""
    H = 760
    m = word_mask("loopscope", None, W + 70, -0.045)
    frames = []
    for t in ["horizon", "tunnel", "fire", "laser-grid", "lava", "neon-rings"]:
        for pic in film(t)[:11]:
            im = ImageOps.fit(pic, (W, H), Image.LANCZOS)
            im.paste(BONE, (-35, H - m.height + int(m.height * 0.2)), m)
            line(im, (44, 92), "see what your computer hears", 66, BONE)
            frames.append(im)
    save("loopscope", frames, 90, 62)


def video_sense():
    """Pure noise. The words exist only in time: their pixels flicker, the others stay."""
    cell, gw, gh = 8, W // 8, 76
    rng = np.random.default_rng(9)
    m = np.asarray(word_mask("video-sense", None, W - 90, 0.0).resize((gw - 12, 40), Image.LANCZOS)) > 110
    inside = np.zeros((gh, gw), bool)
    inside[18:58, 6:6 + m.shape[1]] = m
    base = rng.random((gh, gw)) < 0.5
    frames, stack = [], []
    for _ in range(16):
        noise = np.where(inside, rng.random((gh, gw)) < 0.5, base)
        stack.append(noise)
        rgb = np.where(noise[..., None], np.array(BONE), np.array(INK)).astype(np.uint8)
        frames.append(Image.fromarray(rgb).resize((W, gh * cell), Image.NEAREST))
    save("video-sense", frames, 130, lossless=True)
    # what the tool sees: how often each pixel changes
    change = np.mean([a != b for a, b in zip(stack, stack[1:])], 0)[..., None]
    rgb = (np.array(INK) + (np.array(BONE) - np.array(INK)) * np.clip(change * 1.7, 0, 1)).astype(np.uint8)
    Image.fromarray(rgb).resize((W, gh * cell), Image.NEAREST).save(os.path.join(OUT, "video-sense.png"), optimize=True)


def hoerbild():
    """The demo song as a mountain range: time runs into the distance, pitch from left to right."""
    H, rows = 820, 34
    mel = np.load(os.path.join(SRC, "mel.npy")).astype(float)
    mel = (mel - np.percentile(mel, 25)) / (np.percentile(mel, 99.7) - np.percentile(mel, 25))
    mel = np.clip(mel, 0, 1.1) ** 1.6
    step = mel.shape[1] // 180
    slices = np.stack([mel[:, i * step:(i + 1) * step].mean(1) for i in range(180)])
    slices = (slices + np.roll(slices, 1, 0) + np.roll(slices, -1, 0)) / 3
    x = np.linspace(2, 60, 300)  # the demo song has little above that
    ridge = np.stack([np.interp(x, np.arange(128), np.convolve(s, np.ones(3) / 3, "same")) for s in slices])
    m = word_mask("Hörbild", None, W - 60, -0.03)
    frames = []
    for i in range(0, 180, 5):
        big = Image.new("RGB", (W, H), BONE)
        big.paste(INK, (30, 40), m)
        d = ImageDraw.Draw(big)
        for r in range(rows):
            z = r / (rows - 1)                       # 0 far, 1 near
            y0 = 340 + z ** 1.35 * 490
            half = (0.52 + 0.2 * z) * W
            px = W / 2 + np.linspace(-half, half, len(x))
            py = y0 - ridge[(i + rows - r) % 180] * (60 + 170 * z)
            pts = list(zip(px, py))
            d.polygon(pts + [(px[-1], H + 5), (px[0], H + 5)], fill=INK)
            shade = 0.25 + 0.75 * z
            d.line(pts, fill=tuple(int(a + (b - a) * shade) for a, b in zip(INK, BONE)), width=2 + int(z * 2))
        frames.append(big)
    save("hoerbild", frames, 110, 45, still=12)


def segue():
    """Two songs, two transitions: highs, mids and bass hand over one after another, along the real volume curves."""
    H, bw = 840, 8
    with open(os.path.join(SRC, "segue.json")) as fh:
        cols = json.load(fh)
    strip = Image.new("1", (len(cols) * bw, H))          # 0 = ink, 1 = bone
    d = ImageDraw.Draw(strip)
    for i, rows in enumerate(cols):
        x = i * bw
        for b, y, h in ((2, 0, 230), (1, 230, 270), (0, 500, 340)):
            old, ga, va, gb, vb = rows[b]
            share = gb ** 2 / (ga ** 2 + gb ** 2) if ga ** 2 + gb ** 2 > 0.002 else float(ga < gb)
            cut = round(h * (1 - share))
            d.rectangle((x, y, x + bw - 1, y + h), fill=old)
            if h - cut > 0:
                d.rectangle((x, y + cut, x + bw - 1, y + h), fill=1 - old)
            for room, top, v, tone in ((cut, y, va * min(1, ga), 1 - old), (h - cut, y + cut, vb * min(1, gb), old)):
                if room > 4:
                    q = max(2, room * 0.86 * v)
                    d.rectangle((x, top + (room - q) / 2, x + bw - 4, top + (room + q) / 2), fill=tone)
    tape = np.asarray(strip)
    word = np.zeros((H, W), bool)
    m = np.asarray(word_mask("Segue", None, W - 60, -0.03)) > 127
    word[(H - m.shape[0]) // 2:][:m.shape[0], 30:30 + m.shape[1]] = m
    frames = []
    for i in range(0, len(cols), 5):
        view = np.roll(tape, -i * bw, 1)[:, :W] ^ word      # the name is always the other song's tone
        rgb = np.where(view[..., None], np.array(BONE), np.array(INK)).astype(np.uint8)
        frames.append(Image.fromarray(rgb))
    save("segue", frames, 100, lossless=True, still=6)


def primsieb():
    """Saturn passes in front of the name; the letters show through the gaps in the rings."""
    H, drop = 900, 95
    m = word_mask("PrimSieb", None, W - 60, -0.03)
    pics = [Image.open(p).convert("RGB") for p in sorted(glob.glob(os.path.join(SRC, "s", "k*.png")))][5:]
    frames = []
    for src in pics + pics[-2:0:-1]:
        p = Image.new("RGB", (W, H))
        p.paste(ImageOps.flip(src.crop((0, 900 - drop, W, 900))), (0, 0))   # continue the starry sky upwards
        p.paste(src, (0, drop))
        lum = np.asarray(p).max(2).astype(float)
        parts, _ = ndimage.label(lum > 16)
        saturn = parts == np.bincount(parts.ravel())[1:].argmax() + 1   # planet and rings, no stars
        a = Image.fromarray((np.clip((lum - 14) * 9, 0, 255) * saturn).astype(np.uint8))
        im = p.copy()
        im.paste(BONE, (30, 40), m)
        im.paste(p, (0, 0), a)
        line(im, (W - 44, H - 40), "a universe to fly through", 66, BONE, "rs")
        frames.append(im)
    save("primsieb", frames, 120, 72, still=len(pics) - 1)


def invite():
    """The only place with the loud colour: the way in."""
    top, low = word_mask("your effect", None, W - 60, -0.03), word_mask("goes here", None, W - 60, -0.03)
    im = Image.new("RGB", (W, top.height + low.height + 50), ACID)
    im.paste(INK, (30, 30), top)
    im.paste(INK, (30, top.height + 20), low)
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, "invite.png"), optimize=True)


SCENES = {f.__name__: f for f in (name, loopscope, video_sense, hoerbild, segue, primsieb, invite)}

if __name__ == "__main__":
    SRC = sys.argv[1]
    for s in sys.argv[2:] or SCENES:
        SCENES[s]()
