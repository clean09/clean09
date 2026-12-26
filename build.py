"""Builds the pictures of the profile page: one long printed cloth, a piece of it per project.

    python build.py <material folder> [scene ...]

Material: <effect>_NN.jpg   frames recorded from loopscope
          s/kNN.png         Saturn, rendered by PrimSieb
          pm/NNN.jpg        frames of a Peppermoth film
          segue.json        two transitions planned by Segue for its demo songs
          mel.npy           loudness per pitch and moment of the Hörbild demo track
          motiv/            drawings by own code (flowers, thorns), lace from the Cleveland Museum of Art (work 115452, CC0), font Sorts Mill Goudy (OFL)
New project? Write one function that returns motifs over time and add it to SCENES.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy import ndimage

W = 1280
CLOTH, INK, VIOLET, PALE = (np.array(c, np.float32) for c in ((.862, .850, .870), (.07, .055, .11), (.228, .133, .66), (.70, .66, .86)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cloth")
SRC = "."


# ---------- cloth and ink ----------
def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(h, w, sy, sx, rng):
    """Soft random values, one every sy rows and sx columns."""
    g = rng.random((int(h / sy) + 4, int(w / sx) + 4)).astype(np.float32)
    y, x = np.arange(h) / sy + 1, np.arange(w) / sx + 1
    g = ndimage.map_coordinates(g, np.meshgrid(y, np.arange(g.shape[1]), indexing="ij"), order=1)
    return ndimage.map_coordinates(g, np.meshgrid(np.arange(h), x, indexing="ij"), order=1)


def clouds(h, w, s, rng):
    return sum(noise(h, w, s / 2 ** k, s / 2 ** k, rng) * .5 ** k for k in range(4)) / 1.875


class Cloth:
    """A piece of cloth with fixed weave, gaps and frayed edges. pull() makes one print on it."""

    def __init__(self, h, seed):
        r = self.rng = np.random.default_rng(seed)
        self.h = h
        self.rough = np.clip((clouds(h, W, 190, r) - .5) * 1.5 + .5, 0, 1)
        self.fine = noise(h, W, 1.7, 1.7, r) * .5 + r.random((h, W), np.float32) * .5
        self.dry = noise(h, W, 30, 2, r) * .5 + noise(h, W, 2, 30, r) * .5
        y, x = np.mgrid[0:h, 0:W].astype(np.float32)
        fold = np.sin(x / 150 + np.sin(y / 260 + 1) * .9 + clouds(h, W, 420, r) * 3) * .034
        weave = (noise(h, W, 16, 1.4, r) + noise(h, W, 1.4, 16, r) - 1) * .062
        self.base = CLOTH + fold[..., None] * np.array([.75, .7, .8]) + weave[..., None] + (r.random((h, W, 1)) - .5) * .02
        self.alpha = self._edge(h, W, r) * self._edge(h, W, r)[:, ::-1] * self._edge(W, h, r).T * self._edge(W, h, r).T[::-1]

    def _edge(self, h, w, r):
        """Left edge: the weave ends unevenly, single threads hang out further."""
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        end = 17 + (noise(h, 1, 90, 1, r) - .5) * 14 + (noise(h, 1, 9, 1, r) - .5) * 5
        weave = ss(-1, 1, x - end)
        bend = (noise(h, w, 60, 14, r) - .5) * 7 * np.clip(1 - x / 30, 0, 1)
        t = y + bend
        n = np.clip((t // 5).astype(int), 0, h // 5 + 1)
        reach = r.random(h // 5 + 2) ** 1.6 * 24 * ss(.25, .85, noise(h // 5 + 2, 1, 7, 1, r)[:, 0])
        thread = ss(0, .9, 1.5 - np.abs(t % 5 - 2.5)) * ss(-1, 1, x - end + reach[n])
        return np.maximum(weave, thread)

    def pull(self, motif, press, dark=0., text=None, text_dark=0.):
        """motif 0..1, press 0..1 how hard the ink is pushed in, dark 0..1 where the cloth is dyed."""
        g, f, d = self.rough, self.fine, self.dry
        motif = np.asarray(motif, np.float32)
        near = np.zeros_like(g) if text is None else np.clip(text[1] * 1.2, 0, 1)
        word = np.zeros_like(g) if text is None else text[0]
        calm = np.maximum(ss(.22, .8, near + (g - .5) * .8 * (near > .01) + (f - .5) * .4 * (near > .01)), ss(.1, .4, word))
        room = 1 - calm * (.8 + .17 * ss(.5, .9, near))
        hold = g * .72 + press * .92 - .30
        k1 = ss(0, .2, hold + (f - .5) * .62 + (d - .5) * .34) * ss(.28, .62, motif + (hold - .4) * .22) * room
        off = ndimage.shift(motif, (2, 3), order=0, mode="nearest")
        k2 = ss(.04, .26, hold - .10 + (f - .5) * .8) * ss(.45, .72, off) * room
        dye = ss(-.12, .12, np.asarray(dark, np.float32) * 1.4 - .2 - (f * .7 + g * .3))
        dye = dye + (text_dark - dye) * ss(.22, .62, near + (g - .5) * .5 * (near > .01) + (f - .5) * .4 * (near > .01))
        mix = lambda a, b, k: a + (b - a) * k[..., None]
        light = mix(self.base, VIOLET + (self.base - CLOTH), k1 * .92)
        light = mix(light, INK, k2 * .9 * ss(.35, .8, press + g * .45))
        night = mix(self.base, INK + (self.base - CLOTH) * .5, .93 - .3 * ss(.64, .84, f))
        night = mix(night, self.base * .6 + PALE * .4, ss(.3, .6, motif) * ss(-.05, .3, hold + (f - .5) * .7) * room)
        im = mix(light, night, dye)
        ty = ss(.3, .62, word) * (1 - .25 * ss(.62, .82, f * .6 + d * .5)) * .97
        im = mix(im, self.base if text_dark > .5 else INK, ty)
        return Image.fromarray((np.clip(np.dstack([im, self.alpha]), 0, 1) * 255).astype(np.uint8), "RGBA")


def words(h, lines, size, x, y, step=1.0, lead=1.02):
    """Quiet book type. Returns the letters and a soft clearing around them. x, y: start of the first baseline."""
    f = ImageFont.truetype(os.path.join(SRC, "motiv", "SortsMillGoudy-Italic.ttf"), size)
    a, b = Image.new("L", (W, h)), Image.new("L", (W, h))
    for k, s in enumerate(lines):
        p = (x + k * step * size, y + k * lead * size)
        ImageDraw.Draw(a).text(p, s, font=f, fill=255, anchor="ls")
        ImageDraw.Draw(b).text(p, s, font=f, fill=255, anchor="ls", stroke_width=round(size * .2))
    b = b.filter(ImageFilter.GaussianBlur(size * .24))
    grow = np.clip(np.asarray(b, np.float32) / 255 * 1.5, 0, 1)
    return np.asarray(a, np.float32) / 255, grow


def lay(h, *parts):
    """Drawings on black: (name, centre x, centre y, height, degrees, mirrored, strength)."""
    im = Image.new("RGB", (W, h))
    for n, cx, cy, size, turn, flip, much in parts:
        p = Image.open(os.path.join(SRC, "motiv", n + ".webp")).convert("RGBA")
        p = p.resize((round(p.width * size / p.height), round(size)), Image.LANCZOS)
        if n == "spitze17":      # a photographed strip: let its straight cuts run dry instead
            v, u = np.mgrid[0:p.height, 0:p.width] / np.array([p.height, p.width]).reshape(2, 1, 1)
            p.putalpha(Image.fromarray((np.asarray(p.getchannel("A")) * ss(0, .42, u) * ss(0, .42, 1 - u) * ss(0, .2, v) * ss(0, .06, 1 - v)).astype(np.uint8)))
        if flip:
            p = ImageOps.mirror(p)
        p = p.rotate(-turn, Image.BICUBIC, expand=True)
        p.putalpha(p.getchannel("A").point(lambda v: int(v * much)))
        im.paste(p, (round(cx - p.width / 2), round(cy - p.height / 2)), p)
    return np.asarray(im.convert("L"), np.float32) / 255


def hits(h, n, i, marks, fade=5.):
    """Pressure from a list of strokes (frame, x, y, radius, force), each fading until the loop returns to it."""
    y, x = np.mgrid[0:h, 0:W].astype(np.float32)
    p = np.zeros((h, W), np.float32)
    for at, cx, cy, r, v in marks:
        p = np.maximum(p, v * np.exp(-((i - at) % n) / fade) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (r * r)))
    return p


def frame(path, h, shift=0, channel=None):
    p = ImageOps.fit(Image.open(os.path.join(SRC, path)).convert("RGB"), (W, h), Image.LANCZOS, centering=(.5, .5 + shift))
    a = np.asarray(p, np.float32) / 255
    return a.max(2) if channel is None else a[..., channel]


def save(name, frames, ms, still=0, quality=34):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    frames[still].convert("RGBA").quantize(128, dither=Image.Dither.NONE).save(path + ".png", optimize=True)
    if len(frames) > 1:
        # what hardly changes stays exactly as it was, that keeps the file small
        old = np.asarray(frames[0]).copy()
        for i in range(1, len(frames)):
            new = np.asarray(frames[i])
            gap = np.abs(new.astype(np.int16) - old).max(2).astype(np.float32)
            moved = ndimage.uniform_filter(gap, 5) > (16 if gap.mean() < 14 else 3)     # after a hard cut nothing may linger
            old = np.where(moved[..., None], new, old)
            frames[i] = Image.fromarray(old, "RGBA")
        frames[0].save(path + ".webp", save_all=True, append_images=frames[1:], duration=ms, loop=0, quality=quality,
                       alpha_quality=70, method=4, minimize_size=False)
        print(name, frames[0].size, len(frames), os.path.getsize(path + ".webp") // 1024, "KB")


# ---------- scenes ----------
def name():
    """The beginning of the cloth: lace, a flower, and strokes of ink on a slow waltz."""
    H, n = 620, 18
    c = Cloth(H, 3)
    m = lay(H, ("spitze17", 90, 150, 760, -14, 0, .8), ("stickerei_neu", 470, 560, 520, -24, 0, 1), ("gross_sehnen", 960, 330, 1180, 62, 0, 1), ("ya16", 1230, 610, 420, 20, 1, 1))
    t = words(H, ["clean09"], 150, 150, 300)
    marks = [(0, 960, 300, 420, 1), (3, 330, 520, 240, .8), (6, 1150, 480, 260, .8), (9, 700, 420, 420, .9), (12, 120, 160, 260, .9), (15, 1050, 160, 260, .8)]
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    frames = []
    for i in range(n):
        dark = .92 * np.exp(-((x - 1010) ** 2 / 330 ** 2 + (y - 210) ** 2 / 250 ** 2)) * (.72 + .28 * np.exp(-(i % n) / 7))
        frames.append(c.pull(m, .28 + hits(H, n, i, marks, 7) * .7, dark, t))
    save("name", frames, 150)


def loopscope():
    """Real effects, printed: every beat the stamp changes."""
    H = 640
    c, t = Cloth(H, 5), words(H, ["see what your", "computer hears"], 78, 110, 470)
    lace = lay(H, ("stickerei_neu", 1170, 60, 560, 150, 0, 1), ("ya19", 40, 420, 620, 14, 0, 1))
    frames = []
    for k, e in enumerate(["neon-rings", "tunnel", "horizon", "neon-rings", "star-swirl", "laser-grid"]):
        for i in range(4):
            pic = np.clip(frame(f"{e}_{i * 3:02d}.jpg", H, -.0) * 1.25 - .12, 0, 1)
            y, x = np.mgrid[0:H, 0:W].astype(np.float32)
            dark = ss(.2, .8, (x - 520) / 760 + .35) if k % 2 else 0
            frames.append(c.pull(np.maximum(pic, lace), np.full((H, W), .85 - i * .10, np.float32), dark, t))
    save("loopscope", frames, 150)


def video_sense():
    """Only specks in the weave. The word exists in time alone: its specks flicker, the others stay."""
    H, cell, n = 560, 8, 14
    c, rng = Cloth(H, 8), np.random.default_rng(9)
    word = words(H, ["video-sense"], 262, 66, 355)[0]
    inside = np.asarray(Image.fromarray((word * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7)).resize((W // cell, H // cell), Image.BOX)) > 90
    base = rng.random(inside.shape) < .46
    big = lambda a: np.kron(a, np.ones((cell, cell), np.float32))
    frames, stack = [], []
    for _ in range(n):
        s = np.where(inside, rng.random(inside.shape) < .46, base)
        stack.append(s)
        frames.append(c.pull(big(s), np.full((H, W), .8, np.float32)))
    save("video-sense", frames, 130, quality=50)
    # what the tool sees: how often each speck changes
    change = np.mean([a != b for a, b in zip(stack, stack[1:])], 0)
    save("video-sense", [c.pull(big(np.clip(change * 2.2, 0, 1)), np.full((H, W), .8, np.float32))], 0)


def hoerbild():
    """The demo song as folds in the cloth: time runs into the distance, pitch from left to right."""
    H, rows = 700, 30
    c, t = Cloth(H, 11), words(H, ["Hörbild"], 132, 150, 200)
    mel = np.load(os.path.join(SRC, "mel.npy")).astype(float)
    mel = np.clip((mel - np.percentile(mel, 25)) / (np.percentile(mel, 99.7) - np.percentile(mel, 25)), 0, 1.1) ** 1.6
    step = mel.shape[1] // 180
    s = np.stack([mel[:, i * step:(i + 1) * step].mean(1) for i in range(180)])
    s = (s + np.roll(s, 1, 0) + np.roll(s, -1, 0)) / 3
    x = np.linspace(2, 60, 260)
    ridge = np.stack([np.interp(x, np.arange(128), np.convolve(q, np.ones(3) / 3, "same")) for q in s])
    ridge = ndimage.gaussian_filter1d(ridge, 3.2, axis=1)
    plant = lay(H, ("za05", 1100, 330, 900, 9, 0, 1))
    frames = []
    for i in range(0, 180, 9):
        im = Image.fromarray((plant * 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for r in range(rows):
            z = r / (rows - 1)
            half = (.55 + .2 * z) * W
            px = W / 2 + np.linspace(-half, half, len(x))
            pts = list(zip(px, 285 + z ** 1.35 * 440 - ridge[(i + rows - r) % 180] * (55 + 150 * z)))
            d.polygon(pts + [(px[-1], H + 5), (px[0], H + 5)], fill=0)
            d.line(pts, fill=255, width=2 + int(z * 3))
        y = np.mgrid[0:H, 0:W][0]
        frames.append(c.pull(np.asarray(im, np.float32) / 255, (.35 + .5 * y / H).astype(np.float32), 0, t))
    save("hoerbild", frames, 170, still=3)


def primsieb():
    """Saturn as an engraving on dyed cloth."""
    H = 700
    c, t = Cloth(H, 14), words(H, ["PrimSieb"], 112, 850, 618)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    thorns = lay(H, ("zb01", 120, 600, 620, 28, 0, 1), ("ya16", 1210, 60, 420, 200, 1, 1))
    lines = np.abs(((y + x * .22) / 7.) % 1 - .5) * 2          # engraved hatching, thicker where it is lighter
    ks = list(range(5, 16, 2))
    frames = []
    for k in ks + ks[-2:0:-1]:
        lum = frame(f"s/k{k:02d}.png", H + 60, 0)[:H]
        parts, _ = ndimage.label(lum > .065)
        saturn = parts == np.bincount(parts.ravel())[1:].argmax() + 1
        lit = np.clip(lum * 1.12, 0, 1) ** 1.25
        stars = np.clip(ndimage.maximum_filter(lum * ~saturn, 3) * 3 - .5, 0, 1)
        eng = ss(-.12, .12, lit - lines) * ndimage.binary_dilation(saturn, iterations=1)
        m = np.where(saturn, eng, np.maximum(stars, thorns))
        frames.append(c.pull(m, np.full((H, W), .75, np.float32), 1., t, 1.))
    save("primsieb", frames, 260, still=len(ks) - 1)


def segue():
    """Two songs, two cloths: highs, mids and bass hand over one after another, along the real volume curves."""
    H, bw = 640, 8
    with open(os.path.join(SRC, "segue.json")) as fh:
        cols = json.load(fh)
    tone, bars = Image.new("L", (len(cols) * bw, H)), Image.new("L", (len(cols) * bw, H))
    dt, db = ImageDraw.Draw(tone), ImageDraw.Draw(bars)
    for i, rows in enumerate(cols):
        a = i * bw
        for b, top, h in ((2, 0, 180), (1, 180, 205), (0, 385, 255)):
            old, ga, va, gb, vb = rows[b]
            share = gb ** 2 / (ga ** 2 + gb ** 2) if ga ** 2 + gb ** 2 > .002 else float(ga < gb)
            cut = round(h * (1 - share))
            dt.rectangle((a, top, a + bw - 1, top + h), fill=255 * (1 - old))
            if h - cut > 0:
                dt.rectangle((a, top + cut, a + bw - 1, top + h), fill=255 * old)
            for room, y0, v in ((cut, top, va * min(1, ga)), (h - cut, top + cut, vb * min(1, gb))):
                if room > 4:
                    q = max(2, room * .84 * v)
                    db.rectangle((a, y0 + (room - q) / 2, a + bw - 5, y0 + (room + q) / 2), fill=255)
    tone, bars = (np.asarray(z, np.float32) / 255 for z in (tone, bars))
    c, t = Cloth(H, 17), words(H, ["Segue"], 170, 440, 338)
    frames = []
    for i in range(0, len(cols), 14):
        a, b = (np.roll(z, -i * bw, 1)[:, :W] for z in (tone, bars))
        a = ndimage.gaussian_filter(a, 5)
        night = float(a[190:380, 420:860].mean() > .5)      # the name stands on whichever song fills the middle
        frames.append(c.pull(b, np.full((H, W), .72, np.float32), a, t, night))
    save("segue", frames, 210, still=4)


def peppermoth():
    """Shapes from its film, cut on the beat. Picked by hand: frame, dyed cloth or not, how long it stays."""
    H = 640
    c, t = Cloth(H, 21), words(H, ["Peppermoth"], 116, 84, 560)
    lace = lay(H, ("ya16", 60, 60, 460, 150, 0, 1))
    frames, ms = [], []
    for k, dark, stay in ((20, 0, 170), (21, 0, 170), (22, 0, 420), (57, 1, 560), (109, 1, 760), (91, 0, 170), (92, 0, 170), (93, 0, 420), (58, 0, 560)):
        pic = np.roll(frame(f"pm/{k:03d}.jpg", H, channel=0), 190, 1)
        pic[:, :190] = 0
        if 91 <= k <= 93:
            pic = np.clip(pic * 1.7, 0, 1)
        frames.append(c.pull(np.maximum(pic, lace), np.full((H, W), .75, np.float32), float(dark), t, float(dark)))
        ms.append(stay)
    save("peppermoth", frames, ms, still=2)


def invite():
    """The end of the cloth: a bare spot, left free for someone else."""
    H = 460
    c, t = Cloth(H, 25), words(H, ["your effect", "goes here"], 104, 360, 215)
    m = lay(H, ("gross_schleier", 80, 330, 640, 12, 0, 1), ("mohn_neu", 1130, 280, 620, 14, 0, 1))
    save("invite", [c.pull(m, np.full((H, W), .55, np.float32), 0, t)], 0)


def avatar():
    """The profile picture: one flower, half on light and half on dyed cloth. Must still read at 20 pixels."""
    global W
    keep, W = W, 1000
    c = Cloth(W, 32)
    c.alpha[:] = 1
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    dark = ss(-60, 150, (x - 560) * .8 + (y - 520) * .5)
    m = lay(W, ("stickerei_neu", 640, 590, 1330, -20, 0, 1))
    c.pull(m, np.full((W, W), .9, np.float32), dark).convert("RGB").resize((640, 640), Image.LANCZOS).save(os.path.join(os.path.dirname(OUT), "profilbild.png"), optimize=True)     # GitHub takes 1 MB at most
    W = keep


SCENES = {f.__name__: f for f in (name, loopscope, video_sense, hoerbild, primsieb, segue, peppermoth, invite, avatar)}

if __name__ == "__main__":
    SRC = sys.argv[1]
    for s in sys.argv[2:] or SCENES:
        SCENES[s]()
