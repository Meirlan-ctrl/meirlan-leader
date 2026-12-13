"""Видеосабақ монтажы (көлденең 1920×1080): қараңғы әйнек карточкалар + лайм акцент, PiP режимі, бегущая строка.
Қолдану (репозиторий түбінен):
  python .claude/skills/videosabaq/lesson.py prep   <видео> <аты>        → .work/<аты>/asr.txt, subs.json
  python .claude/skills/videosabaq/lesson.py stills <аты> t1 t2 ...     → Раскадровка/<аты>/
  python .claude/skills/videosabaq/lesson.py render <аты>               → Дайын/<аты>_v1.mp4 (немесе lesson.json "out")
Жоспар: .work/<аты>/lesson.json = {"video": "Бастапқы/x.mp4", "out": "Дайын/x_v1.mp4", "events": [...]}
Автор: @meirlan.leader"""
import sys, os, json, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
V = None; LD = None          # main() орнатады
W, H = 1920, 1080
FPS = 30
FD = os.path.join(ROOT, 'fonts') + '/'
F_REG = FD + 'InterDisplay-Regular.otf'
F_MED = FD + 'InterDisplay-Medium.otf'
F_SEMI = FD + 'InterDisplay-SemiBold.otf'
F_BOLD = FD + 'InterDisplay-Bold.otf'

LIME = (228, 245, 59)
WHITE = (246, 246, 244)
GREY = (150, 150, 152)
CARD = (22, 22, 24)
INK = (14, 14, 14)

_fc = {}
def font(p, s):
    if (p, s) not in _fc: _fc[(p, s)] = ImageFont.truetype(p, s)
    return _fc[(p, s)]

def ease(x):
    x = min(1, max(0, x)); return 1 - (1 - x) ** 3          # ease-out cubic
def ease_io(x):
    x = min(1, max(0, x)); return 0.5 - 0.5 * math.cos(math.pi * x)

# ------------------------------------------------------------ drawing primitives (PIL RGBA)
def card_img(w, h, r=26, alpha=228, border=30, shadow=True):
    pad = 40
    im = Image.new('RGBA', (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    if shadow:
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 10, pad + w, pad + h + 10], r, fill=(0, 0, 0, 150))
        im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(18)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([pad, pad, pad + w, pad + h], r, fill=CARD + (alpha,))
    # subtle top highlight (glass)
    hl = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(hl).rounded_rectangle([pad, pad, pad + w, pad + h], r, fill=(255, 255, 255, 10))
    g = Image.linear_gradient('L').resize(im.size).point(lambda v: 255 - v)
    hl.putalpha(Image.fromarray((np.asarray(hl.split()[3]).astype(np.float32) * np.asarray(g) / 255).astype(np.uint8)))
    im.alpha_composite(hl)
    d.rounded_rectangle([pad, pad, pad + w, pad + h], r, outline=(255, 255, 255, border), width=2)
    return im, pad

def pill_img(text, size=24, fg=INK, bg=LIME, padx=18, pady=9, fp=F_SEMI):
    f = font(fp, size); tw = f.getlength(text); asc, desc = f.getmetrics()
    w = int(tw + 2 * padx); h = int(asc + desc * 0.4 + 2 * pady)
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], h // 2 if h < 60 else 16, fill=bg + (255,) if len(bg) == 3 else bg)
    d.text((padx, pady - 1), text, font=f, fill=fg + (255,))
    return im

def ghost_pill(text, size=22):
    return pill_img(text, size, fg=(205, 205, 205), bg=(40, 40, 44, 235), padx=18, pady=8, fp=F_MED)

def text_img(text, fp, size, color, maxw=None, lh=1.18):
    f = font(fp, size)
    lines = [text] if maxw is None else wrap(text, f, maxw)
    asc, desc = f.getmetrics(); step = int(size * lh)
    w = int(max(f.getlength(l) for l in lines)) + 8; h = step * (len(lines) - 1) + asc + desc + 4
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines): d.text((0, i * step), l, font=f, fill=color + (255,))
    return im

def wrap(text, f, maxw):
    out = []; cur = ''
    for wd in text.split():
        t = (cur + ' ' + wd).strip()
        if f.getlength(t) <= maxw or not cur: cur = t
        else: out.append(cur); cur = wd
    out.append(cur); return out

def star_img(size=26, color=LIME):
    s = size * 4; im = Image.new('RGBA', (s, s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = s / 2; r = s / 2 - 2; k = r * 0.16
    pts = [(c, c - r), (c + k, c - k), (c + r, c), (c + k, c + k), (c, c + r), (c - k, c + k), (c - r, c), (c - k, c - k)]
    d.polygon(pts, fill=color + (255,))
    return im.resize((size, size), Image.LANCZOS)

STAR = {s: star_img(s) for s in (16, 24, 34)}

def person_img(col, size=24):
    s = size * 4; im = Image.new('RGBA', (s, s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse([s * 0.33, s * 0.04, s * 0.67, s * 0.38], fill=col + (255,))
    d.rounded_rectangle([s * 0.18, s * 0.44, s * 0.82, s * 0.98], int(s * 0.22), fill=col + (255,))
    return im.resize((size, size), Image.LANCZOS)
PON = person_img(WHITE); POFF = person_img((66, 66, 70))

# ------------------------------------------------------------ compositing onto float frame
def comp(base, im, x, y, op=1.0, scale=1.0):
    if op <= 0.004: return
    if scale != 1.0:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
    a = np.asarray(im).astype(np.float32) / 255
    h, w = a.shape[:2]; x = int(round(x)); y = int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = a[Y0 - y:Y1 - y, X0 - x:X1 - x]; al = s[..., 3:4] * op
    base[Y0:Y1, X0:X1] = base[Y0:Y1, X0:X1] * (1 - al) + s[..., :3] * al

def anim(t, s, e, din=0.45, dout=0.35):
    """returns (opacity, progress_in) for an element living in [s, e]"""
    if t < s or t >= e: return 0.0, 0.0
    pi = ease((t - s) / din); po = 1 - ease((t - (e - dout)) / dout)
    return pi * po, pi

def sparkles(base, t, pts, t0):
    for i, (x, y, sz) in enumerate(pts):
        ph = t * 2.2 + i * 1.7
        op = (0.55 + 0.45 * math.sin(ph)) * ease((t - t0 - 0.15 * i) / 0.4)
        sc = 0.8 + 0.25 * math.sin(ph + 1)
        im = STAR[sz]
        comp(base, im, x - im.width * sc / 2, y - im.height * sc / 2, op, sc)

# ------------------------------------------------------------ 1. lesson plate (on video)
class Plate:
    def __init__(self, name, course, label, topic, x=64, y=64):
        self.x, self.y = x, y
        self.name = text_img(name, F_BOLD, 40, WHITE)
        self.kurs = text_img('КУРС', F_MED, 17, GREY)
        self.course = pill_img(course, 23)
        self.label = pill_img(label, 22)
        self.topic = text_img(topic, F_SEMI, 32, WHITE, maxw=420)
        w = max(self.name.width, self.course.width, self.label.width + 16 + self.topic.width) + 64
        h = 32 + self.name.height + 22 + 2 + 22 + self.kurs.height + 12 + self.course.height + 18 + max(self.label.height, self.topic.height) + 30
        self.card, self.pad = card_img(w, h, alpha=215)
        self.w, self.h = w, h
    def draw(self, base, t, s, e):
        op, p = anim(t, s, e, 0.5, 0.45)
        if op <= 0: return
        x, y = self.x, self.y + (1 - p) * 14
        comp(base, self.card, x - self.pad, y - self.pad, op)
        cy = y + 30; items = []
        items.append((self.name, 32, cy)); cy += self.name.height + 22
        line_y = cy; cy += 24
        items.append((self.kurs, 32, cy)); cy += self.kurs.height + 12
        items.append((self.course, 30, cy)); cy += self.course.height + 18
        row_y = cy
        for k, (im, dx, yy) in enumerate(items):
            o2, p2 = anim(t, s + 0.18 + 0.14 * k, e, 0.4, 0.45)
            comp(base, im, x + dx, yy + (1 - p2) * 10, o2 * op / max(op, 1e-3) * op if False else min(op, o2))
        # divider
        o3, _ = anim(t, s + 0.3, e, 0.5, 0.45)
        L = (self.w - 64) * ease((t - s - 0.3) / 0.6)
        base[int(line_y):int(line_y) + 1, int(x + 32):int(x + 32 + L)] = base[int(line_y):int(line_y) + 1, int(x + 32):int(x + 32 + L)] * (1 - 0.14 * o3) + 0.14 * o3
        o4, p4 = anim(t, s + 0.78, e, 0.45, 0.45)
        comp(base, self.label, x + 30, row_y + (1 - p4) * 10 + max(0, (self.topic.height - self.label.height) // 2 - 4) * 0, min(op, o4))
        comp(base, self.topic, x + 30 + self.label.width + 16, row_y - 4 + (1 - p4) * 10, min(op, o4))
        sparkles(base, t, [(x + 30 + self.course.width + 14, row_y - 30, 16), (x + self.w - 18, y + 8, 24)], s + 0.8)

# ------------------------------------------------------------ 2. PiP mode
PIP = (56, 742, 448, 252)   # x, y, w, h
_bg = None
def dark_bg():
    global _bg
    if _bg is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx - W * 0.55) / W) ** 2 + ((yy - H * 0.42) / H) ** 2)
        v = 0.085 - 0.06 * np.clip(d / 0.75, 0, 1)
        _bg = np.repeat(v[..., None], 3, axis=2).astype(np.float32)
        _bg[..., 0] *= 1.0; _bg[..., 2] *= 1.04
    return _bg

_round = {}
def round_mask(w, h, r):
    k = (w, h, r)
    if k not in _round:
        m = Image.new('L', (w * 2, h * 2), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, w * 2 - 1, h * 2 - 1], r * 2, fill=255)
        _round[k] = np.asarray(m.resize((w, h), Image.LANCZOS)).astype(np.float32)[..., None] / 255
    return _round[k]

def pip_frame(src, t, s, e, din=0.65, dout=0.6):
    """returns float frame with video shrunk into PiP (animated) on dark bg, and mode amount k (0..1)"""
    if t < s + din: k = ease_io((t - s) / din)
    elif t > e - dout: k = 1 - ease_io((t - (e - dout)) / dout)
    else: k = 1.0
    x = PIP[0] * k; y = PIP[1] * k; w = W + (PIP[2] - W) * k; h = H + (PIP[3] - H) * k
    base = dark_bg().copy()
    wi, hi = max(2, int(round(w))), max(2, int(round(h)))
    v = cv2.resize(src, (wi, hi), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    r = int(4 + 18 * k)
    m = round_mask(wi, hi, r)
    xi, yi = int(round(x)), int(round(y))
    X1, Y1 = min(W, xi + wi), min(H, yi + hi)
    v = v[:Y1 - yi, :X1 - xi]; m = m[:Y1 - yi, :X1 - xi]
    # shadow + border when small
    if k > 0.05:
        sh = np.zeros((H // 4, W // 4), np.float32); sh[(yi + 12) // 4:(Y1 + 12) // 4, xi // 4:X1 // 4] = 0.55 * k
        sh = cv2.resize(cv2.GaussianBlur(sh, (0, 0), 4), (W, H))[..., None]; base = base * (1 - sh)
    base[yi:Y1, xi:X1] = base[yi:Y1, xi:X1] * (1 - m) + v * m
    if k > 0.05:
        b = Image.new('RGBA', (wi + 4, hi + 4), (0, 0, 0, 0))
        ImageDraw.Draw(b).rounded_rectangle([1, 1, wi + 2, hi + 2], r + 1, outline=(255, 255, 255, int(60 * k)), width=2)
        comp(base, b, xi - 2, yi - 2, 1.0)
    return base, k

# ------------------------------------------------------------ 3. content cards for PiP mode
class TopicCard:
    """lime pill label + big title + optional chips appearing one by one"""
    def __init__(self, label, title, chips=(), sub=None, chips_at=None):
        self.chips_at = chips_at
        self.label = pill_img(label, 24)
        self.title = text_img(title, F_BOLD, 76, WHITE, maxw=1100)
        self.sub = text_img(sub, F_REG, 30, GREY, maxw=1000) if sub else None
        self.chips = [chip_img(c) for c in chips]
        cw = sum(c.width for c in self.chips) + 22 * max(0, len(self.chips) - 1)
        self.w = max(self.title.width, self.label.width, self.sub.width if self.sub else 0, cw) + 120
        self.h = 56 + self.label.height + 26 + self.title.height + (18 + self.sub.height if self.sub else 0) + 56
        self.card, self.pad = card_img(self.w, self.h)
    def draw(self, base, t, s, e):
        op, p = anim(t, s, e, 0.55, 0.4)
        if op <= 0: return
        cx = 560 + (W - 560 - 80) / 2
        x = cx - self.w / 2; y = 450 - self.h / 2 + (1 - p) * 24
        sc = 0.96 + 0.04 * p
        comp(base, self.card, x - self.pad, y - self.pad, op)
        cy = y + 56
        o, pp = anim(t, s + 0.2, e, 0.45, 0.4); comp(base, self.label, x + 60, cy + (1 - pp) * 12, min(op, o)); cy += self.label.height + 26
        o, pp = anim(t, s + 0.32, e, 0.5, 0.4); comp(base, self.title, x + 60, cy + (1 - pp) * 14, min(op, o)); cy += self.title.height
        if self.sub:
            cy += 18; o, pp = anim(t, s + 0.45, e, 0.5, 0.4); comp(base, self.sub, x + 60, cy + (1 - pp) * 12, min(op, o))
        # chips below the card
        if self.chips:
            tw = sum(c.width for c in self.chips) + 22 * (len(self.chips) - 1)
            xx = cx - tw / 2; yy = y + self.h + 46
            for i, c in enumerate(self.chips):
                o, pp = anim(t, (self.chips_at if self.chips_at else s + 0.9) + 0.35 * i, e, 0.45, 0.4)
                comp(base, c, xx, yy + (1 - pp) * 16, min(op, o)); xx += c.width + 22
        sparkles(base, t, [(x + self.w + 10, y - 6, 34), (x + self.w + 50, y + 34, 16), (x - 16, y + self.h + 8, 16)], s + 0.5)

def chip_img(text):
    f = font(F_SEMI, 28); tw = f.getlength(text)
    w = int(tw + 56); h = 74
    im, pad = card_img(w, h, r=18, alpha=235)
    d = ImageDraw.Draw(im)
    d.ellipse([pad + 22, pad + h / 2 - 5, pad + 32, pad + h / 2 + 5], fill=LIME + (255,))
    d.text((pad + 44, pad + h / 2 - 18), text, font=f, fill=WHITE + (255,))
    im = im.crop((pad - 20, pad - 20, pad + w + 20 + 12, pad + h + 30))
    return im

class Counter:
    def __init__(self, value, suffix, caption, dots=60, side=None, label=None):
        self.value, self.suffix, self.caption, self.dots = value, suffix, caption, dots
        self.cap = text_img(caption, F_MED, 28, (200, 200, 200), maxw=560)
        self.label = pill_img(label, 22) if label else None
        self.w, self.h = 640, (168 + self.cap.height + 22 + math.ceil(dots / 15) * 34 + 30 if dots else 156 + self.cap.height + 50) + (self.label.height + 16 if self.label else 0)
        self.card, self.pad = card_img(self.w, self.h)
        self.side = None
        if side:
            a = text_img(side[0], F_BOLD, 40, WHITE); b = text_img(side[1], F_MED, 20, GREY, maxw=220)
            sw, shh = max(a.width, b.width) + 48, a.height + b.height + 46
            cimg, cp = card_img(sw, shh, r=20)
            cimg.alpha_composite(a, (cp + 24, cp + 18)); cimg.alpha_composite(b, (cp + 24, cp + 22 + a.height))
            self.side = (cimg, cp, sw)
    def draw(self, base, t, s, e):
        op, p = anim(t, s, e, 0.55, 0.4)
        if op <= 0: return
        x = 560 + (W - 560 - 80) / 2 - self.w / 2; y = 450 - self.h / 2 + (1 - p) * 24
        comp(base, self.card, x - self.pad, y - self.pad, op)
        oy = 0
        if self.label:
            comp(base, self.label, x + 52, y + 40, op); oy = self.label.height + 16; y = y + oy
        prog = ease_io((t - s - 0.35) / 2.0)
        val = int(round(self.value * prog))
        num = f'{val:,}'.replace(',', ' ') + (self.suffix if (prog >= 1 or self.suffix != '+') else '')
        comp(base, text_img(num, F_BOLD, 96, WHITE), x + 50, y + 34, op)
        comp(base, self.cap, x + 52, y + 156, op)
        # dot grid filling
        if not self.dots: pass
        cols = 15; n_on = int(round(self.dots * self.fill * prog)) if hasattr(self, 'fill') else int(round(self.dots * prog))
        gx, gy = x + 56, y + 168 + self.cap.height + 22
        for i in range(self.dots):
            r_, c_ = divmod(i, cols); on = i < n_on
            comp(base, PON if on else POFF, gx + c_ * 36, gy + r_ * 34, op)
        if self.side and t > s + 2.6:
            cimg, cp, sw = self.side
            o, pp = anim(t, s + 2.6, e, 0.45, 0.4)
            comp(base, cimg, x + self.w + 30 - cp + (1 - pp) * -20, y - oy - cp + 10, min(op, o))
        y -= oy
        sparkles(base, t, [(x + self.w - 30, y - 12, 34), (x - 14, y + self.h + 10, 16), (x + self.w + 170, y - 30, 24)], s + 0.5)

class ListCard:
    """pill label + title + numbered rows appearing (optionally at given times)"""
    def __init__(self, label, title, rows, ats=None):
        self.label = pill_img(label, 24)
        self.title = text_img(title, F_BOLD, 56, WHITE, maxw=900)
        self.rows = []
        for i, r in enumerate(rows):
            num = r[0] if isinstance(r, (list, tuple)) else str(i + 1)
            txt = r[1] if isinstance(r, (list, tuple)) else r
            sub = r[2] if isinstance(r, (list, tuple)) and len(r) > 2 else None
            self.rows.append((num_badge(num), text_img(txt, F_SEMI, 36, WHITE, maxw=760), text_img(sub, F_REG, 24, GREY, maxw=760) if sub else None))
        self.ats = ats
        rh = [max(44, t.height + (s.height + 4 if s else 0)) for _, t, s in self.rows]
        self.rh = rh
        self.w = max(self.title.width, max(64 + t.width for _, t, _ in self.rows), max(64 + (s.width if s else 0) for _, _, s in self.rows)) + 120
        self.h = 52 + self.label.height + 22 + self.title.height + 30 + sum(rh) + 22 * (len(rh) - 1) + 52
        self.card, self.pad = card_img(self.w, self.h)
    def draw(self, base, t, s, e):
        op, p = anim(t, s, e, 0.55, 0.4)
        if op <= 0: return
        cx = 560 + (W - 560 - 80) / 2
        x = cx - self.w / 2; y = max(40, 470 - self.h / 2) + (1 - p) * 24
        comp(base, self.card, x - self.pad, y - self.pad, op)
        cy = y + 52
        o, pp = anim(t, s + 0.2, e, 0.45, 0.4); comp(base, self.label, x + 60, cy + (1 - pp) * 12, min(op, o)); cy += self.label.height + 22
        o, pp = anim(t, s + 0.32, e, 0.5, 0.4); comp(base, self.title, x + 60, cy + (1 - pp) * 14, min(op, o)); cy += self.title.height + 30
        for i, (b, tx, sb) in enumerate(self.rows):
            st = (self.ats[i] if self.ats else s + 0.8 + 0.45 * i)
            o, pp = anim(t, st, e, 0.45, 0.4)
            comp(base, b, x + 60 + (1 - pp) * -14, cy - 2, min(op, o))
            comp(base, tx, x + 124 + (1 - pp) * -14, cy - 2, min(op, o))
            if sb: comp(base, sb, x + 124 + (1 - pp) * -14, cy + tx.height + 2, min(op, o) * 0.95)
            cy += self.rh[i] + 22
        sparkles(base, t, [(x + self.w + 10, y - 6, 34), (x + self.w + 50, y + 34, 16), (x - 16, y + self.h + 8, 16)], s + 0.5)

def num_badge(n):
    s = 46; im = Image.new('RGBA', (s * 2, s * 2), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, s * 2 - 1, s * 2 - 1], 26, fill=LIME + (255,))
    f = font(F_BOLD, 52); tw = f.getlength(n)
    d.text((s - tw / 2, s - 34), n, font=f, fill=INK + (255,))
    return im.resize((s, s), Image.LANCZOS)


# ------------------------------------------------------------ 3b. new card types (lesson 2)
def check_img(ok, s=40):
    k = 4; S = s * k; im = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    if ok:
        d.ellipse([0, 0, S - 1, S - 1], fill=LIME + (255,))
        d.line([(S * .28, S * .52), (S * .44, S * .68), (S * .74, S * .34)], fill=INK + (255,), width=int(S * .1), joint='curve')
    else:
        d.ellipse([0, 0, S - 1, S - 1], fill=(52, 52, 56, 255))
        d.line([(S * .34, S * .34), (S * .66, S * .66)], fill=(170, 170, 172, 255), width=int(S * .09))
        d.line([(S * .66, S * .34), (S * .34, S * .66)], fill=(170, 170, 172, 255), width=int(S * .09))
    return im.resize((s, s), Image.LANCZOS)
CK_ON = check_img(True); CK_OFF = check_img(False)

class QuoteCard:
    """big lime quote mark, words appear one by one, key words in lime"""
    def __init__(self, label, text, key=(), author=None):
        self.label = pill_img(label, 22)
        f = font(F_BOLD, 58); self.f = f
        words = text.split(); keys = set(k.lower() for k in key)
        lines = wrap(text, f, 1000)
        self.words = []  # (img, x, y)
        y = 0; step = int(58 * 1.22)
        for l in lines:
            x = 0
            for wd in l.split():
                col = LIME if wd.lower().strip('«»,.!?—:') in keys else WHITE
                im = text_img(wd, F_BOLD, 58, col); self.words.append((im, x, y)); x += f.getlength(wd + ' ')
            y += step
        self.tw = int(max(x + im.width for im, x, _ in self.words)); self.th = y
        self.author = text_img('— ' + author, F_MED, 26, GREY) if author else None
        self.q = text_img('“', F_BOLD, 200, LIME)
        self.w = max(self.tw, self.label.width) + 140
        self.h = 60 + self.label.height + 34 + self.th + (24 + self.author.height if self.author else 0) + 60
        self.card, self.pad = card_img(self.w, self.h)
    def draw(self, base, t, s, e):
        op, p = anim(t, s, e, 0.55, 0.4)
        if op <= 0: return
        cx = 560 + (W - 560 - 80) / 2
        x = cx - self.w / 2; y = 450 - self.h / 2 + (1 - p) * 24
        comp(base, self.card, x - self.pad, y - self.pad, op)
        o, pp = anim(t, s + 0.15, e, 0.5, 0.4)
        comp(base, self.q, x + self.w - 150, y - 70 + (1 - pp) * 20, min(op, o) * 0.9)
        cy = y + 60
        o, pp = anim(t, s + 0.2, e, 0.45, 0.4); comp(base, self.label, x + 70, cy + (1 - pp) * 12, min(op, o)); cy += self.label.height + 34
        for i, (im, wx, wy) in enumerate(self.words):
            o, pp = anim(t, s + 0.45 + 0.09 * i, e, 0.35, 0.4)
            comp(base, im, x + 70 + wx, cy + wy + (1 - pp) * 12, min(op, o))
        if self.author:
            o, pp = anim(t, s + 0.6 + 0.09 * len(self.words), e, 0.45, 0.4)
            comp(base, self.author, x + 70, cy + self.th + 24, min(op, o))
        sparkles(base, t, [(x - 14, y + self.h + 6, 24), (x + self.w + 30, y + self.h - 40, 16)], s + 0.5)

class CompareCard:
    """two columns: wrong (dim, crosses) vs right (lime border, checks); right side pops in later"""
    def __init__(self, label, left_title, left_rows, right_title, right_rows, right_at=None):
        self.label = pill_img(label, 24)
        self.lt = text_img(left_title, F_BOLD, 40, (175, 175, 178), maxw=480)
        self.rt = text_img(right_title, F_BOLD, 40, WHITE, maxw=480)
        self.lr = [text_img(r, F_MED, 28, (160, 160, 163), maxw=420) for r in left_rows]
        self.rr = [text_img(r, F_SEMI, 28, WHITE, maxw=420) for r in right_rows]
        self.right_at = right_at
        def colh(tt, rows): return 44 + tt.height + 26 + sum(r.height for r in rows) + 22 * (len(rows) - 1) + 44
        self.cw = 560; self.ch = max(colh(self.lt, self.lr), colh(self.rt, self.rr))
        self.lc, self.p1 = card_img(self.cw, self.ch, alpha=200, border=18)
        rc, p2 = card_img(self.cw, self.ch, alpha=235, border=0)
        ImageDraw.Draw(rc).rounded_rectangle([p2, p2, p2 + self.cw, p2 + self.ch], 26, outline=LIME + (230,), width=3)
        self.rc = rc
    def draw(self, base, t, s, e):
        op, p = anim(t, s, e, 0.55, 0.4)
        if op <= 0: return
        cx = 560 + (W - 560 - 80) / 2; gap = 40
        tot = self.cw * 2 + gap; x = cx - tot / 2
        y = 470 - (self.ch + self.label.height + 30) / 2
        o, pp = anim(t, s + 0.1, e, 0.45, 0.4); comp(base, self.label, x, y + (1 - pp) * 10, min(op, o))
        y += self.label.height + 30
        # left
        comp(base, self.lc, x - self.p1, y - self.p1 + (1 - p) * 24, op)
        cy = y + 44 + (1 - p) * 24
        comp(base, self.lt, x + 40, cy, op); cy += self.lt.height + 26
        for i, r in enumerate(self.lr):
            o, pp = anim(t, s + 0.6 + 0.35 * i, e, 0.4, 0.4)
            comp(base, CK_OFF, x + 40, cy + 2, min(op, o)); comp(base, r, x + 96 + (1 - pp) * -10, cy, min(op, o)); cy += r.height + 22
        # right
        ra = self.right_at or s + 1.2 + 0.35 * len(self.lr)
        o, pp = anim(t, ra, e, 0.5, 0.4); oo = min(op, o)
        if oo > 0:
            sc = 0.94 + 0.06 * ease((t - ra) / 0.5)
            rx = x + self.cw + gap
            comp(base, self.rc, rx - self.p1 + (1 - pp) * 30, y - self.p1, oo)
            cy = y + 44
            comp(base, self.rt, rx + 40 + (1 - pp) * 30, cy, oo); cy += self.rt.height + 26
            for i, r in enumerate(self.rr):
                o2, p2 = anim(t, ra + 0.4 + 0.35 * i, e, 0.4, 0.4)
                comp(base, CK_ON, rx + 40, cy + 2, min(oo, o2)); comp(base, r, rx + 96 + (1 - p2) * -10, cy, min(oo, o2)); cy += r.height + 22
            sparkles(base, t, [(rx + self.cw + 6, y - 8, 34), (rx + self.cw + 40, y + 30, 16)], ra + 0.3)

class TimelineCard:
    """horizontal steps connected by a lime line that draws itself"""
    def __init__(self, label, title, steps, ats=None):
        self.label = pill_img(label, 24)
        self.title = text_img(title, F_BOLD, 56, WHITE, maxw=1100)
        self.steps = [(text_img(a, F_SEMI, 30, WHITE, maxw=250), text_img(b, F_REG, 22, GREY, maxw=250) if b else None)
                      for a, b in [(x if isinstance(x, (list, tuple)) else (x, None)) for x in steps]]
        self.ats = ats
        self.sw = 280; n = len(self.steps)
        self.w = max(self.title.width + 120, self.sw * n + 120)
        sh = max(a.height + (b.height + 6 if b else 0) for a, b in self.steps)
        self.h = 52 + self.label.height + 22 + self.title.height + 50 + 46 + 24 + sh + 56
        self.card, self.pad = card_img(self.w, self.h)
    def draw(self, base, t, s, e):
        op, p = anim(t, s, e, 0.55, 0.4)
        if op <= 0: return
        cx = 560 + (W - 560 - 80) / 2
        x = cx - self.w / 2; y = 450 - self.h / 2 + (1 - p) * 24
        comp(base, self.card, x - self.pad, y - self.pad, op)
        cy = y + 52
        o, pp = anim(t, s + 0.2, e, 0.45, 0.4); comp(base, self.label, x + 60, cy + (1 - pp) * 12, min(op, o)); cy += self.label.height + 22
        o, pp = anim(t, s + 0.32, e, 0.5, 0.4); comp(base, self.title, x + 60, cy + (1 - pp) * 14, min(op, o)); cy += self.title.height + 50
        n = len(self.steps); x0 = x + 60 + 23
        ats = self.ats or [s + 0.9 + 0.6 * i for i in range(n)]
        # line
        for i in range(n - 1):
            a = ats[i] + 0.2; b = ats[i + 1]
            q = ease((t - a) / max(0.2, b - a))
            if q > 0:
                lx0 = int(x0 + self.sw * i + 26); lx1 = int(lx0 + (self.sw - 52) * q); ly = int(cy + 22)
                base[ly:ly + 3, lx0:lx1] = base[ly:ly + 3, lx0:lx1] * (1 - op) + np.array(LIME, np.float32) / 255 * op
        for i, (a, b) in enumerate(self.steps):
            o, pp = anim(t, ats[i], e, 0.4, 0.4); oo = min(op, o)
            sc = 0.6 + 0.4 * ease((t - ats[i]) / 0.35)
            nb = num_badge(str(i + 1))
            comp(base, nb, x0 + self.sw * i - nb.width * sc / 2, cy + 23 - nb.height * sc / 2, oo, sc)
            comp(base, a, x0 + self.sw * i - 23, cy + 70 + (1 - pp) * 10, oo)
            if b: comp(base, b, x0 + self.sw * i - 23, cy + 76 + a.height + (1 - pp) * 10, oo)
        sparkles(base, t, [(x + self.w + 10, y - 6, 34), (x + self.w + 50, y + 34, 16), (x - 16, y + self.h + 8, 16)], s + 0.5)

# ------------------------------------------------------------ 4. side card on video (no PiP)
class SideCard:
    def __init__(self, label, title, x=64, y=None, sub=None):
        self.label = pill_img(label, 22)
        self.title = text_img(title, F_BOLD, 46, WHITE, maxw=600)
        self.sub = text_img(sub, F_REG, 28, (200, 200, 200), maxw=600) if sub else None
        self.w = max(self.label.width, self.title.width, self.sub.width if self.sub else 0) + 64
        self.h = 30 + self.label.height + 16 + self.title.height + (10 + self.sub.height if self.sub else 0) + 30
        self.card, self.pad = card_img(self.w, self.h, alpha=220)
        self.x = x; self.y = y if y is not None else H - self.h - 110
    def draw(self, base, t, s, e):
        op, p = anim(t, s, e, 0.5, 0.4)
        if op <= 0: return
        x = self.x + (1 - p) * -24; y = self.y
        comp(base, self.card, x - self.pad, y - self.pad, op)
        o, pp = anim(t, s + 0.15, e, 0.4, 0.4); comp(base, self.label, x + 32, y + 30 + (1 - pp) * 8, min(op, o))
        o, pp = anim(t, s + 0.28, e, 0.45, 0.4); comp(base, self.title, x + 32, y + 30 + self.label.height + 16 + (1 - pp) * 10, min(op, o))
        if self.sub:
            o, pp = anim(t, s + 0.45, e, 0.45, 0.4); comp(base, self.sub, x + 32, y + 30 + self.label.height + 16 + self.title.height + 10 + (1 - pp) * 10, min(op, o))
        sparkles(base, t, [(x + self.w + 4, y - 4, 24), (x + self.w + 32, y + 24, 16)], s + 0.4)

# ------------------------------------------------------------ 5. ticker subtitles (lime strip)
TK_H = 56; TK_READ = 1380   # x where a phrase's first letter sits when it starts being spoken
class Ticker:
    def __init__(self, subs, dur):
        f = font(F_BOLD, 29); gap = f.getlength('   ')
        xs = []; x = W  # start off-screen right
        parts = []
        for st, en, tx in subs:
            xs.append(x); parts.append((x, tx)); x += f.getlength(tx) + gap * 1.6
        total = int(x + W)
        self.img = np.zeros((TK_H, total, 3), np.uint8); self.img[:] = LIME
        for (px, tx) in parts:
            im = Image.new('RGB', (int(f.getlength(tx)) + 6, TK_H), LIME)
            ImageDraw.Draw(im).text((0, 11), tx, font=f, fill=INK)
            x0 = int(px); self.img[:, x0:x0 + im.width] = np.asarray(im)
        # scroll curve: offset(t) so that phrase i's x reaches TK_READ at its start time
        ts = [0.0] + [a for a, _, _ in subs] + [dur]
        xx = [W - TK_READ] + [xi - TK_READ for xi in xs] + [x - TK_READ]
        n = int(dur * FPS) + 2; T = np.arange(n) / FPS
        off = np.interp(T, ts, xx)
        sg = 1.2 * FPS; k = np.arange(-int(3 * sg), int(3 * sg) + 1); g = np.exp(-k ** 2 / (2 * sg * sg)); g /= g.sum()
        off = np.convolve(np.pad(off, (len(k) // 2, len(k) // 2), mode='edge'), g, mode='valid')
        self.off = np.maximum.accumulate(off)  # never scroll backwards
        self.total = total
    def apply(self, frame_u8, i):
        o = int(np.clip(self.off[min(i, len(self.off) - 1)], 0, self.total - W))
        frame_u8[H - TK_H:H] = self.img[:, o:o + W]

# ------------------------------------------------------------ timeline
def build(ev):
    out = []
    for e in ev:
        k = e['type']
        if k == 'plate': obj = Plate(e['name'], e['course'], e['label'], e['topic'])
        elif k == 'topic': obj = TopicCard(e['label'], e['title'], e.get('chips', ()), e.get('sub'), e.get('chips_at'))
        elif k == 'counter':
            obj = Counter(e['value'], e.get('suffix', ''), e['caption'], e.get('dots', 0), e.get('side'), e.get('label'))
            if 'fill' in e: obj.fill = e['fill']
        elif k == 'side': obj = SideCard(e['label'], e['title'], sub=e.get('sub'))
        elif k == 'list': obj = ListCard(e['label'], e['title'], e['rows'], e.get('ats'))
        elif k == 'quote': obj = QuoteCard(e['label'], e['text'], e.get('key', ()), e.get('author'))
        elif k == 'compare': obj = CompareCard(e['label'], e['lt'], e['lr'], e['rt'], e['rr'], e.get('right_at'))
        elif k == 'timeline': obj = TimelineCard(e['label'], e['title'], e['steps'], e.get('ats'))
        else: continue
        out.append(dict(e, obj=obj))
    return out

def render_frame(src, t, events):
    """src uint8 RGB HxW. returns uint8 or None if untouched"""
    act = [e for e in events if e['s'] - 0.01 <= t < e['e'] + (0.7 if e.get('pip') else 0)]
    if not act: return None
    pipe = [e for e in act if e.get('pip')]
    if pipe:
        pe = pipe[0]
        base, k = pip_frame(src, t, pe['s'], pe['e'] + 0.6)
    else:
        base = src.astype(np.float32) / 255
    for e in act:
        if t < e['e']: e['obj'].draw(base, t, e['s'] + (0.35 if e.get('pip') else 0), e['e'])
    return np.clip(base * 255, 0, 255).astype(np.uint8)

SCALE = f'scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}'

def read_frame(t):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '%.3f' % t, '-i', V, '-frames:v', '1', '-vf', SCALE, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    return np.frombuffer(p.stdout[:W * H * 3], np.uint8).reshape(H, W, 3).copy()

def full_render(events, out, t_from=0.0, t_to=None):
    dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', V], capture_output=True, text=True).stdout)
    t_to = t_to or dur
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', str(t_from), '-i', V, '-t', str(t_to - t_from), '-vf', SCALE, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-r', str(FPS), '-'], stdout=subprocess.PIPE)
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-ss', str(t_from), '-t', str(t_to - t_from), '-i', V, '-ss', str(t_from), '-i', LD + '/sfx.wav',
                            '-filter_complex', '[2:a]aresample=44100[s];[1:a][s]amix=inputs=2:duration=first:normalize=0[a]', '-map', '0:v', '-map', '[a]',
                            '-c:v', 'libx264', '-preset', 'medium', '-crf', '23', '-maxrate', '4M', '-bufsize', '8M', '-pix_fmt', 'yuv420p',
                            '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', '-shortest', out], stdin=subprocess.PIPE)
    fs = W * H * 3; i = 0
    tk = Ticker(json.load(open(LD + '/subs.json')), dur)
    while True:
        b = dec.stdout.read(fs)
        if len(b) < fs: break
        t = t_from + i / FPS
        src = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        r = render_frame(src, t, events)
        if r is None: r = src.copy()
        tk.apply(r, int(round(t * FPS)))
        enc.stdin.write(r.tobytes())
        i += 1
        if i % 1800 == 0: print('min', round(t / 60, 1), flush=True)
    enc.stdin.close(); enc.wait(); print('done', i)

def duration(v):
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', v],
                                capture_output=True, text=True).stdout)

def prep(video, name):
    """сөйлеуді мәтінге айналдыру → subs.json (бегущая строка) + asr.txt (жоспар жазу үшін)"""
    import asr
    wd = os.path.join(ROOT, '.work', name); os.makedirs(wd, exist_ok=True)
    asr.transcribe(video, os.path.join(wd, 'asr.json'))
    segs = json.load(open(os.path.join(wd, 'asr.json'), encoding='utf-8'))['segments']
    json.dump(segs, open(os.path.join(wd, 'subs.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    lj = os.path.join(wd, 'lesson.json')
    if not os.path.exists(lj):
        json.dump({'video': video, 'out': f'Дайын/{name}_v1.mp4', 'events': []}, open(lj, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('ok:', wd)

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prep':
        prep(sys.argv[2], sys.argv[3]); sys.exit()
    name = sys.argv[2]; LD = os.path.join(ROOT, '.work', name)
    L = json.load(open(os.path.join(LD, 'lesson.json'), encoding='utf-8'))
    V = os.path.join(ROOT, L['video']); DUR = duration(V)
    ev = build(L['events'])
    if cmd == 'stills':
        TK = Ticker(json.load(open(LD + '/subs.json', encoding='utf-8')), DUR) if os.path.exists(LD + '/subs.json') else None
        od = os.path.join(ROOT, 'Раскадровка', name); os.makedirs(od, exist_ok=True); outs = []
        for ts in sys.argv[3:]:
            t = float(ts); src = read_frame(t); r = render_frame(src, t, ev)
            r = src.copy() if r is None else r
            if TK is not None: TK.apply(r, int(round(t * FPS)))
            p = f'{od}/кадр_{t:06.1f}.jpg'; Image.fromarray(r).save(p, quality=90); outs.append(p); print('ok', ts, flush=True)
        from common import sheet
        print('sheet:', sheet(outs, os.path.join(od, 'раскадровка.jpg'), cols=2, tw=640))
    elif cmd == 'render':
        import sfx; sfx.make(L['events'], DUR, LD + '/sfx.wav')
        out = os.path.join(ROOT, L.get('out', f'Дайын/{name}_v1.mp4')); os.makedirs(os.path.dirname(out), exist_ok=True)
        full_render(ev, out, float(sys.argv[3]) if len(sys.argv) > 3 else 0.0, float(sys.argv[4]) if len(sys.argv) > 4 else None)
