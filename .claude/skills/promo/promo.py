"""Жарнама Reels «Бұрын / Курстан кейін»: лайм фон, екі карточка (сол жақта — сұр шикі видео, оң жақта — монтаж).
Қолдану (репозиторий түбінен):
  python .claude/skills/promo/promo.py stills <plan.json> t1 t2 ...   → Раскадровка/<аты>/
  python .claude/skills/promo/promo.py render <plan.json>             → plan["out"]
Жоспар үлгісі: .claude/skills/promo/plan_example.json
Автор: @meirlan.leader"""
import sys, os, json, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
PLAN_PATH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'plan_example.json')
P = json.load(open(PLAN_PATH if os.path.isabs(PLAN_PATH) else os.path.join(ROOT, PLAN_PATH), encoding='utf-8'))
NAME = os.path.splitext(os.path.basename(P['out']))[0]
V = os.path.join(ROOT, P['video'])
W, H, FPS = 1080, 1920, 30
CW, CH = 720, 1280            # «кейін» кенебі (кейін карточкаға кішірейеді)
SK = os.path.join(ROOT, 'fonts') + '/'
IF = SK
LIME = (214, 240, 40); INK = (17, 17, 17); WHITE = (255, 255, 255)

_fc = {}
def font(name, size, var=None):
    k = (name, size, var)
    if k not in _fc:
        f = ImageFont.truetype(name, size)
        if var:
            try: f.set_variation_by_name(var)
            except Exception: pass
        _fc[k] = f
    return _fc[k]
OSW = lambda s: font(SK + 'Oswald.ttf', s, 'Bold')
CAV = lambda s: font(SK + 'Caveat.ttf', s, 'Bold')
SYM = lambda s: font('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if os.path.exists('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf') else IF + 'InterDisplay-Bold.otf', s)
SEMI = lambda s: font(IF + 'InterDisplay-SemiBold.otf', s)
BOLD = lambda s: font(IF + 'InterDisplay-Bold.otf', s)

def clamp(x): return max(0.0, min(1.0, x))
def ease(x): x = clamp(x); return 1 - (1 - x) ** 3
def back(x):
    x = clamp(x); c = 1.9; return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2
def ease_io(x): x = clamp(x); return 0.5 - 0.5 * math.cos(math.pi * x)

def comp(base, im, x, y, op=1.0):
    """alpha-composite RGBA PIL image onto float RGB array"""
    if op <= 0.003: return
    a = np.asarray(im).astype(np.float32) / 255
    h, w = a.shape[:2]; x = int(round(x)); y = int(round(y))
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(base.shape[1], x + w), min(base.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = a[Y0 - y:Y1 - y, X0 - x:X1 - x]; al = s[..., 3:4] * op
    base[Y0:Y1, X0:X1] = base[Y0:Y1, X0:X1] * (1 - al) + s[..., :3] * al

def comp_c(base, im, cx, cy, op=1.0, sc=1.0, rot=0.0):
    if op <= 0.003 or sc <= 0.01: return
    if rot: im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    if abs(sc - 1) > 0.01: im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.BILINEAR)
    comp(base, im, cx - im.width / 2, cy - im.height / 2, op)

def text_im(t, f, fill, shadow=True, pad=16):
    l, tp, r, b = f.getbbox(t)
    im = Image.new('RGBA', (r - l + 2 * pad, b - tp + 2 * pad), (0, 0, 0, 0))
    if shadow:
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((pad - l, pad - tp + 3), t, font=f, fill=(0, 0, 0, 120))
        im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(5)))
    ImageDraw.Draw(im).text((pad - l, pad - tp), t, font=f, fill=fill + (255,))
    return im

def boxed(t, size, fg=INK, bg=(255, 255, 255, 235), border=LIME, maxw=600):
    """big condensed word in a 'selected in editor' box with corner handles"""
    f = OSW(size); l, tp, r, b = f.getbbox(t)
    while r - l > maxw and size > 30:
        size -= 4; f = OSW(size); l, tp, r, b = f.getbbox(t)
    px, py = int(size * 0.16), int(size * 0.08)
    w, h = r - l + 2 * px, b - tp + 2 * py; m = 10
    im = Image.new('RGBA', (w + 2 * m, h + 2 * m), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rectangle([m, m, m + w, m + h], fill=bg)
    d.rectangle([m, m, m + w, m + h], outline=border + (255,), width=3)
    for (x, y) in [(m, m), (m + w, m), (m, m + h), (m + w, m + h)]:
        d.rectangle([x - 6, y - 6, x + 6, y + 6], fill=(255, 255, 255, 255), outline=border + (255,), width=2)
    d.text((m + px - l, m + py - tp), t, font=f, fill=fg + (255,))
    return im

def pill(t, f, fg, bg, padx=18, pady=10, r=None):
    l, tp, rr, b = f.getbbox(t)
    w, h = rr - l + 2 * padx, b - tp + 2 * pady
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], r if r is not None else h // 2, fill=bg)
    d.text((padx - l, pady - tp), t, font=f, fill=fg + (255,))
    return im

def star(size, color=WHITE):
    s = size * 4; im = Image.new('RGBA', (s, s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = s / 2; r = s / 2 - 2; k = r * 0.17
    d.polygon([(c, c - r), (c + k, c - k), (c + r, c), (c + k, c + k), (c, c + r), (c - k, c + k), (c - r, c), (c - k, c - k)], fill=color + (255,))
    return im.resize((size, size), Image.LANCZOS)
STARS = {(s, c): star(s, c) for s in (18, 26, 38) for c in (WHITE, LIME, INK)}

def sparkle(base, t, pts, t0=0):
    for i, (x, y, s, c) in enumerate(pts):
        ph = t * 2.4 + i * 1.9
        op = (0.55 + 0.45 * math.sin(ph)) * ease((t - t0 - 0.1 * i) / 0.4)
        comp_c(base, STARS[(s, c)], x, y, op, 0.8 + 0.25 * math.sin(ph + 1), rot=(t * 40 + i * 30) % 90)

# ------------------------------------------------------------ static frame parts
def lime_bg():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W * 0.5) / W) ** 2 + ((yy - H * 0.45) / H) ** 2)
    c0 = np.array([236, 250, 120], np.float32) / 255; c1 = np.array([196, 226, 30], np.float32) / 255
    k = np.clip(d / 0.75, 0, 1)[..., None]
    return c0 * (1 - k) + c1 * k
BG = lime_bg()

def blob_layer(t):
    """slow drifting soft light blobs on the lime bg"""
    sm = np.zeros((H // 8, W // 8), np.float32)
    for i, (bx, by, r) in enumerate([(0.2, 0.25, 0.25), (0.8, 0.55, 0.3), (0.35, 0.85, 0.28)]):
        x = (bx + 0.05 * math.sin(t * 0.5 + i * 2)) * W / 8; y = (by + 0.04 * math.cos(t * 0.4 + i)) * H / 8
        yy, xx = np.mgrid[0:H // 8, 0:W // 8].astype(np.float32)
        sm += np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (2 * (r * W / 8) ** 2)))
    return cv2.resize(sm, (W, H))[..., None]

HEAD = P['header']
def header_im():
    f = OSW(112)
    lines = [text_im(l, f, INK, shadow=False, pad=4) for l in HEAD]
    w = max(l.width for l in lines); h = sum(l.height for l in lines) - 10
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); y = 0
    for l in lines: im.alpha_composite(l, ((w - l.width) // 2, y)); y += l.height - 10
    return im
HEADER = header_im()

def price_im():
    f = OSW(92); t = P['price']; l, tp, r, b = f.getbbox(t)
    w, h = r - l + 70, b - tp + 44
    im = Image.new('RGBA', (w + 30, h + 30), (0, 0, 0, 0))
    sh = Image.new('RGBA', im.size, (0, 0, 0, 0)); ImageDraw.Draw(sh).rectangle([15, 21, 15 + w, 21 + h], fill=(0, 0, 0, 70))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(8)))
    d = ImageDraw.Draw(im); d.rectangle([15, 15, 15 + w, 15 + h], fill=(255, 255, 255, 255))
    d.text((15 + 35 - l, 15 + 22 - tp), t, font=f, fill=INK + (255,))
    return im
PRICE = price_im().rotate(3, resample=Image.BICUBIC, expand=True)
LESS = pill(P.get('tag', ''), SEMI(34), LIME, INK + (255,), 20, 11, r=8).rotate(3, resample=Image.BICUBIC, expand=True)
TAG_L = pill(P.get('left', 'Бұрын'), SEMI(26), WHITE, (20, 20, 20, 235), 16, 9, r=10)
TAG_R = pill(P.get('right', 'Курстан кейін'), SEMI(26), WHITE, (20, 20, 20, 235), 16, 9, r=10)

# card geometry (1080x1920)
RX, RY, RW, RH = 420, 700, 560, 996           # after (front)
LX, LY, LW, LH = 40, 830, 420, 746            # before (back, rotated)
LROT = 6.0
def round_mask(w, h, r):
    m = Image.new('L', (w * 2, h * 2), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, w * 2 - 1, h * 2 - 1], r * 2, fill=255)
    return m.resize((w, h), Image.LANCZOS)
RMASK = round_mask(RW, RH, 30); LMASK = round_mask(LW, LH, 26)

def card_rgba(arr_f, w, h, mask):
    im = Image.fromarray(np.clip(arr_f * 255, 0, 255).astype(np.uint8)).resize((w, h), Image.LANCZOS).convert('RGBA')
    im.putalpha(mask); return im

def shadow_for(im, blur=22, off=14, alpha=110):
    a = np.asarray(im.split()[3]).astype(np.float32) * alpha / 255
    pad = blur * 2
    s = Image.new('L', (im.width + 2 * pad, im.height + 2 * pad), 0); s.paste(Image.fromarray(a.astype(np.uint8)), (pad, pad))
    s = s.filter(ImageFilter.GaussianBlur(blur))
    o = Image.new('RGBA', s.size, (40, 50, 0, 0)); o.putalpha(s); return o, pad, off

# ------------------------------------------------------------ "after" montage timeline
# item: (t_in, t_out, kind, text, x, y)  in after-canvas coords (720x1280); x=None -> centered
SM, BIG, SCR, NUM = 'sm', 'big', 'scr', 'num'
ITEMS = [tuple(i) for i in P['items']]            # [s, e, sm|big|scr|num, мәтін, x|null, y]
STICK = [tuple(i) for i in P.get('stickers', [])]   # [уақыт, МӘТІН]
STICK_POS = [(200, 200, -7), (520, 170, 6), (170, 330, 5), (540, 320, -5), (230, 460, -4), (500, 470, 7)]
STICK_END = P.get('stickers_end', 0)
STICK_MORE = P.get('stickers_more')                 # [уақыт, «тағы сол сияқты…»] немесе null
BOARD = tuple(P['board']['span']) if P.get('board') else (-1, -1)
BOARD_CAPS = P['board'].get('captions', []) if P.get('board') else []   # [s, e, scr|sm|box, мәтін, y]
ZOOMS = [tuple(z) for z in P.get('zooms', [[0, 1.0]])]
CTA = P.get('cta')                                   # {"text": ..., "at": сек}

def make_item(kind, text):
    if kind == SM: return text_im(text, SEMI(40), WHITE)
    if kind == BIG: return boxed(text, 92)
    if kind == SCR: return text_im(text, CAV(96), WHITE)
    if kind == NUM:
        return boxed(text, 150, fg=WHITE, bg=(0, 0, 0, 0))
_ic = {}
def item_im(kind, text):
    if (kind, text) not in _ic: _ic[(kind, text)] = make_item(kind, text)
    return _ic[(kind, text)]

def stick_im(text, i):
    f = OSW(46); im = pill(text, f, LIME if i % 2 == 0 else WHITE, (16, 16, 16, 245), 22, 12, r=12)
    return im

def zoom_at(t):
    z = 1.0
    for i, (a, v) in enumerate(ZOOMS):
        if t >= a:
            prev = ZOOMS[i - 1][1] if i else 1.0
            z = prev + (v - prev) * ease_io((t - a) / 0.5)
    return z

def board_frame(src_small, t):
    """white board with phone mock + timeline (inserted 'Қара...' segment)"""
    b0, b1 = BOARD; u = t - b0
    base = np.ones((CH, CW, 3), np.float32) * np.array([0.975, 0.977, 0.965], np.float32)
    # dot grid
    base[20::40, 20::40] = 0.8
    # lime blur at bottom
    yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
    g = np.exp(-(((xx - 360 - 80 * math.sin(t)) / 380) ** 2 + ((yy - 1250) / 230) ** 2))[..., None]
    base = base * (1 - 0.65 * g) + np.array(LIME, np.float32) / 255 * 0.65 * g
    # phone mock
    pp = ease((u - 0.1) / 0.5); pw, ph = 250, 444
    px, py = 235, 120 + (1 - pp) * 60
    ph_im = Image.new('RGBA', (pw + 20, ph + 20), (0, 0, 0, 0)); d = ImageDraw.Draw(ph_im)
    d.rounded_rectangle([0, 0, pw + 19, ph + 19], 34, fill=(20, 20, 20, 255))
    vid = Image.fromarray(src_small).resize((pw, ph), Image.LANCZOS).convert('RGBA'); vid.putalpha(round_mask(pw, ph, 26))
    ph_im.alpha_composite(vid, (10, 10))
    sh, pad, off = shadow_for(ph_im, 18, 10, 90)
    comp(base, sh, px - pad, py - pad + off, pp); comp(base, ph_im, px, py, pp)
    # side tool pills
    for i, lab in enumerate(['✂', 'T', '♪', '✦']):
        o = ease((u - 0.4 - 0.12 * i) / 0.35)
        comp_c(base, pill(lab, SYM(24), WHITE, (24, 24, 24, 255), 16, 10, r=20), 545, 190 + i * 80, o, 0.7 + 0.3 * o)
    o = ease((u - 0.5) / 0.35)
    comp_c(base, pill('00:01:08', BOLD(22), WHITE, (24, 24, 24, 255), 14, 8, r=14), 140, 180, o)
    comp_c(base, pill('Эффекттер', SEMI(20), WHITE, (24, 24, 24, 255), 14, 8, r=14), 140, 240, ease((u - 0.65) / 0.35))
    # timeline
    tp = ease((u - 0.7) / 0.5); tx, ty, tw, th = 40, 640 + (1 - tp) * 40, 640, 150
    tl = Image.new('RGBA', (tw, th), (0, 0, 0, 0)); d = ImageDraw.Draw(tl)
    d.rounded_rectangle([0, 0, tw - 1, th - 1], 16, fill=(28, 28, 30, 255))
    rng = np.random.default_rng(3); x = 18
    while x < tw - 30:
        cw = int(rng.integers(26, 70)); col = LIME if rng.random() < 0.55 else ((235, 80, 70) if rng.random() < 0.2 else (120, 120, 125))
        d.rounded_rectangle([x, 24, x + cw, 66], 6, fill=col + (255,)); x += cw + 4
    for k in range(18, tw - 20, 6):
        a = 10 + 14 * abs(math.sin(k * 0.37)); d.line([(k, 108 - a / 2), (k, 108 + a / 2)], fill=(150, 150, 150, 255), width=3)
    sh, pad, off = shadow_for(tl, 16, 10, 100)
    comp(base, sh, tx - pad, ty - pad + off, tp); comp(base, tl, tx, ty, tp)
    phx = tx + 18 + (tw - 40) * clamp((u - 0.8) / (b1 - b0 - 0.9))
    if tp > 0.5: base[int(ty) + 8:int(ty) + th - 8, int(phx):int(phx) + 3] = np.array(LIME, np.float32) / 255
    # жазулар
    for (ca, ce, kind, txt, y) in BOARD_CAPS:
        if not (ca <= t < ce): continue
        o = ease((t - ca) / 0.3)
        if kind == 'scr': comp_c(base, text_im(txt, CAV(86), INK, shadow=False), 360, y, o, 0.8 + 0.2 * back((t - ca) / 0.4))
        elif kind == 'box': comp_c(base, boxed(txt, 92), 360, y, o, 0.6 + 0.4 * back((t - ca) / 0.35))
        else: comp_c(base, text_im(txt, SEMI(34 if len(txt) > 20 else 40), INK, shadow=False), 360, y, o)
    sparkle(base, t, [(620, 120, 26, LIME), (90, 560, 18, LIME), (650, 820, 18, INK)], b0)
    # fade in/out of the board
    return base

def after_frame(src, t):
    """src: float CHxCW (720x1280) frame. returns float canvas"""
    if BOARD[0] <= t < BOARD[1]:
        bf = board_frame((src * 255).astype(np.uint8), t)
        k = min(ease((t - BOARD[0]) / 0.22), ease((BOARD[1] - t) / 0.22))
        z = zoom_at(t); base = zoomed(src, z)
        return base * (1 - k) + bf * k
    base = zoomed(src, zoom_at(t))
    for (a, b, kind, txt, x, y) in ITEMS:
        if not (a <= t < b): continue
        im = item_im(kind, txt); u = t - a
        op = min(ease(u / 0.14), ease((b - t) / 0.15))
        sc = 0.55 + 0.45 * back(u / 0.32) if kind in (BIG, NUM, SCR) else 1.0
        dy = (1 - ease(u / 0.25)) * 18 if kind == SM else 0
        cx = CW / 2 if x is None else x
        comp_c(base, im, cx, y + dy, op, sc)
    if STICK and STICK[0][0] - 0.05 <= t < STICK_END + 0.2:
        for i, (ta, txt) in enumerate(STICK):
            if t < ta: continue
            x, y, r = STICK_POS[i]; u = t - ta
            op = min(ease(u / 0.1), ease((STICK_END + 0.2 - t) / 0.2))
            comp_c(base, stick_im(txt, i), x, y, op, 0.4 + 0.6 * back(u / 0.3), rot=r)
        if STICK_MORE and t > STICK_MORE[0]: comp_c(base, text_im(STICK_MORE[1], SEMI(38), WHITE), 360, 880, min(ease((t - STICK_MORE[0]) / 0.2), ease((STICK_END + 0.2 - t) / 0.2)))
    if CTA and t >= CTA['at']:   # соңғы батырма
        u = t - CTA['at']
        cta = pill(CTA['text'] + '  →', BOLD(40), INK, LIME + (255,), 30, 18)
        pulse = 1 + 0.04 * math.sin(u * 8) * ease(u / 0.5)
        comp_c(base, cta, CW / 2, 980, ease(u / 0.15), (0.5 + 0.5 * back(u / 0.35)) * pulse)
    # sparkles accompany big items
    for (a, b, kind, txt, x, y) in ITEMS:
        if kind in (BIG, NUM) and a <= t < b:
            sparkle(base, t, [(CW / 2 + 230, y - 60, 26, LIME), (CW / 2 - 250, y + 50, 18, WHITE)], a)
    return base

def zoomed(src, z):
    if abs(z - 1) < 0.003: return src.copy()
    h, w = src.shape[:2]; cw, ch = w / z, h / z; x0 = (w - cw) / 2; y0 = (h - ch) * 0.35
    M = np.float32([[z, 0, -x0 * z], [0, z, -y0 * z]])
    return cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def frame(src_u8, t):
    """src_u8: 720x1280 RGB uint8"""
    src = src_u8.astype(np.float32) / 255
    base = BG.copy()
    base = base + blob_layer(t) * 0.07
    intro = ease(t / 0.45)
    comp_c(base, HEADER, W / 2, 330 - (1 - intro) * 30, intro)
    # price + lessons tag
    pi = back((t - 0.15) / 0.4)
    comp_c(base, PRICE, W / 2 - 20, 560, ease((t - 0.15) / 0.2), 0.5 + 0.5 * pi)
    comp_c(base, LESS, W / 2 + 145, 628, ease((t - 0.35) / 0.2), 0.5 + 0.5 * back((t - 0.35) / 0.4))
    # before card (raw, back, rotated)
    li = ease((t - 0.1) / 0.5)
    g = src.mean(axis=2, keepdims=True); gs = src * 0.25 + g * 0.75; gs = gs * 0.9 + 0.08
    L = card_rgba(gs, LW, LH, LMASK)
    tag = TAG_L; L2 = L.copy(); L2.alpha_composite(tag, (18, 18))
    Lr = L2.rotate(LROT, resample=Image.BICUBIC, expand=True)
    sh, pad, off = shadow_for(Lr, 20, 14, 90)
    cx, cy = LX + LW / 2 - (1 - li) * 60, LY + LH / 2
    comp(base, sh, cx - sh.width / 2, cy - sh.height / 2 + off, li); comp(base, Lr, cx - Lr.width / 2, cy - Lr.height / 2, li)
    # after card (edited, front)
    ri = ease((t - 0.2) / 0.5)
    A = after_frame(src, t)
    R = card_rgba(A, RW, RH, RMASK); R.alpha_composite(TAG_R, (RW - TAG_R.width - 18, 18))
    sh, pad, off = shadow_for(R, 24, 16, 110)
    rx = RX + (1 - ri) * 60
    comp(base, sh, rx - pad, RY - pad + off, ri); comp(base, R, rx, RY, ri)
    sparkle(base, t, [(1000, 640, 26, WHITE), (980, 700, 18, WHITE), (80, 780, 18, WHITE), (60, 1640, 26, WHITE)], 0.4)
    return np.clip(base * 255, 0, 255).astype(np.uint8)

def decoder(t0=0.0, dur=None):
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(t0), '-i', V] + (['-t', str(dur)] if dur else []) + \
          ['-vf', f'fps={FPS},scale={CW}:{CH}:flags=lanczos', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)

def auto_sfx():
    ev = []
    for (a, b, kind, txt, x, y) in ITEMS:
        ev.append([a, 'pop_hi' if kind == 'scr' else 'pop', 0.55])
        if kind == 'num': ev.append([a - 0.15, 'swish', 0.6])
    for (ta, txt) in STICK: ev.append([ta, 'pop', 0.6])
    if BOARD[0] > 0: ev += [[BOARD[0] - 0.15, 'whoosh', 0.7], [BOARD[1] - 0.2, 'whoosh_out', 0.6]]
    for (ca, ce, kind, txt, y) in BOARD_CAPS: ev.append([ca, 'pop', 0.45])
    if CTA: ev += [[CTA['at'] - 0.15, 'swish', 0.6], [CTA['at'], 'pop_hi', 0.6]]
    return ev

def duration():
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', V], capture_output=True, text=True).stdout)

if __name__ == '__main__':
    if sys.argv[1] == 'stills':
        od = os.path.join(ROOT, 'Раскадровка', NAME); os.makedirs(od, exist_ok=True); outs = []
        for ts in sys.argv[3:]:
            t = float(ts); p = decoder(t, 0.1); b = p.stdout.read(CW * CH * 3); p.kill(); p.wait()
            o = f'{od}/кадр_{t:05.1f}.jpg'; Image.fromarray(frame(np.frombuffer(b, np.uint8).reshape(CH, CW, 3), t)).save(o, quality=90); outs.append(o)
            print('ok', ts, flush=True)
        from common import sheet
        print('sheet:', sheet(outs, os.path.join(od, 'раскадровка.jpg'), cols=min(4, len(outs)), tw=360))
    elif sys.argv[1] == 'render':
        import audio
        out = os.path.join(ROOT, P['out']); os.makedirs(os.path.dirname(out), exist_ok=True)
        wd = os.path.join(ROOT, '.work', NAME); os.makedirs(wd, exist_ok=True)
        dur = duration(); wav = os.path.join(wd, 'mix.wav')
        audio.mix(V, wav, dur, auto_sfx(), P.get('music', 'energy'), P.get('music_level', 0.16))
        dec = decoder()
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                                '-i', wav, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'slow', '-crf', '18',
                                '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', '-shortest', out], stdin=subprocess.PIPE)
        i = 0
        while True:
            b = dec.stdout.read(CW * CH * 3)
            if len(b) < CW * CH * 3: break
            enc.stdin.write(frame(np.frombuffer(b, np.uint8).reshape(CH, CW, 3), i / FPS).tobytes()); i += 1
            if i % 150 == 0: print('кадр', i, flush=True)
        enc.stdin.close(); enc.wait(); print('дайын:', out, i, 'кадр')
