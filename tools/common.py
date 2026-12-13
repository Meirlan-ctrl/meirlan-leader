"""Ортақ құралдар: жолдар, шрифттер, анимация қисықтары, суретті үстіне салу, видео оқу/жазу.
Автор: @meirlan.leader"""
import os, sys, json, math, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTS = os.path.join(ROOT, 'fonts')
MODELS = os.path.join(ROOT, '.models')
WORK = os.path.join(ROOT, '.work')

F_LIGHT = os.path.join(FONTS, 'InterDisplay-Light.otf')
F_REG = os.path.join(FONTS, 'InterDisplay-Regular.otf')
F_MED = os.path.join(FONTS, 'InterDisplay-Medium.otf')
F_SEMI = os.path.join(FONTS, 'InterDisplay-SemiBold.otf')
F_BOLD = os.path.join(FONTS, 'InterDisplay-Bold.otf')
F_OSW = os.path.join(FONTS, 'Oswald.ttf')
F_SUB = os.path.join(FONTS, 'Montserrat.ttf')   # Gilroy-ға жақын, тегін (OFL)
F_CAV = os.path.join(FONTS, 'Caveat.ttf')

COLORS = {
    'lime': (214, 240, 40), 'gold': (214, 178, 108), 'white': (246, 246, 244),
    'ivory': (244, 239, 230), 'ink': (16, 16, 16), 'grey': (150, 150, 152),
}

def rel(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)

def workdir(name):
    d = os.path.join(WORK, name); os.makedirs(d, exist_ok=True); return d

def load_json(p):
    with open(rel(p), encoding='utf-8') as f: return json.load(f)

def save_json(p, obj):
    with open(rel(p), 'w', encoding='utf-8') as f: json.dump(obj, f, ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- fonts & text
_fc = {}
def font(path, size, var=None):
    k = (path, size, var)
    if k not in _fc:
        f = ImageFont.truetype(path, int(size))
        if var:
            try: f.set_variation_by_name(var)
            except Exception: pass
        _fc[k] = f
    return _fc[k]

def osw(size): return font(F_OSW, size, 'Bold')
def cav(size): return font(F_CAV, size, 'Bold')

def wrap(text, f, maxw):
    out, cur = [], ''
    for w in text.split():
        t = (cur + ' ' + w).strip()
        if f.getlength(t) <= maxw or not cur: cur = t
        else: out.append(cur); cur = w
    out.append(cur); return out

def text_img(text, f, color, maxw=None, lh=1.18, shadow=0, align='left', pad=8):
    """RGBA сурет: мәтін (бірнеше жол болуы мүмкін), қаласаңыз көлеңкемен"""
    lines = [text] if maxw is None else wrap(text, f, maxw)
    asc, desc = f.getmetrics(); step = int(f.size * lh)
    w = int(max(f.getlength(l) for l in lines)) + 2 * pad
    h = step * (len(lines) - 1) + asc + desc + 2 * pad
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        x = pad if align == 'left' else pad + (w - 2 * pad - f.getlength(l)) / 2
        d.text((x, pad + i * step), l, font=f, fill=tuple(color) + (255,))
    return add_shadow(im, shadow) if shadow else im

def add_shadow(im, radius=10, alpha=0.6, dy=4):
    pad = radius * 2
    big = Image.new('RGBA', (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
    a = Image.new('L', big.size, 0); a.paste(im.split()[3], (pad, pad + dy))
    a = a.filter(ImageFilter.GaussianBlur(radius)).point(lambda v: int(v * alpha))
    sh = Image.new('RGBA', big.size, (0, 0, 0, 0)); sh.putalpha(a)
    big.alpha_composite(sh); big.alpha_composite(im, (pad, pad))
    return big

def pill(text, f, fg, bg, padx=18, pady=9, r=None):
    l, t, rr, b = f.getbbox(text)
    w, h = int(rr - l + 2 * padx), int(b - t + 2 * pady)
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    bg = tuple(bg) + ((255,) if len(bg) == 3 else ())
    d.rounded_rectangle([0, 0, w - 1, h - 1], h // 2 if r is None else r, fill=bg)
    d.text((padx - l, pady - t), text, font=f, fill=tuple(fg) + (255,))
    return im

def star_img(size, color):
    s = size * 4; im = Image.new('RGBA', (s, s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = s / 2; r = s / 2 - 2; k = r * 0.17
    d.polygon([(c, c - r), (c + k, c - k), (c + r, c), (c + k, c + k), (c, c + r), (c - k, c + k), (c - r, c), (c - k, c - k)],
              fill=tuple(color) + (255,))
    return im.resize((size, size), Image.LANCZOS)

_stars = {}
def star(size, color):
    k = (size, tuple(color))
    if k not in _stars: _stars[k] = star_img(size, color)
    return _stars[k]

def round_mask(w, h, r):
    m = Image.new('L', (w * 2, h * 2), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * 2 - 1, h * 2 - 1], r * 2, fill=255)
    return m.resize((w, h), Image.LANCZOS)

# ---------------------------------------------------------------- easing
def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease(x): x = clamp(x); return 1 - (1 - x) ** 3
def ease_io(x): x = clamp(x); return 0.5 - 0.5 * math.cos(math.pi * x)
def back(x, c=1.7):
    x = clamp(x); return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2

def life(t, s, e, din=0.35, dout=0.3):
    """(мөлдірлік, кіру прогресі) — элемент [s, e) аралығында өмір сүреді"""
    if t < s or t >= e: return 0.0, 0.0
    pi = ease((t - s) / din); po = 1 - ease((t - (e - dout)) / dout)
    return pi * po, pi

# ---------------------------------------------------------------- compositing on float RGB (0..1)
def comp(base, im, x, y, op=1.0, keep=None):
    """RGBA PIL суретін float RGB массивке салу. keep — (H,W) маска: 1 = салуға болады (адамның артына жазу үшін)"""
    if op <= 0.003: return
    a = np.asarray(im).astype(np.float32) / 255
    h, w = a.shape[:2]; x = int(round(x)); y = int(round(y))
    H, W = base.shape[:2]
    X0, Y0, X1, Y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = a[Y0 - y:Y1 - y, X0 - x:X1 - x]; al = s[..., 3:4] * op
    if keep is not None: al = al * keep[Y0:Y1, X0:X1, None]
    base[Y0:Y1, X0:X1] = base[Y0:Y1, X0:X1] * (1 - al) + s[..., :3] * al

def comp_c(base, im, cx, cy, op=1.0, sc=1.0, rot=0.0, keep=None):
    """ортасынан салу, масштаб және бұрылыспен"""
    if op <= 0.003 or sc <= 0.01: return
    if rot: im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    if abs(sc - 1) > 0.01:
        im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.BILINEAR)
    comp(base, im, cx - im.width / 2, cy - im.height / 2, op, keep)

def sparkles(base, t, pts, t0=0.0):
    """жыпылықтайтын жұлдызшалар: pts = [(x, y, size, color)]"""
    for i, (x, y, s, c) in enumerate(pts):
        ph = t * 2.3 + i * 1.7
        op = (0.55 + 0.45 * math.sin(ph)) * ease((t - t0 - 0.12 * i) / 0.4)
        comp_c(base, star(s, c), x, y, op, 0.8 + 0.25 * math.sin(ph + 1))

# ---------------------------------------------------------------- video io
def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height,r_frame_rate:stream_side_data=rotation:format=duration',
                          '-of', 'json', rel(path)], capture_output=True, text=True).stdout
    j = json.loads(out); st = j['streams'][0]
    num, den = st['r_frame_rate'].split('/'); fps = float(num) / float(den)
    w, h = st['width'], st['height']
    rot = 0
    for sd in st.get('side_data_list', []) or []:
        if 'rotation' in sd: rot = int(sd['rotation'])
    if abs(rot) in (90, 270): w, h = h, w
    return dict(w=w, h=h, fps=fps, dur=float(j['format']['duration']))

def reader(path, w, h, fps, t0=0.0, dur=None):
    """кадрларды RGB uint8 ретінде береді (w x h, fps)"""
    cmd = ['ffmpeg', '-v', 'error', '-ss', '%.3f' % t0, '-i', rel(path)] + (['-t', '%.3f' % dur] if dur else []) + \
          ['-vf', 'fps=%g,scale=%d:%d:flags=lanczos' % (fps, w, h), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    fs = w * h * 3
    try:
        while True:
            b = p.stdout.read(fs)
            if len(b) < fs: break
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.kill(); p.wait()

def grab(path, t, w, h):
    for f in reader(path, w, h, 30, t, 0.2): return f.copy()
    raise RuntimeError('кадр оқылмады: %s @ %.2f' % (path, t))

def writer(out, w, h, fps, audio=None, crf=18, preset='medium', maxrate=None):
    os.makedirs(os.path.dirname(rel(out)) or '.', exist_ok=True)
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (w, h), '-r', '%g' % fps, '-i', '-']
    if audio: cmd += ['-i', rel(audio), '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '192k', '-shortest']
    cmd += ['-c:v', 'libx264', '-preset', preset, '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart']
    if maxrate: cmd += ['-maxrate', maxrate, '-bufsize', maxrate]
    cmd += [rel(out)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)

def to_u8(img): return np.clip(img * 255, 0, 255).astype(np.uint8)

def sheet(paths, out, cols=4, tw=480):
    """раскадровка: суреттерді бір торға жинау"""
    ims = [Image.open(p).convert('RGB') for p in paths]
    th = int(tw * ims[0].height / ims[0].width)
    rows = (len(ims) + cols - 1) // cols
    S = Image.new('RGB', (cols * tw, rows * th), (12, 12, 12))
    for i, im in enumerate(ims):
        S.paste(im.resize((tw, th), Image.LANCZOS), ((i % cols) * tw, (i // cols) * th))
    os.makedirs(os.path.dirname(rel(out)), exist_ok=True)
    S.save(rel(out), quality=88)
    return out
