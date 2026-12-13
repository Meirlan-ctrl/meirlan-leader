"""Reels монтажы (кинематографиялық стиль): камера (зум/наезд), субтитр, бастың артындағы сөз,
шыны плашка, тарау белгісі, 3D жазу, түс түзету, дыбыс. Барлығы plan.json бойынша.

  python reels.py prep   <видео> <атау>          → .work/<атау>/: asr.json/.txt, track.json, info.json
  python reels.py stills <plan.json> t1 t2 ...    → Раскадровка/<атау>/ кадрлар + sheet
  python reels.py render <plan.json>              → plan["out"]
Автор: @meirlan.leader"""
import sys, os, json, math, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
import numpy as np, cv2
from PIL import Image, ImageDraw
from common import *
import audio, vision

OW, OH = 1080, 1920

# ================================================================ plan
class Plan:
    def __init__(self, path):
        self.path = rel(path); p = load_json(path); self.p = p
        self.name = p.get('name') or os.path.basename(os.path.dirname(self.path))
        self.wd = workdir(self.name)
        self.video = p['video']; info = probe(self.video); self.info = info
        self.dur = min(info['dur'], p.get('end', 1e9)); self.fps = min(30.0, round(info['fps'], 3))
        # decode size: keep enough pixels for close-ups but not full 4K
        sc = min(1.0, 2880 / max(info['h'], 1)); self.SW = int(info['w'] * sc / 2) * 2; self.SH = int(info['h'] * sc / 2) * 2
        self.k = self.SW / info['w']
        self.acc = COLORS.get(p.get('accent', 'gold'), COLORS['gold'])
        self.track = vision.Track(os.path.join(self.wd, 'track.json'))
        self.subs = p.get('subs', [])
        self.shots = sorted(p.get('shots', [[0, 1.0, 'cut']]), key=lambda s: s[0])
        self.titles = p.get('titles', [])
        self.grade = p.get('grade', True)

# ================================================================ camera
TR = {'snap': 0.14, 'push': 0.32, 'cut': 0.0}

def base_h(P):
    """толық кадрдың биіктігі (9:16 кесінді)"""
    return min(P.SH, P.SW * 16 / 9)

def shot_cam(P, k, t):
    t0, z, _ = P.shots[k][:3]
    t1 = P.shots[k + 1][0] if k + 1 < len(P.shots) else P.dur
    drift = 1 + 0.06 * clamp((t - t0) / max(0.5, t1 - t0))          # баяу наезд
    h = base_h(P) / (z * drift); w = h * 9 / 16
    cx, top, fh = P.track.at(t); cx *= P.k; top *= P.k
    frac = 0.17 if z <= 1.15 else (0.20 if z <= 1.6 else 0.25)       # бас төбесінен кадр жоғарғы жиегіне дейін
    y = top - frac * h
    y = min(max(y, 0), P.SH - h); cx = min(max(cx, w / 2), P.SW - w / 2)
    return (cx, y, h)

def shot_at(P, t):
    k = 0
    for i, s in enumerate(P.shots):
        if t >= s[0]: k = i
    return k

def camera(P, t):
    k = shot_at(P, t)
    for kk in (k, k + 1):
        if kk <= 0 or kk >= len(P.shots): continue
        typ = P.shots[kk][2]; tb = P.shots[kk][0]; hw = TR.get(typ, 0)
        if hw and tb - hw <= t < tb + hw:
            w = ease_io((t - (tb - hw)) / (2 * hw))
            A = shot_cam(P, kk - 1, t); B = shot_cam(P, kk, max(t, tb))
            cam = tuple(a + (b - a) * w for a, b in zip(A, B))
            return cam, (5.0 * math.sin(math.pi * w) if typ == 'snap' else 0.0)
    return shot_cam(P, k, t), 0.0

def crop(P, src, cam):
    cx, top, h = cam; w = h * 9 / 16; s = OW / w
    if s <= 1:
        x0 = int(max(0, cx - w / 2)); y0 = int(max(0, top))
        return cv2.resize(src[y0:int(top + h), x0:int(cx + w / 2)], (OW, OH), interpolation=cv2.INTER_AREA)
    M = np.float32([[s, 0, -(cx - w / 2) * s], [0, s, -top * s]])
    out = cv2.warpAffine(src, M, (OW, OH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    if s > 1.25:
        bl = cv2.GaussianBlur(out, (0, 0), 1.2); out = cv2.addWeighted(out, 1.3, bl, -0.3, 0)
    return out

def head_out(P, cam, t):
    """бас төбесі мен ортасы шығыс кадрда"""
    cx, top, h = cam; s = OH / h
    fx, ftop, fh = P.track.at(t)
    return (ftop * P.k - top) * s, (fx * P.k - (cx - h * 9 / 32)) * s, fh * P.k * s

# ================================================================ grade
def build_lut():
    x = np.linspace(0, 1, 256); s = x - 0.035 * np.sin(2 * np.pi * x); s = np.clip(0.012 + 0.985 * s, 0, 1) ** 1.04
    sh = np.clip(1 - x / 0.45, 0, 1) ** 1.5; hi = np.clip((x - 0.55) / 0.45, 0, 1) ** 1.2
    return np.stack([np.clip(s + 0.018 * hi - 0.010 * sh, 0, 1), np.clip(s + 0.006 * hi + 0.002 * sh, 0, 1),
                     np.clip(s - 0.022 * hi + 0.014 * sh, 0, 1)], 1).astype(np.float32)
LUT = build_lut()
yy, xx = np.mgrid[0:OH, 0:OW].astype(np.float32)
VIG = (1 - 0.30 * np.clip(np.sqrt(((xx - OW / 2) / (OW * 0.62)) ** 2 + ((yy - OH * 0.45) / (OH * 0.62)) ** 2) - 0.55, 0, 1) ** 1.6)[..., None]
BOT = (1 - 0.42 * np.clip((np.arange(OH, dtype=np.float32) - 1180) / 520, 0, 1) ** 1.3)[:, None, None]
del yy, xx
_rng = np.random.default_rng(3)

def grade(img):
    lum = img.mean(axis=2, keepdims=True); img = lum + (img - lum) * 0.94
    idx = np.clip(img * 255, 0, 255).astype(np.uint8); out = np.empty_like(img)
    for c in range(3): out[..., c] = LUT[idx[..., c], c]
    return out * VIG

def grain(img, amt=0.016):
    n = cv2.resize(_rng.standard_normal((OH // 2, OW // 2)).astype(np.float32), (OW, OH))[..., None]
    m = img.mean(axis=2, keepdims=True); return img + n * amt * (0.4 + 2.4 * m * (1 - m))

# ================================================================ subtitles
SUB_SIZE = 58; LH = 70
def parse_line(s):
    out = []
    for w in s.split():
        acc = w.startswith('*') or w.endswith('*') or w.strip('.,!?') .startswith('*')
        out.append((w.replace('*', ''), acc))
    return out

def sub_y(P, cam, t, nlines):
    """субтитр мойынның сәл төменінде: иек + 0.5 бет биіктігі"""
    hy, hx, fh = head_out(P, cam, t)
    top = hy + 1.45 * fh + 0.28 * fh
    return float(np.clip(top + nlines * LH / 2, 900, 1500))

def draw_subs(P, img, cam, t):
    for i, (s, e, text) in enumerate(P.subs):
        if not (s <= t < e): continue
        lines = [parse_line(l) for l in text.split('|')]
        words = [w for l in lines for w in l]; tot = sum(len(w[0]) + 2 for w in words)
        # each word "spoken" at a time proportional to letters
        times, acc = [], 0
        for w in words: times.append(s + (e - s) * 0.92 * acc / tot); acc += len(w[0]) + 2
        fin = ease((t - s) / 0.28); fout = 1 - ease((t - (e - 0.16)) / 0.16); op = fin * fout
        f = font(F_SUB, SUB_SIZE, 'Light'); sp = f.getlength(' ')
        lay = Image.new('RGBA', (OW, len(lines) * LH + 80), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        k = 0
        for li, ln in enumerate(lines):
            tw = sum(f.getlength(w) for w, _ in ln) + sp * (len(ln) - 1)
            if tw > OW - 100:   # too wide → shrink this chunk
                f = font(F_SUB, int(SUB_SIZE * (OW - 100) / tw), 'Light'); sp = f.getlength(' ')
                tw = sum(f.getlength(w) for w, _ in ln) + sp * (len(ln) - 1)
            x = OW / 2 - tw / 2
            for w, a in ln:
                col = P.acc if a else COLORS['ivory']; al = 255 if t >= times[k] - 0.04 else 128
                d.text((x, 40 + li * LH), w, font=f, fill=col + (al,)); x += f.getlength(w) + sp; k += 1
        comp(img, add_shadow(add_shadow(lay, 4, 0.75), 12, 0.9), -32, sub_y(P, cam, t, len(lines)) - len(lines) * LH / 2 - 40 - 32 + (1 - fin) * 16, op)


# ================================================================ titles
_cache = {}
def cached(key, fn):
    if key not in _cache:
        if len(_cache) > 300: _cache.clear()
        _cache[key] = fn()
    return _cache[key]

def tracked_text(text, path, size, color, track):
    f = font(path, size); w = int(sum(f.getlength(c) for c in text) + track * size * (len(text) - 1)) + 40
    asc, desc = f.getmetrics(); im = Image.new('RGBA', (w, asc + desc + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(im); x = 20
    for c in text: d.text((x, 20), c, font=f, fill=tuple(color) + (255,)); x += f.getlength(c) + track * size
    return im

def t_behind(P, img, keep, cam, t, T):
    """бастың артындағы үлкен сөз (адам алдында тұрады)"""
    s, e = T['s'], T['e']; fin = ease((t - s) / 0.45); fout = 1 - ease((t - (e - 0.35)) / 0.35)
    tr = round(0.16 - 0.08 * ease((t - s) / (e - s)), 3)
    im = cached(('beh', T['text'], tr), lambda: tracked_text(T['text'], F_BOLD, T.get('size', 300), COLORS['ivory'], tr))
    if im.width > OW - 100: im = im.resize((OW - 100, int(im.height * (OW - 100) / im.width)), Image.LANCZOS)
    hy, hx, fh = head_out(P, cam, t)
    y = max(hy + 0.42 * fh - im.height, 190)
    comp(img, im, OW / 2 - im.width / 2, y, 0.92 * fin * fout, keep)

def t_plate(P, img, cam, t, T):
    """шыны плашка бастың үстінде"""
    s, e = T['s'], T['e']; fin = ease((t - s) / 0.4); op = fin * (1 - ease((t - (e - 0.3)) / 0.3))
    f = font(F_REG, 40); pw, ph = int(f.getlength(T['text']) + 84), 88
    hy, hx, fh = head_out(P, cam, t)
    x = int(OW / 2 - pw / 2); y = int(max(240, hy - ph - 60) + (1 - fin) * 14)
    reg = img[y:y + ph, x:x + pw]
    if reg.shape[:2] != (ph, pw): return
    glass = cv2.GaussianBlur(reg, (0, 0), 18) * 0.55 + 0.022
    mk = np.asarray(round_mask(pw, ph, ph // 2)).astype(np.float32)[..., None] / 255 * op
    img[y:y + ph, x:x + pw] = reg * (1 - mk) + glass * mk
    lay = Image.new('RGBA', (pw, ph), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    d.rounded_rectangle([0, 0, pw - 1, ph - 1], ph // 2, outline=COLORS['ivory'] + (46,), width=2)
    d.text((42, ph / 2 - 26), T['text'], font=f, fill=COLORS['ivory'] + (255,))
    comp(img, lay, x, y, op)

def t_chapter(P, img, t, T):
    """«01 — ТАҚЫРЫП» сол жақ жоғарыда"""
    s, e = T['s'], T['e']; fin = ease((t - s) / 0.5); op = fin * (1 - ease((t - (e - 0.3)) / 0.3))
    lay = Image.new('RGBA', (900, 80), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    d.text((0, 0), T.get('num', '01'), font=font(F_SEMI, 34), fill=P.acc + (255,))
    L = 70 * ease((t - s - 0.1) / 0.6); d.line([(58, 20), (58 + L, 20)], fill=COLORS['ivory'] + (200,), width=2)
    x = 146
    for c in T['text'].upper():
        d.text((x, 0), c, font=font(F_REG, 34), fill=COLORS['ivory'] + (255,)); x += font(F_REG, 34).getlength(c) + 0.18 * 34
    comp(img, add_shadow(lay, 8, 0.5), 96 - 16 + (1 - fin) * -10, 250 - 12, op)

def t_caps(P, img, cam, t, T):
    """кең әріптерімен жазу + екі жағында сызық"""
    s, e = T['s'], T['e']; fin = ease((t - s) / 0.5); op = fin * (1 - ease((t - (e - 0.3)) / 0.3))
    tr = 0.30 + 0.25 * ease_io((t - s) / (e - s))
    im = tracked_text(T['text'], F_REG, 46, COLORS['ivory'], tr)
    hy, hx, fh = head_out(P, cam, t); y = max(250, hy - 150)
    lay = Image.new('RGBA', (OW, im.height), (0, 0, 0, 0)); lay.alpha_composite(im, (int(OW / 2 - im.width / 2), 0))
    d = ImageDraw.Draw(lay); L = 60 * fin; xl = OW / 2 - im.width / 2 + 6; xr = OW / 2 + im.width / 2 - 6; yc = im.height / 2 + 4
    d.line([(xl - L, yc), (xl, yc)], fill=P.acc + (255,), width=2); d.line([(xr, yc), (xr + L, yc)], fill=P.acc + (255,), width=2)
    comp(img, add_shadow(lay, 10, 0.5), -20, y - 20, op)

def t_big(P, img, cam, t, T):
    """3D: жазу еңкіш жазықтықтан көтеріледі"""
    s, e = T['s'], T['e']
    im = cached(('big', T['text']), lambda: add_shadow(tracked_text(T['text'], F_SEMI, T.get('size', 96), P.acc, 0.10), 16, 0.6))
    arr = np.asarray(im).astype(np.float32) / 255; h, w = arr.shape[:2]
    if w > OW - 60:
        k = (OW - 60) / w; arr = cv2.resize(arr, (int(w * k), int(h * k))); h, w = arr.shape[:2]
    p = ease_io((t - s) / 0.7); fout = 1 - ease((t - (e - 0.3)) / 0.3)
    ang = math.radians(72 * (1 - p)); fz = 1400.0; pts = []
    for (x, y) in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]:
        z = -y * math.sin(ang); kk = fz / (fz + z); pts.append((x * kk, y * math.cos(ang) * kk))
    hy, hx, fh = head_out(P, cam, t); cy = max(330, hy - 150)
    M = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32([(OW / 2 + a, cy + b) for a, b in pts]))
    wp = cv2.warpPerspective(arr, M, (OW, OH)); al = wp[..., 3:4] * p * fout
    img[:] = img * (1 - al) + wp[..., :3] * al

def t_number(P, img, keep, cam, t, T):
    """үлкен сан 0 → N санайды (мысалы «3 990 ₸»), бастың артында тұрады"""
    s, e = T['s'], T['e']; op, pin = life(t, s, e, 0.3, 0.3)
    val = T['value']; pr = ease_io((t - s) / 1.2); v = int(round(val * pr))
    txt = f'{v:,}'.replace(',', ' ') + T.get('suffix', '')
    im = cached(('num', txt, T.get('size', 190)), lambda: text_img(txt, font(F_SUB, T.get('size', 190), 'Black'), P.acc))
    if im.width > OW - 80: im = im.resize((OW - 80, int(im.height * (OW - 80) / im.width)), Image.LANCZOS)
    hy, hx, fh = head_out(P, cam, t)
    bb = im.getbbox() or (0, 0, im.width, im.height); im = im.crop(bb)     # бос жиектерсіз
    room = hy - 0.18 * fh - 175                                           # бас пен экран жоғарысы арасы
    if not T.get('y') and im.height > room:
        k = max(0.5, room / im.height); im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
    y = T.get('y') or max(175, hy - 0.18 * fh - im.height)
    sc = 0.85 + 0.15 * back((t - s) / 0.4)
    im2 = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS) if sc != 1 else im
    comp(img, add_shadow(im2, 16, 0.55), OW / 2 - im2.width / 2 - 32, y + (im.height - im2.height) / 2 - 32 - 4, op)
    if T.get('label'):
        lb = add_shadow(text_img(T['label'].upper(), font(F_SUB, 38, 'Medium'), COLORS['ivory']), 10, 0.6)
        comp_c(img, lb, OW / 2, y - 34, op)

# ================================================================ frame
class Seg:
    _v = None
    def alpha(self, rgb):
        if Seg._v is None: Seg._v = vision.Vision()
        return Seg._v.person(rgb, 1.5)

def render_frame(P, src, t, seg):
    cam, bl = camera(P, t)
    img = crop(P, src, cam).astype(np.float32) / 255
    if bl > 0.3: img = cv2.GaussianBlur(img, (0, 0), bl)
    if P.grade: img = grade(img)
    active = [T for T in P.titles if T['s'] <= t < T['e']]
    keep = None
    if any(T['type'] == 'behind' for T in active):
        keep = 1 - seg.alpha((np.clip(img, 0, 1) * 255).astype(np.uint8))
    for T in active:
        k = T['type']
        if k == 'behind': t_behind(P, img, keep, cam, t, T)
        elif k == 'plate': t_plate(P, img, cam, t, T)
        elif k == 'chapter': t_chapter(P, img, t, T)
        elif k == 'caps': t_caps(P, img, cam, t, T)
        elif k == 'big': t_big(P, img, cam, t, T)
        elif k == 'number': t_number(P, img, keep, cam, t, T)
    img *= BOT
    draw_subs(P, img, cam, t)
    if P.grade: img = grain(img)
    if t < 0.35: img *= ease(t / 0.35)
    if t > P.dur - 0.45: img *= 1 - 0.85 * ease((t - (P.dur - 0.45)) / 0.45)
    return to_u8(img)

def auto_sfx(P):
    ev = []
    for s in P.shots[1:]:
        if s[2] == 'snap': ev.append([s[0] - 0.25, 'swish', 0.8])
        elif s[2] == 'push': ev.append([s[0] - 0.4, 'whoosh', 0.6])
    for T in P.titles:
        k = T['type']
        if k in ('plate', 'chapter', 'caps'): ev.append([T['s'], 'pop', 0.7])
        elif k == 'behind': ev.append([T['s'] - 0.1, 'whoosh', 0.7])
        elif k == 'big': ev.append([T['s'], 'impact', 0.6])
        elif k == 'number':
            for j in range(12): ev.append([T['s'] + np.arccos(1 - 2 * (j + 1) / 12) / np.pi * 1.2, 'tick', 0.8])
            ev.append([T['s'] + 1.2, 'ding', 0.8])
    return ev

# ================================================================ commands
def prep(video, name):
    wd = workdir(name); info = probe(video)
    json.dump(info, open(os.path.join(wd, 'info.json'), 'w'))
    print('видео:', info, flush=True)
    vision.track(video, os.path.join(wd, 'track.json'))
    print('бет жолы: ok', flush=True)
    import asr; asr.transcribe(video, os.path.join(wd, 'asr.json'))

def stills(plan, times):
    P = Plan(plan); seg = Seg()
    od = rel(os.path.join('Раскадровка', P.name)); os.makedirs(od, exist_ok=True); outs = []
    for ts in times:
        t = float(ts); src = grab(P.video, t, P.SW, P.SH)
        p = os.path.join(od, 'кадр_%05.1f.jpg' % t); Image.fromarray(render_frame(P, src, t, seg)).save(p, quality=90); outs.append(p)
        print('ok', ts, flush=True)
    s = sheet(outs, os.path.join(od, 'раскадровка.jpg'), cols=min(4, len(outs)), tw=360)
    print('sheet:', s)

def render(plan):
    P = Plan(plan); seg = Seg()
    ev = auto_sfx(P) if P.p.get('sfx', 'auto') == 'auto' else P.p.get('sfx', [])
    wav = os.path.join(P.wd, 'mix.wav')
    audio.mix(P.video, wav, P.dur, ev, P.p.get('music'), P.p.get('music_level', 0.14))
    out = P.p['out']; tmp = rel(out) + '.tmp.mp4'
    enc = writer(tmp, OW, OH, P.fps, wav, crf=21, preset='medium')
    n = int(P.dur * P.fps)
    for i, f in enumerate(reader(P.video, P.SW, P.SH, P.fps, 0, P.dur)):
        if i >= n: break
        enc.stdin.write(render_frame(P, f, i / P.fps, seg).tobytes())
        if i % 150 == 0: print('кадр', i, '/', n, flush=True)
    enc.stdin.close(); enc.wait()
    mb = os.path.getsize(tmp) / 1e6; lim = P.p.get('max_mb', 90)
    if mb > lim:   # GitHub үшін сығу
        br = int(lim * 8e6 * 0.92 / P.dur - 192e3)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-c:v', 'libx264', '-b:v', str(br), '-maxrate', str(br), '-bufsize', str(2 * br),
                        '-c:a', 'copy', '-movflags', '+faststart', rel(out)]); os.remove(tmp)
    else: os.replace(tmp, rel(out))
    print('дайын:', out, '%.1f МБ' % (os.path.getsize(rel(out)) / 1e6))

if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'prep': prep(sys.argv[2], sys.argv[3])
    elif c == 'stills': stills(sys.argv[2], sys.argv[3:])
    elif c == 'render': render(sys.argv[2])
