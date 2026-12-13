"""Обложка: адам ойылып алынады, фон бұлыңғыр, бас түзу, үлкен жазу.
Қолдану (репозиторий түбінен):
  python .claude/skills/oblozhka/oblozhka.py scan <видео> <аты>       → ең жақсы 8 кадр (күлкі, көз ашық, ауыз жабық)
                                                                     Раскадровка/<аты>/обложка_кандидаттар.jpg
  python .claude/skills/oblozhka/oblozhka.py make <plan.json>         → plan["out"] (PNG)
Жоспар:
  {"video": "Бастапқы/x.mp4", "t": 94.2, "format": "reels" | "lesson", "out": "Дайын/x_обложка_v1.png",
   "label": "1-САБАҚ", "title": ["Таң және", "*энергия*"], "sub": "Дұрыс жоспарлап үйрену", "name": "Мейрлан",
   "accent": "lime" | "gold", "scale": 1.0, "x": 0, "y": 0}
  title ішінде *сөз* — акцент түсімен. scale/x/y — адамды үлкейту/жылжыту (әдепкі 1.0 / 0 / 0).
Автор: @meirlan.leader"""
import sys, os, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np, cv2
from PIL import Image, ImageDraw
from common import (rel, probe, grab, reader, sheet, font, osw, text_img, add_shadow, pill, star, comp,
                    COLORS, F_SUB, F_MED, F_SEMI, F_BOLD)
from vision import Vision

def scan(video, name, step=0.5, top=8):
    info = probe(video); w = 640; h = int(round(info['h'] * w / info['w'] / 2) * 2)
    v = Vision(landmarks=True); res = []
    for i, f in enumerate(reader(video, w, h, 1 / step)):
        e = v.expression(f)
        if not e: continue
        score = e['smile'] * 1.0 - e['jaw'] * 0.8 - e['blink'] * 1.2 - abs(e['roll']) * 0.01
        res.append((score, round(i * step, 2), e))
    res.sort(key=lambda r: -r[0])
    best = []
    for r in res:                       # бір-біріне тым жақын кадрларды алмау
        if all(abs(r[1] - b[1]) > 3 for b in best): best.append(r)
        if len(best) >= top: break
    od = rel(os.path.join('Раскадровка', name)); os.makedirs(od, exist_ok=True); outs = []
    for k, (s, t, e) in enumerate(best):
        im = Image.fromarray(grab(video, t, w, h)); d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 260, 44], fill=(0, 0, 0)); d.text((10, 6), f'{k + 1}.  t = {t}', font=font(F_SEMI, 30), fill=(255, 255, 255))
        p = os.path.join(od, f'кандидат_{k + 1}.jpg'); im.save(p, quality=88); outs.append(p)
        print(f'{k + 1}. t={t}  күлкі={e["smile"]:.2f} ауыз={e["jaw"]:.2f} көз={e["blink"]:.2f} қисаю={e["roll"]:.1f}°')
    print('sheet:', sheet(outs, os.path.join(od, 'обложка_кандидаттар.jpg'), cols=4 if w > h else 4, tw=480 if w > h else 270))

def parse_title(lines):
    return [[(w.replace('*', ''), w.startswith('*') or w.endswith('*')) for w in l.split()] for l in lines]

def title_img(lines, size, acc, path=F_SUB, var='Black'):
    f = font(path, size, var); sp = f.getlength(' '); rows = parse_title(lines)
    asc, desc = f.getmetrics(); lh = int(size * 1.08)
    W = int(max(sum(f.getlength(w) for w, _ in r) + sp * (len(r) - 1) for r in rows)) + 10
    im = Image.new('RGBA', (W, lh * (len(rows) - 1) + asc + desc), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for i, r in enumerate(rows):
        x = 0
        for w, a in r:
            d.text((x, i * lh), w, font=f, fill=(acc if a else COLORS['white']) + (255,)); x += f.getlength(w) + sp
    return im

def make(plan_path):
    P = json.load(open(rel(plan_path), encoding='utf-8'))
    fmt = P.get('format', 'reels'); W, H = (1080, 1920) if fmt == 'reels' else (1920, 1080)
    acc = COLORS[P.get('accent', 'lime')]
    info = probe(P['video']); sw = 1440 if info['w'] >= info['h'] else 1080; sh = int(round(info['h'] * sw / info['w'] / 2) * 2)
    src = grab(P['video'], float(P['t']), sw, sh)
    v = Vision(landmarks=True); a = v.person(src)
    m = (a > 0.5).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:                                                   # тек ең үлкен адамды қалдыру
        k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        keep = cv2.dilate((lab == k).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)
        a = a * cv2.GaussianBlur(keep, (0, 0), 4)
    e = v.expression(src)
    if not e: raise SystemExit('бет табылмады — басқа кадр таңдаңыз (t)')
    ex, ey = e['eyes']; roll = e['roll']
    # көздің орны мен масштабы: reels — ортада жоғарырақ, lesson — оң жақта
    fb = v.face(src); fh = (fb[3] - fb[1]) if fb else sh * 0.2      # беттің биіктігі → масштаб
    if fmt == 'reels': FX, FY, base_sc = W / 2, H * 0.36, H * 0.19 / fh
    else: FX, FY, base_sc = W * 0.71, H * 0.36, H * 0.36 / fh
    SC = base_sc * float(P.get('scale', 1.0)); FX += P.get('x', 0); FY += P.get('y', 0)
    M = cv2.getRotationMatrix2D((ex, ey), roll, SC); M[0, 2] += FX - ex; M[1, 2] += FY - ey
    Pm = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255
    A = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = cv2.GaussianBlur(Pm, (0, 0), 9 if fmt == 'lesson' else 12)
    if fmt == 'lesson':
        left = np.clip(1 - xx / 1100, 0, 1) ** 1.3; dk = (0.82 - 0.62 * left)[..., None]
        bot = np.clip((yy - 700) / 380, 0, 1)[..., None]
        base = bg * dk * (1 - 0.5 * bot); pers = Pm * (0.95 - 0.35 * left[..., None]) * (1 - 0.35 * bot)
    else:
        top = np.clip(1 - yy / 900, 0, 1)[..., None] ** 1.2; bot = np.clip((yy - 1300) / 620, 0, 1)[..., None]
        base = bg * (0.78 - 0.45 * top) * (1 - 0.55 * bot); pers = Pm * (1 - 0.45 * bot)
    out = base * (1 - A) + pers * A
    # ---------------- жазулар
    if fmt == 'lesson':
        x, y = 110, 230
        if P.get('label'):
            lb = pill(P['label'], font(F_SEMI, 34), (14, 14, 14), acc, 24, 12); comp(out, lb, x, y); y += lb.height + 34
        tt = title_img(P['title'], 150, acc, F_BOLD, None)
        if tt.width > 1050: tt = tt.resize((1050, int(tt.height * 1050 / tt.width)), Image.LANCZOS)
        comp(out, tt, x - 6, y); y += tt.height + 40
        if P.get('sub'):
            comp(out, text_img('КУРС', font(F_MED, 24), COLORS['grey']), x, y); y += 40
            comp(out, pill(P['sub'], font(F_MED, 30), (205, 205, 205), (40, 40, 44, 235), 18, 8), x, y)
        if P.get('name'):
            d = Image.new('RGBA', (80, 4), (0, 0, 0, 0)); ImageDraw.Draw(d).line([(0, 2), (60, 2)], fill=acc + (255,), width=3)
            comp(out, d, x, H - 150); comp(out, text_img(P['name'], font(F_SEMI, 34), COLORS['white']), x, H - 130)
        for (sx, sy, sz) in [(1770, 150, 34), (1820, 200, 16), (900, 170, 24)]: comp(out, star(sz, acc), sx, sy, 0.95)
    else:
        tt = add_shadow(title_img(P['title'], 120, acc), 18, 0.55)
        if tt.width > W - 80: tt = tt.resize((W - 80, int(tt.height * (W - 80) / tt.width)), Image.LANCZOS)
        comp(out, tt, W / 2 - tt.width / 2, 1330)
        if P.get('label'):
            lb = pill(P['label'], font(F_SEMI, 36), (14, 14, 14), acc, 26, 12); comp(out, lb, W / 2 - lb.width / 2, 1250)
        if P.get('name'):
            nm = add_shadow(text_img(P['name'], font(F_SUB, 34, 'Medium'), COLORS['white']), 10, 0.6); comp(out, nm, W / 2 - nm.width / 2, H - 160)
    o = rel(P['out']); os.makedirs(os.path.dirname(o), exist_ok=True)
    Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8)).save(o); print('ok:', o)

if __name__ == '__main__':
    if sys.argv[1] == 'scan': scan(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'make': make(sys.argv[2])
