"""Дыбыс: анимация эффектілері (синтез), фон музыкасы (синтез, авторлық құқықсыз), дауыспен араластыру.
Барлық дыбыс осы жерде генерацияланады — ешкімнің музыкасы қолданылмайды. Автор: @meirlan.leader"""
import subprocess, wave
import numpy as np
from common import rel

SR = 44100
_rng = np.random.default_rng(11)

def _t(d): return np.arange(int(SR * d)) / SR

def bandnoise(d, f_center, width=0.6):
    n = int(SR * d); x = _rng.standard_normal(n); X = np.fft.rfft(x); fr = np.fft.rfftfreq(n, 1 / SR)
    X *= np.exp(-0.5 * (np.log(np.maximum(fr, 1) / f_center) / width) ** 2)
    x = np.fft.irfft(X, n); return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)

def soft_whoosh(d=0.9, amp=0.5, rev=False, f0=260, f1=1100):
    """жұмсақ, ауалы whoosh: сырғымалы жолақ сүзгісі + тегіс қабық"""
    n = int(SR * d); x = _rng.standard_normal(n + 2048).astype(np.float32)
    N, hop = 1024, 256; win = np.hanning(N).astype(np.float32)
    out = np.zeros(n + 2048, np.float32); ws = np.zeros_like(out); fr = np.fft.rfftfreq(N, 1 / SR)
    for i in range(0, n, hop):
        u = i / n; u = 1 - u if rev else u
        fc = f0 + (f1 - f0) * np.sin(np.pi * min(1, u * 1.15)) ** 2
        g = np.exp(-0.5 * (np.log(np.maximum(fr, 1) / fc) / 0.55) ** 2)
        out[i:i + N] += np.fft.irfft(np.fft.rfft(x[i:i + N] * win) * g, N) * win; ws[i:i + N] += win ** 2
    y = out[:n] / np.maximum(ws[:n], 1e-3)
    u = np.linspace(0, 1, n); pk = 0.38 if rev else 0.62
    env = np.where(u < pk, np.sin(np.pi / 2 * np.clip(u / pk, 0, 1)) ** 2, np.cos(np.pi / 2 * np.clip((u - pk) / (1 - pk), 0, 1)) ** 1.5)
    y = y * env; y /= np.abs(y).max() + 1e-9
    low = np.sin(2 * np.pi * np.cumsum(np.linspace(90, 140, n)) / SR) * env * 0.25
    return ((y * 0.85 + low) * amp).astype(np.float32)

def pop(f0=900, amp=0.5, d=0.12):
    t = _t(d); f = f0 * (1 + 0.6 * np.exp(-t * 60))
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 38) * np.clip(t / 0.002, 0, 1) * amp).astype(np.float32)

def tick(amp=0.35):
    t = _t(0.025); return (np.sin(2 * np.pi * 2400 * t) * np.exp(-t * 260) * amp).astype(np.float32)

def ding(f0=1318, amp=0.4, d=1.2):
    t = _t(d); s = np.sin(2 * np.pi * f0 * t) + 0.4 * np.sin(2 * np.pi * f0 * 2.01 * t) + 0.15 * np.sin(2 * np.pi * f0 * 3 * t)
    return (s * np.exp(-t * 4.5) * np.clip(t / 0.004, 0, 1) * amp / 1.55).astype(np.float32)

def impact(amp=0.6):
    t = _t(0.9); f = 45 + 70 * np.exp(-t * 18)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 5)
    air = bandnoise(0.9, 3000, 1.0) * np.exp(-t * 9) * 0.3
    return ((body + air) * amp).astype(np.float32)

def riser(d=1.0, amp=0.35):
    t = _t(d); x = bandnoise(d, 2500, 1.2) * (t / d) ** 2
    return (x * amp).astype(np.float32)

SFX = {
    'whoosh': lambda a: soft_whoosh(0.9, 0.5 * a), 'whoosh_out': lambda a: soft_whoosh(0.9, 0.45 * a, rev=True, f0=240, f1=950),
    'swish': lambda a: soft_whoosh(0.45, 0.4 * a, f0=380, f1=1500), 'pop': lambda a: pop(900, 0.5 * a),
    'pop_hi': lambda a: pop(1250, 0.45 * a), 'pop_lo': lambda a: pop(700, 0.5 * a), 'tick': lambda a: tick(0.3 * a),
    'ding': lambda a: ding(1318, 0.4 * a), 'impact': lambda a: impact(0.6 * a), 'riser': lambda a: riser(1.0, 0.35 * a),
}

def sfx_track(events, dur):
    """events: [[t, 'түрі', күші=1.0], ...]"""
    out = np.zeros(int(SR * (dur + 2)), np.float32)
    for ev in events:
        t, kind = ev[0], ev[1]; a = ev[2] if len(ev) > 2 else 1.0
        s = SFX[kind](a); i = int(max(0, t) * SR); n = min(len(s), len(out) - i)
        if n > 0: out[i:i + n] += s[:n]
    return out[:int(SR * dur)]

# ---------------------------------------------------------------- music
def _saw(f, d, amp):
    t = _t(d); s = np.zeros_like(t)
    for det in (1.0, 1.006, 0.994):
        for k in range(1, 8): s += np.sin(2 * np.pi * f * det * k * t + k) / k / (1 if det == 1 else 2)
    a = np.minimum(1, t / 0.02) * np.minimum(1, (d - t) / 0.05)
    return (s * a * amp).astype(np.float32)

def _lp(x, fc):
    X = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1 / SR); X *= 1 / (1 + (fr / fc) ** 4)
    return np.fft.irfft(X, len(x)).astype(np.float32)

def music(dur, style='energy', bpm=None):
    """style: 'energy' — серпінді электронды бит; 'calm' — жұмсақ фон (сабақтарға)"""
    bpm = bpm or (124 if style == 'energy' else 90); beat = 60 / bpm; n = int(SR * (dur + 1))
    mf = lambda m: 440 * 2 ** ((m - 69) / 12)
    prog = [(57, [57, 60, 64]), (53, [53, 57, 60]), (48, [48, 52, 55]), (55, [55, 59, 62])]
    pad = np.zeros(n, np.float32); bass = np.zeros(n, np.float32); arp = np.zeros(n, np.float32); dr = np.zeros(n, np.float32)
    def put(buf, t, s):
        i = int(t * SR); m = min(len(s), len(buf) - i)
        if m > 0: buf[i:i + m] += s[:m]
    bar = 4 * beat
    for b in range(int(dur / bar) + 1):
        r, ch = prog[b % 4]; t0 = b * bar
        for m in ch: put(pad, t0, _saw(mf(m + 12), bar, 0.05))
        if style == 'energy':
            for k in range(8): put(bass, t0 + k * beat / 2, _saw(mf(r - 12), beat / 2 * (0.8 if k % 2 else 0.5), 0.15))
            if b >= 2:
                for k in range(16):
                    t = _t(beat / 4); put(arp, t0 + k * beat / 4, (np.sin(2 * np.pi * mf(ch[k % 3] + 24) * t) * np.exp(-t * 14) * 0.07).astype(np.float32))
        else:
            put(bass, t0, _saw(mf(r - 12), bar, 0.08))
            for k in range(8):
                t = _t(beat); put(arp, t0 + k * beat / 2, (np.sin(2 * np.pi * mf(ch[k % 3] + 12) * t) * np.exp(-t * 4) * 0.05).astype(np.float32))
    pad = _lp(pad, 2500 if style == 'energy' else 1400); bass = _lp(bass, 400)
    if style == 'energy':
        for i in range(int(dur / beat) + 1):
            t = i * beat; tt = _t(0.35); f = 48 + 110 * np.exp(-tt * 28)
            put(dr, t, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 9) * 0.9).astype(np.float32))
            if i % 2: put(dr, t, (bandnoise(0.25, 2500, 0.7) * np.exp(-_t(0.25) * 18) * 0.35).astype(np.float32))
            for q, a in ((0.5, 0.09), (0, 0.04), (0.25, 0.04), (0.75, 0.04)):
                hh = np.diff(np.concatenate([[0], _rng.standard_normal(int(SR * 0.05))])); hh /= np.abs(hh).max()
                put(dr, t + beat * q, (hh * np.exp(-_t(0.05) * 70) * a).astype(np.float32))
    tt = np.arange(n) / SR; ph = (tt % beat) / beat
    pump = 0.35 + 0.65 * np.clip(ph / 0.45, 0, 1) ** 0.8 if style == 'energy' else 1.0
    mus = pad * pump + bass + arp * pump * 0.8 + dr * 0.9
    mus = mus[:int(SR * dur)]; f = int(SR * 0.8); mus[:f] *= np.linspace(0.3, 1, f); mus[-f:] *= np.linspace(1, 0, f)
    return mus / (np.abs(mus).max() + 1e-9)

# ---------------------------------------------------------------- mix
def load_voice(video, dur):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-i', rel(video), '-ac', '1', '-ar', str(SR),
                        '-af', 'highpass=f=70,acompressor=threshold=-20dB:ratio=3,loudnorm=I=-16:TP=-1.5', '-f', 's16le', '-'], stdout=subprocess.PIPE)
    v = np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768
    L = int(SR * dur); return v[:L] if len(v) >= L else np.pad(v, (0, L - len(v)))

def mix(video, out_wav, dur, events=(), music_style=None, music_level=0.16, sfx_level=0.6):
    """дауыс + эффектілер + (қаласаңыз) музыка, дауыс шыққанда музыка өзі басылады"""
    v = load_voice(video, dur); L = len(v); m = v.copy()
    if events: m += sfx_track(events, dur)[:L] * sfx_level
    if music_style:
        mus = music(dur, music_style)[:L]
        blk = int(SR * 0.05); e = np.sqrt(np.convolve(v ** 2, np.ones(blk) / blk, 'same'))
        act = np.convolve(np.clip(e / 0.02, 0, 1), np.ones(int(SR * 0.15)) / int(SR * 0.15), 'same')
        m += mus * music_level * (1 - 0.45 * act)
    m = m / max(1.0, np.abs(m).max() / 0.95)
    w = wave.open(rel(out_wav), 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((np.clip(np.stack([m, m], 1), -1, 1) * 32767).astype(np.int16).tobytes()); w.close()
    return out_wav
