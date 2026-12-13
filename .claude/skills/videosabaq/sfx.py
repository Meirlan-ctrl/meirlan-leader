"""Видеосабақ дыбыстары: карточкалар шыққанда жұмсақ whoosh, pop, tick, ding. lesson.py render өзі шақырады.
Автор: @meirlan.leader"""
import numpy as np, json, wave
SR=48000
rng=np.random.default_rng(5)
out=None
def put(t,sig):
    i=int(max(0,t)*SR); n=min(len(sig),len(out)-i)
    if n>0: out[i:i+n]+=sig[:n]
def bandnoise(d,lo,hi):
    n=int(SR*d); x=rng.standard_normal(n); X=np.fft.rfft(x); f=np.fft.rfftfreq(n,1/SR); X[(f<lo)|(f>hi)]=0
    x=np.fft.irfft(X,n); return (x/np.abs(x).max()).astype(np.float32)
def whoosh(d=0.6,amp=0.09,rev=False):
    x=bandnoise(d,250,5000); u=np.linspace(0,1,len(x))
    env=(u**1.6)*np.exp(-((u-0.8)/0.18)**2*0.6) if not rev else ((1-u)**1.6)*np.exp(-((u-0.2)/0.18)**2*0.6)
    env=env/env.max(); return x*env*amp
def pop(f0=900,amp=0.08,d=0.12):
    t=np.arange(int(SR*d))/SR; f=f0*(1+0.6*np.exp(-t*60))
    s=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*38)*np.clip(t/0.002,0,1)
    return (s*amp).astype(np.float32)
def tick(amp=0.045):
    t=np.arange(int(SR*0.025))/SR; s=np.sin(2*np.pi*2400*t)*np.exp(-t*260)
    return (s*amp).astype(np.float32)
def ding(f0=1318,amp=0.05,d=1.2):
    t=np.arange(int(SR*d))/SR
    s=np.sin(2*np.pi*f0*t)+0.4*np.sin(2*np.pi*f0*2.01*t)+0.15*np.sin(2*np.pi*f0*3*t)
    return (s*np.exp(-t*4.5)*np.clip(t/0.004,0,1)*amp/1.55).astype(np.float32)
def soft_whoosh(d=0.9,amp=0.06,rev=False,f0=260,f1=1100):
    """gentle airy whoosh: noise through a sliding soft band-pass, hann-ish envelope, warm low layer"""
    n=int(SR*d); x=rng.standard_normal(n+2048).astype(np.float32)
    N=1024; hop=256; win=np.hanning(N).astype(np.float32); out=np.zeros(n+2048,np.float32); wsum=np.zeros_like(out)
    fr=np.fft.rfftfreq(N,1/SR)
    for i in range(0,n,hop):
        u=i/n; u=1-u if rev else u
        p=np.sin(np.pi*min(1,u*1.15))**2   # band sweeps up then back
        fc=f0+(f1-f0)*p
        g=np.exp(-0.5*(np.log(np.maximum(fr,1)/fc)/0.55)**2)
        X=np.fft.rfft(x[i:i+N]*win)*g
        out[i:i+N]+=np.fft.irfft(X,N)*win; wsum[i:i+N]+=win**2
    y=out[:n]/np.maximum(wsum[:n],1e-3)
    u=np.linspace(0,1,n); pk=0.62 if not rev else 0.38
    env=np.where(u<pk,np.sin(np.pi/2*u/pk)**2,np.cos(np.pi/2*(u-pk)/(1-pk))**1.5)
    y=y*env; y=y/np.abs(y).max()
    t=np.arange(n)/SR; low=np.sin(2*np.pi*np.cumsum(np.linspace(90,140,n))/SR)*env*0.25
    return ((y*0.85+low)*amp).astype(np.float32)
def swish(amp=0.06): return soft_whoosh(0.45,amp*0.8,f0=380,f1=1500)

def make(E, DUR, path):
  global out
  out=np.zeros(int(SR*(DUR+2)),np.float32)
  for e in E:
      s,en=e['s'],e['e']; k=e['type']
      if e.get('pip'):
          put(s-0.45,soft_whoosh(0.95,0.055)); put(en-0.1,soft_whoosh(0.95,0.05,rev=True,f0=240,f1=950))
          c=s+0.35; put(c+0.05,pop(700,0.07))
          if k=='topic':
              put(c+0.32,pop(1000,0.05))
              ca=e.get('chips_at') or c+0.9
              for i in range(len(e.get('chips',[]))): put(ca+0.35*i,pop(1200+120*i,0.055))
          elif k=='list':
              put(c+0.32,pop(1000,0.05))
              ats=e.get('ats') or [c+0.8+0.45*i for i in range(len(e['rows']))]
              for i,a in enumerate(ats): put(a,pop(1050+90*i,0.055))
          elif k=='quote':
              put(c+0.2,pop(1000,0.05)); put(c+0.5,swish(0.04))
              nw=len(e['text'].split())
              for i in range(nw):
                  if i%2==0: put(c+0.45+0.09*i,tick(0.025))
          elif k=='compare':
              put(c+0.1,pop(1000,0.05))
              for i in range(len(e['lr'])): put(c+0.6+0.35*i,pop(700,0.045))
              ra=(e.get('right_at') or c+1.2+0.35*len(e['lr']))
              put(ra-0.1,swish(0.05)); put(ra+0.1,ding(1318,0.035))
              for i in range(len(e['rr'])): put(ra+0.4+0.35*i,pop(1150+90*i,0.05))
          elif k=='timeline':
              put(c+0.32,pop(1000,0.05))
              ats=e.get('ats') or [c+0.9+0.6*i for i in range(len(e['steps']))]
              for i,a in enumerate(ats): put(a,pop(1000+110*i,0.055))
          elif k=='counter':
              st=c+0.35; v=e['value']; steps=min(v,16)
              # ticks follow eased counting
              for j in range(1,steps+1):
                  q=j/steps; tt=np.arccos(1-2*q)/np.pi*2.0   # inverse of ease_io
                  put(st+tt,tick(0.04))
              put(st+2.0,ding(1318,0.05))
              if e.get('side'): put(c+2.6,pop(900,0.06))
      elif k=='side':
          put(s-0.1,swish(0.06)); put(s+0.15,pop(900,0.06)); put(s+0.28,pop(1200,0.045))
      elif k=='plate':
          put(s-0.1,swish(0.05))
          for i in range(5): put(s+0.18+0.14*i,pop(800+150*i,0.045))
  out=out[:int(SR*DUR)]; st=np.stack([out,out],1)
  w=wave.open(path,'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
  w.writeframes((np.clip(st,-1,1)*32767).astype(np.int16).tobytes()); w.close()
  print('sfx ok', float(np.abs(out).max()))
