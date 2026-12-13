"""Бет пен адамды табу (MediaPipe): бет жолы, адам маскасы, бет мимикасы.
Модельдер setup.sh кезінде .models/ ішіне жүктеледі. Автор: @meirlan.leader"""
import os, json, math, urllib.request
import numpy as np, cv2
from common import MODELS, probe, reader, rel

URLS = {
    'face_detector.tflite': 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
    'selfie_multiclass.tflite': 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite',
    'face_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
}

def ensure_models():
    os.makedirs(MODELS, exist_ok=True)
    for name, url in URLS.items():
        p = os.path.join(MODELS, name)
        if not os.path.exists(p) or os.path.getsize(p) < 1000:
            print('жүктеу:', name, flush=True)
            urllib.request.urlretrieve(url, p + '.part'); os.replace(p + '.part', p)

class Vision:
    def __init__(self, landmarks=False):
        ensure_models()
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        self.mp = mp
        self.det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(MODELS, 'face_detector.tflite')), min_detection_confidence=0.5))
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(MODELS, 'selfie_multiclass.tflite')), output_confidence_masks=True))
        self.lm = None
        import atexit; atexit.register(self.close)
        if landmarks:
            self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=os.path.join(MODELS, 'face_landmarker.task')),
                output_face_blendshapes=True, num_faces=1))

    def close(self):
        for k in ('det', 'seg', 'lm'):
            o = getattr(self, k, None)
            if o is not None:
                try: o.close()
                except Exception: pass
                setattr(self, k, None)

    def _img(self, rgb): return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def face(self, rgb):
        """ең үлкен бет: (x0, y0, x1, y1) пиксельмен немесе None"""
        r = self.det.detect(self._img(rgb))
        if not r.detections: return None
        b = max(r.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height).bounding_box
        return (b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height)

    def person(self, rgb, soft=1.2):
        """адам маскасы 0..1 (float32, кадр өлшемімен)"""
        r = self.seg.segment(self._img(rgb))
        a = 1.0 - r.confidence_masks[0].numpy_view().astype(np.float32)
        if a.ndim == 3: a = a[..., 0]
        h, w = rgb.shape[:2]
        if a.shape != (h, w): a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        if soft: a = cv2.GaussianBlur(a, (0, 0), soft)
        return np.clip((a - 0.15) / 0.7, 0, 1).astype(np.float32)

    def expression(self, rgb):
        """күлкі, ауыз ашықтығы, көз жұму, бас қисаюы (градус)"""
        r = self.lm.detect(self._img(rgb))
        if not r.face_landmarks: return None
        bs = {c.category_name: c.score for c in r.face_blendshapes[0]}
        lm = r.face_landmarks[0]; h, w = rgb.shape[:2]
        roll = math.degrees(math.atan2((lm[263].y - lm[33].y) * h, (lm[263].x - lm[33].x) * w))
        return dict(smile=(bs['mouthSmileLeft'] + bs['mouthSmileRight']) / 2, jaw=bs['jawOpen'],
                    blink=max(bs['eyeBlinkLeft'], bs['eyeBlinkRight']), roll=roll,
                    eyes=((lm[33].x + lm[263].x) / 2 * w, (lm[33].y + lm[263].y) / 2 * h))

def track(video, out_json, step=0.2, width=540):
    """бүкіл видео бойы беттің орнын жазу (бастапқы видео координатасында)"""
    info = probe(video); sc = info['w'] / width; h = int(round(info['h'] / sc / 2) * 2)
    v = Vision(); rows = []
    for i, f in enumerate(reader(video, width, h, 1 / step)):
        b = v.face(f)
        rows.append([round(i * step, 3)] + ([round(x * sc, 1) for x in b] if b else [None] * 4))
    json.dump(dict(w=info['w'], h=info['h'], step=step, rows=rows), open(rel(out_json), 'w'))
    return rows

class Track:
    """бет траекториясы: тегістелген ортасы (cx), бас төбесі (top), бет биіктігі (fh)"""
    def __init__(self, path, smooth=0.8):
        j = json.load(open(rel(path))); rows = [r for r in j['rows'] if r[1] is not None]
        self.W, self.H = j['w'], j['h']
        if not rows:
            rows = [[0, self.W * 0.4, self.H * 0.25, self.W * 0.6, self.H * 0.4]]
        t = np.array([r[0] for r in rows]); x0, y0, x1, y1 = (np.array([r[k] for r in rows]) for k in range(1, 5))
        fh = y1 - y0
        self.T = np.arange(0, max(t[-1], 0.1) + 1, 0.04)
        def sm(v, sig):
            v = np.interp(self.T, t, v); s = max(1, int(sig / 0.04)); k = np.arange(-3 * s, 3 * s + 1)
            g = np.exp(-k ** 2 / (2 * s * s)); g /= g.sum()
            return np.convolve(np.pad(v, (len(k) // 2, len(k) // 2), mode='edge'), g, mode='valid')
        self.cx = sm((x0 + x1) / 2, smooth); self.top = sm(y0 - 0.45 * fh, smooth * 1.4); self.fh = sm(fh, smooth * 1.4)
    def at(self, t):
        return (float(np.interp(t, self.T, self.cx)), float(np.interp(t, self.T, self.top)), float(np.interp(t, self.T, self.fh)))

if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'models': ensure_models(); print('ok')
    elif sys.argv[1] == 'track': track(sys.argv[2], sys.argv[3]); print('ok')
