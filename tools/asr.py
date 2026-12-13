"""Сөйлеуді мәтінге айналдыру (faster-whisper), сөздердің уақытымен.
Қолдану:  python tools/asr.py <видео> <шығыс.json> [тіл=kk]
Шығыс: {"segments": [[s, e, "мәтін"], ...], "words": [[s, e, "сөз"], ...]}  + қатар .txt файл
Автор: @meirlan.leader"""
import sys, json, subprocess
import numpy as np
from common import rel

MODEL = 'mobiuslabsgmbh/faster-whisper-large-v3-turbo'

def load_audio(path, sr=16000):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-i', rel(path), '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'], stdout=subprocess.PIPE)
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768

def transcribe(video, out, lang='kk'):
    from faster_whisper import WhisperModel
    m = WhisperModel(MODEL, device='cpu', compute_type='int8', cpu_threads=0)
    segs, _ = m.transcribe(load_audio(video), language=lang, beam_size=5, vad_filter=True, word_timestamps=True)
    S, Wd = [], []
    with open(rel(out).rsplit('.', 1)[0] + '.txt', 'w', encoding='utf-8') as txt:
        for s in segs:
            S.append([round(s.start, 2), round(s.end, 2), s.text.strip()])
            txt.write('%d [%05.1f–%05.1f] %s\n' % (len(S), s.start, s.end, s.text.strip())); txt.flush()
            for w in (s.words or []):
                Wd.append([round(w.start, 2), round(w.end, 2), w.word.strip()])
    json.dump(dict(segments=S, words=Wd), open(rel(out), 'w', encoding='utf-8'), ensure_ascii=False)
    print('ok', len(S), 'сегмент,', len(Wd), 'сөз')

if __name__ == '__main__':
    transcribe(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'kk')
