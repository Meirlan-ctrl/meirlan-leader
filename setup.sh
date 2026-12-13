#!/usr/bin/env bash
# Монтаж ортасын орнату (бұлттағы Claude Code үшін). Бір рет, 3–5 минут.
# Қолдану:  bash setup.sh          Тексеру:  bash setup.sh check
# Автор: @meirlan.leader
set -e
VENV=/opt/ml
PY=$VENV/bin/python
cd "$(dirname "$0")"

check() {
  ok=1
  command -v ffmpeg >/dev/null || { echo "✗ ffmpeg жоқ"; ok=0; }
  [ -x $PY ] && $PY -c "import numpy, cv2, PIL, mediapipe, faster_whisper" 2>/dev/null || { echo "✗ Python кітапханалары жоқ"; ok=0; }
  for m in face_detector.tflite selfie_multiclass.tflite face_landmarker.task; do
    [ -s .models/$m ] || { echo "✗ модель жоқ: $m"; ok=0; }
  done
  [ $ok = 1 ] && echo "✓ бәрі дайын" || { echo "→ bash setup.sh"; return 1; }
}
[ "$1" = check ] && { check; exit $?; }

echo "1/4 ffmpeg және шрифттер…"
if ! command -v ffmpeg >/dev/null || [ ! -f /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf ]; then
  (apt-get update -qq && apt-get install -y -qq ffmpeg fonts-dejavu-core libegl1 libgles2 >/dev/null) || echo "  (apt орындалмады — ffmpeg бар болса, жалғаса береміз)"
fi

echo "2/4 Python 3.12 ортасы ($VENV)…"
command -v uv >/dev/null || pip install -q uv || python3 -m pip install -q --break-system-packages uv
export PATH="$HOME/.local/bin:$PATH"
[ -x $PY ] || uv venv -q --python 3.12 $VENV

echo "3/4 кітапханалар…"
uv pip install -q --python $PY numpy opencv-python-headless pillow mediapipe faster-whisper gdown fonttools

echo "4/4 модельдер…"
$PY tools/vision.py models
$PY -c "from faster_whisper import WhisperModel; WhisperModel('mobiuslabsgmbh/faster-whisper-large-v3-turbo', device='cpu', compute_type='int8')" \
  && echo "  сөйлеуді тану моделі: ok" || echo "  (сөйлеуді тану моделі кейін, бірінші қолданғанда жүктеледі)"
check
