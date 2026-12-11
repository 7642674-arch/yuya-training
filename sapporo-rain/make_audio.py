"""Turn the CC0 rain recordings in src/audio into seamless loops for the page.

Source: "Rain (loopable)" on OpenGameArt (CC0),
https://opengameart.org/content/rain-loopable  (files 4, 3, 2 -> light, mid, heavy)

Each loop is levelled to the same loudness, its end is crossfaded into its
start so it repeats without a seam, and PAD seconds of the loop's own
continuation are added on both sides. The page loops between PAD and PAD+L,
so encoder padding at the file edges never reaches the speakers.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SR, PAD, XF = 44100, 0.25, 2.0

def load(p):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(p), '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)

meta = {}
for name in ['rain_light', 'rain_mid', 'rain_heavy']:
    x = load(ROOT / 'src/audio' / f'{name}.ogg')
    x -= x.mean(0)
    n, xf = len(x), int(XF * SR)
    L = n - xf
    # equal-power crossfade of the tail into the head
    w = np.sin(np.linspace(0, np.pi / 2, xf))[:, None]
    loop = x[:L].copy()
    loop[:xf] = x[:xf] * w + x[L:] * np.cos(np.linspace(0, np.pi / 2, xf))[:, None]
    rms = np.sqrt((loop ** 2).mean())
    loop *= 0.1 / rms                                    # same loudness for all three
    peak = np.abs(loop).max()
    if peak > 0.98:
        loop *= 0.98 / peak
    p = int(PAD * SR)
    out = np.concatenate([loop[-p:], loop, loop[:p]])
    wav = (np.clip(out, -1, 1) * 32767).astype('<i2').tobytes()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', str(SR), '-ac', '2', '-i', '-',
                    '-c:a', 'libmp3lame', '-b:a', '128k', str(ROOT / 'web' / f'{name}.mp3')], input=wav, check=True)
    meta[name] = {'start': PAD, 'len': round(L / SR, 4)}
    print(name, f'{L / SR:.1f}s', f'gain {0.1 / rms:.2f}')
(ROOT / 'web' / 'audio.json').write_text(json.dumps(meta))
