"""Draw captions, cursor, clicks and widgets on the captured frames, build
the rain soundtrack from the same timeline, and encode the mp4.

usage: python3 compose.py <frames dir> <out.mp4> [first last]
"""
import json, subprocess, sys, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
WEB = HERE.parent / 'web'
TL = json.load(open(HERE / 'timeline.json'))
FPS, FR = TL['fps'], TL['frames']
src, out = Path(sys.argv[1]), Path(sys.argv[2])
first, last = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, len(FR) - 1)
FB = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FR_ = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
f_cap, f_sub, f_lab, f_val = (ImageFont.truetype(FB, 56, index=0), ImageFont.truetype(FR_, 34, index=0),
                              ImageFont.truetype(FB, 30, index=0), ImageFont.truetype(FR_, 30, index=0))
ACC = (120, 200, 255)


def sm(x):
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)


def caption(d, F):
    if not F['caption']:
        return
    main, sub = F['caption']
    a = sm(F['capT'][0] / .35) * sm(F['capT'][1] / .35)
    if a <= 0:
        return
    W = 1920
    bw = d.textlength(main, font=f_cap)
    sw_ = d.textlength(sub, font=f_sub) if sub else 0
    w = max(bw, sw_) + 90
    h = 104 + (52 if sub else 0)
    x0, y0 = (W - w) / 2, 1080 - 70 - h + (1 - a) * 18
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], 26, fill=(8, 10, 16, int(170 * a)))
    if sub:
        d.text((W / 2, y0 + 44), sub, font=f_sub, fill=(170, 205, 255, int(255 * a)), anchor='mm')
        d.text((W / 2, y0 + 104), main, font=f_cap, fill=(255, 255, 255, int(255 * a)), anchor='mm')
    else:
        d.text((W / 2, y0 + h / 2), main, font=f_cap, fill=(255, 255, 255, int(255 * a)), anchor='mm')


def widget(d, F):
    wd = F['widget']
    if not wd:
        return
    if wd[0] == 'slider':
        _, label, v, val = wd
        x, y, w = TL['sl']
        d.rounded_rectangle([x - 34, y - 70, x + w + 170, y + 78], 22, fill=(8, 10, 16, 175))
        d.text((x, y - 30), label, font=f_lab, fill=(255, 255, 255, 255), anchor='lm')
        d.rounded_rectangle([x, y + 34, x + w, y + 46], 6, fill=(255, 255, 255, 70))
        kx = x + w * min(max(v, 0), 1)
        d.rounded_rectangle([x, y + 34, kx, y + 46], 6, fill=ACC + (255,))
        d.ellipse([kx - 17, y + 23, kx + 17, y + 57], fill=(255, 255, 255, 255))
        d.text((x + w + 36, y + 40), val, font=f_val, fill=(255, 255, 255, 230), anchor='lm')
    else:
        sel = wd[1]
        x, y = TL['sw']
        n = len(TL['swatches'])
        d.rounded_rectangle([x - 50, y - 56, x + 70 * (n - 1) + 50, y + 56], 24, fill=(8, 10, 16, 175))
        for k, hx in enumerate(TL['swatches']):
            c = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
            cx = x + 70 * k
            if k == sel:
                d.ellipse([cx - 31, y - 31, cx + 31, y + 31], outline=(255, 255, 255, 255), width=4)
            d.ellipse([cx - 22, y - 22, cx + 22, y + 22], fill=c + (255,))


ARROW = [(0, 0), (0, 34), (9, 26), (15, 40), (21, 37), (15, 24), (27, 24)]


def cursor(img, d, F):
    if not F['cursor']:
        return
    x, y = F['cursor']
    for p in F['clicks']:
        q = p / .45
        r = 12 + 58 * q
        d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255, int(230 * (1 - q))), width=5)
    s = 1.5
    pts = [(x + px * s, y + py * s) for px, py in ARROW]
    sh = Image.new('RGBA', img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).polygon([(px + 3, py + 4) for px, py in pts], fill=(0, 0, 0, 120))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(3)))
    d.polygon(pts, fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=2)


tmp = out.parent / (out.stem + '_frames')
tmp.mkdir(exist_ok=True)
for i in range(first, last + 1):
    F = FR[i]
    base = Image.open(src / f'f{i:04d}.jpg').convert('RGBA')
    ov = Image.new('RGBA', base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    widget(d, F)
    caption(d, F)
    base.alpha_composite(ov)
    d2 = ImageDraw.Draw(base)
    cursor(base, d2, F)
    base.convert('RGB').save(tmp / f'o{i:04d}.jpg', quality=93)

# ---------------------------------------------------------------- sound
SR = 48000
meta = json.load(open(WEB / 'audio.json'))
def loop(name, n):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(WEB / f'{name}.mp3'), '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
                         check=True, capture_output=True).stdout
    x = np.frombuffer(raw, np.float32).reshape(-1, 2)
    s, L = int(meta[name]['start'] * SR), int(meta[name]['len'] * SR)
    x = x[s:s + L]
    off = np.random.default_rng(len(name)).integers(0, L)
    return np.tile(np.roll(x, -off, 0), (n // L + 2, 1))[:n]
n = int((last - first + 1) / FPS * SR)
t = np.arange(n) / SR + first / FPS
ra = np.interp(t, [F['t'] for F in FR], [F['ra'] for F in FR])
cl = lambda v: np.clip(v, 0, 1)
w = {'rain_light': cl(1 - (ra - .2) / .35), 'rain_mid': cl(1 - np.abs(ra - .5) / .35), 'rain_heavy': cl((ra - .55) / .35)}
tot = sum(w.values()) + 1e-6
amp = .35 + .65 * ra
mix = sum(loop(k, n) * (amp * np.sqrt(w[k] / tot))[:, None] for k in w)
# the security camera hears through a cheap mic
cc = np.interp(t, [F['t'] for F in FR], [1.0 if F['mode'] == 2 else 0.0 for F in FR])
cc = np.convolve(cc, np.ones(2400) / 2400, mode='same')
band = sosfilt(butter(4, [300, 3400], 'bandpass', fs=SR, output='sos'), mix, axis=0)
mix = mix * (1 - cc[:, None]) + band * 1.6 * cc[:, None]
fade = np.minimum(1, np.minimum(np.arange(n) / (1.0 * SR), (n - np.arange(n)) / (1.5 * SR)))
mix *= fade[:, None] * .9
wav = out.parent / (out.stem + '.wav')
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', str(wav)],
               input=mix.astype(np.float32).tobytes(), check=True)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS), '-start_number', str(first), '-i', str(tmp / 'o%04d.jpg'),
                '-i', str(wav), '-c:v', 'libx264', '-profile:v', 'high', '-preset', 'slow', '-crf', '19', '-pix_fmt', 'yuv420p',
                '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', '-shortest', str(out)], check=True)
print('wrote', out)
