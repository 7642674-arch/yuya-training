"""Storyboard for the feature video: one state per frame.

Writes timeline.json: what the page should show on each frame (lamps, orb,
rain, camera, mode) and what is drawn on top (caption, cursor, clicks,
slider and colour widgets). capture.js plays the first part into the page,
compose.py draws the second part and adds the rain recording.
"""
import json, math

FPS = 30
K = 1920 / 2048                     # photo px -> video px at rest
LAMP = {n: i for i, n in enumerate(['bulb', 'street', 'neon', 'tube', 'led_tall', 'led_mid', 'led_right', 'alley', 'standsign'])}
LPOS = {'bulb': (217, 485), 'street': (614, 189), 'neon': (648, 548), 'tube': (1073, 588), 'led_tall': (1800, 305)}
SW = [('#9fd0ff', (.62, .82, 1)), ('#ff4fa0', (1, .31, .63)), ('#ffb040', (1, .69, .25)), ('#4dffa6', (.3, 1, .65)), ('#a77bff', (.65, .48, 1))]
SW_X, SW_Y = 1460, 90               # colour palette, top right
SL_X, SL_Y, SL_W = 90, 110, 520     # slider widget, top left
T_END = 43.0

def sm(x):
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)

def ramp(t, t0, t1, a, b):
    return a + (b - a) * sm((t - t0) / (t1 - t0))

CAPTIONS = [
    (0.0, 3.2, 'Gemini の写真1枚が、ブラウザの中で動く', '雨の札幌駅前'),
    (3.2, 11.0, '灯りはクリックで、1つずつ消せる', None),
    (11.0, 18.0, '光の玉を置いて、色も変えられる', None),
    (18.0, 23.0, '明るさも、大きさも、スライダーで', None),
    (23.0, 29.5, '雨の量も、雨の音も変えられる', '雨音は本物の録音'),
    (29.5, 36.5, '写真の中を、歩ける', None),
    (36.5, 40.0, '防犯カメラ風にも', None),
    (40.0, T_END, 'Gemini × Claude Code で作りました', None),
]
LAMP_CLICKS = [(4.0, 'neon', False), (5.2, 'street', False), (6.4, 'tube', False),
               (7.6, 'led_tall', False), (8.8, 'bulb', False), (10.0, 'neon', True)]
SW_CLICKS = [(13.0, 1), (14.4, 2), (15.8, 3), (17.2, 1)]
ORB_AT = (11.6, (900, 760))

# cursor waypoints: (time it arrives, x, y, clicks there)
WP = [(3.3, 1300, 900, False)]
for t, n, _ in LAMP_CLICKS:
    x, y = LPOS[n]
    WP.append((t, x * K, y * K, True))
WP.append((ORB_AT[0], *ORB_AT[1], True))
for t, k in SW_CLICKS:
    WP.append((t, SW_X + k * 70, SW_Y, True))
# slider drags: brightness 18.6-20.6, distance 21.0-22.6
WP += [(18.5, SL_X + SL_W * (6 / 30), SL_Y + 40, False), (20.6, SL_X + SL_W * (22 / 30), SL_Y + 40, False),
       (21.0, SL_X + SL_W * (6 - 1.5) / 23.5, SL_Y + 40, False), (22.6, SL_X + SL_W * (2.6 - 1.5) / 23.5, SL_Y + 40, False),
       (23.4, SL_X + SL_W * .55, SL_Y + 40, False), (24.8, SL_X + SL_W * .1, SL_Y + 40, False),
       (25.6, SL_X + SL_W * .1, SL_Y + 40, False), (28.0, SL_X + SL_W * 1.0, SL_Y + 40, False),
       (28.6, SL_X + SL_W * 1.0, SL_Y + 40, False), (29.4, SL_X + SL_W * .6, SL_Y + 40, False)]
CURSOR_ON = (3.2, 29.6)

def cursor(t):
    if not (CURSOR_ON[0] <= t <= CURSOR_ON[1]):
        return None
    prev = WP[0]
    for w in WP:
        if t <= w[0]:
            # leave the previous point 0.15s after it, arrive 0.25s early
            a = prev[0] + .15
            b = max(a + .05, w[0] - .25)
            f = sm((t - a) / (b - a))
            return (prev[1] + (w[1] - prev[1]) * f, prev[2] + (w[2] - prev[2]) * f)
        prev = w
    return (prev[1], prev[2])

frames = []
n = int(T_END * FPS)
lamps = [True] * 9
orb_col = SW[0][1]
for i in range(n):
    t = i / FPS
    for tc, name, on in LAMP_CLICKS:
        if abs(t - tc) < .5 / FPS:
            lamps[LAMP[name]] = on
    if abs(t - 23.0) < 2.5:                    # everything back on, quickly in turn
        for j, name in enumerate(['street', 'tube', 'led_tall', 'bulb']):
            if t >= 23.0 + j * .18:
                lamps[LAMP[name]] = True
    for tc, k in SW_CLICKS:
        if t >= tc:
            sel = k
    sel = 0
    for tc, k in SW_CLICKS:
        if t >= tc:
            sel = k
    orb_col = SW[sel][1]
    orb = ORB_AT[0] <= t < 23.0
    oi = ramp(t, 18.6, 20.6, 6, 22)
    od = ramp(t, 21.0, 22.6, 6, 2.6)
    ra = .55
    if t >= 23.4:
        ra = ramp(t, 23.4, 24.8, .55, .1)
    if t >= 25.6:
        ra = ramp(t, 25.6, 28.0, .1, 1.0)
    if t >= 28.6:
        ra = ramp(t, 28.6, 29.4, 1.0, .6)
    # camera: walk in, look round a little, come back at the end
    w = ramp(t, 29.6, 35.8, 0, 1) - ramp(t, 40.2, 42.6, 0, 1)
    look = math.sin(max(t - 31.5, 0) * .9) * .07 * sm((t - 31.5) / 1.5) if 31.5 < t < 40.2 else 0
    cam = dict(x=-.5 * w, z=-2.6 * w, y=.03 * math.sin(t * 5.4) * w * (1 if 29.6 < t < 35.8 else 0),
               yaw=.08 * w + look * (1 - ramp(t, 39, 40.2, 0, 1)), pitch=-.03 * w)
    mode = 2 if 36.5 <= t < 40.0 else 1
    cap = next(((a, b, c, d) for a, b, c, d in CAPTIONS if a <= t < b), None)
    clicks = [w_[0] for w_ in WP if w_[3] and 0 <= t - w_[0] < .45]
    widget = None
    if 18.0 <= t < 20.8:
        widget = ('slider', '光の玉の明るさ', (oi - 0) / 30, f'{oi:.0f}')
    elif 20.8 <= t < 23.0:
        widget = ('slider', '光の玉の距離（近いほど大きい）', (od - 1.5) / 23.5, f'{od:.1f} m')
    elif 23.0 <= t < 29.8:
        widget = ('slider', '雨の量', ra, f'{ra * 100:.0f}%')
    elif 12.2 <= t < 18.0:
        widget = ('palette', sel)
    frames.append(dict(t=round(t, 4), lamps=list(lamps), orb=orb, orbCol=orb_col, orbUV=[ORB_AT[1][0] / 1920, ORB_AT[1][1] / 1080],
                       oi=oi, od=od, ra=ra, cam=cam, mode=mode, drift=orb and t > 12,
                       caption=cap[2:] if cap else None, capT=[t - cap[0], cap[1] - t] if cap else None,
                       cursor=cursor(t), clicks=[t - c for c in clicks], widget=widget))
json.dump(dict(fps=FPS, swatches=[s[0] for s in SW], sw=[SW_X, SW_Y], sl=[SL_X, SL_Y, SL_W], frames=frames),
          open('timeline.json', 'w'))
print(len(frames), 'frames')
