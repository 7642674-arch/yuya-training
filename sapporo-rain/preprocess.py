"""Turn one generated photo + "one light off" variants + a depth map into
textures for the relighting page.

  python3 preprocess.py

Inputs  (src/):  original.jpg, depth.jpg, off_<name>.jpg (one per light),
                 optional plate.jpg + plate_depth.jpg (foreground removed)
Outputs (web/):  photo.jpg, light_<name>.png, geo.png, normal.png, meta.json
"""
import json, glob, os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

SRC, OUT = 'src', 'web'
MAX_W = 2048            # texture width served to the page
FOCAL_MM = 35.0         # 35mm-equivalent lens
CAM_H = 0.86            # camera height above the road, metres
os.makedirs(OUT, exist_ok=True)


def to_lin(a):
    a = a / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def load(path, size=None):
    im = Image.open(path).convert('RGB')
    if size and im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im).astype(np.float64)


def lum(a):
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


# ---------------------------------------------------------------- photo
P8 = load(f'{SRC}/original.jpg')
H0, W0 = P8.shape[:2]
scale = min(1.0, MAX_W / W0)
W, H = round(W0 * scale), round(H0 * scale)
P8 = load(f'{SRC}/original.jpg', (W, H))
Pl = to_lin(P8)
Image.fromarray(P8.astype(np.uint8)).save(f'{OUT}/photo.jpg', quality=93)


# ---------------------------------------------------------------- lights
# Where each light sits (photo px at 2048 wide) and how far sideways its glow
# and its reflection on the road may reach. Gemini redraws the whole frame, so
# differences outside that column are redrawing noise, not this light.
HINT = {'led_tall': (1800, 305, 190), 'led_mid': (1245, 468, 150), 'standsign': (629, 756, 150),
        'led_right': (1968, 553, 130), 'alley': (473, 542, 110)}


def light_layer(off_path, hint=None):
    Q8 = load(off_path, (W, H))
    # Gemini may return a smaller image. Compare against the photo taken
    # through the same size, or every sharp edge shows up as "light".
    qs = Image.open(off_path).size
    R8 = P8
    if qs[0] < W0:
        R8 = np.asarray(Image.fromarray(P8.astype(np.uint8)).resize(qs, Image.LANCZOS)
                        .resize((W, H), Image.LANCZOS)).astype(np.float64)
    Rl = to_lin(R8)
    # 1. sub-pixel alignment (skimage; cv2.phaseCorrelate overestimates small shifts)
    shift, _, _ = phase_cross_correlation(lum(R8), lum(Q8), upsample_factor=50)
    Q8 = np.clip(np.stack([ndi.shift(Q8[..., c], shift, order=3, mode='nearest') for c in range(3)], -1), 0, 255)
    Ql = to_lin(Q8)

    # 2. the edit darkens the whole frame a few percent: match colour using the
    #    per-pixel ratio median, measured where this light does not reach
    coarse = ndi.gaussian_filter(lum(Rl) - lum(Ql), 12)
    far = coarse < np.percentile(coarse, 70)
    ok = far & (lum(Ql) > 0.004) & (lum(Rl) < 0.9)
    gain = np.array([np.median(Rl[..., c][ok & (Ql[..., c] > 1e-4)] / Ql[..., c][ok & (Ql[..., c] > 1e-4)]) for c in range(3)])
    Ql = Ql * gain

    # 3. difference in linear light, then drop the scattered speckle that comes
    #    from details being redrawn: keep connected regions by energy share
    D = np.clip(Rl - Ql, 0, None)
    Ds = ndi.gaussian_filter(lum(D), 6)
    thr = max(0.004, np.percentile(Ds, 97) * 0.5)
    cand = Ds > thr
    if hint:
        hx, hy, hw = (v * W / 2048 for v in hint)
        vg, ug = np.mgrid[0:H, 0:W]
        cand &= (np.abs(ug - hx) < hw) & (vg > hy - hw)
    lab, n = ndi.label(cand)
    energy = ndi.sum(Ds, lab, index=np.arange(1, n + 1)) if n else np.array([])
    keep_ids = [i + 1 for i, e in enumerate(energy) if e >= 0.08 * energy.max()]
    keep = np.isin(lab, keep_ids)
    keep = ndi.binary_dilation(keep, iterations=int(0.012 * W))
    soft = np.clip(ndi.gaussian_filter(keep.astype(float), 0.01 * W), 0, 1)
    L = D * soft[..., None]
    L = np.minimum(L, Pl)                      # a light can't add more than is there

    ys, xs = np.nonzero(keep)
    stats = dict(shift=[round(float(s), 3) for s in shift],
                 gain=[round(float(g), 4) for g in gain],
                 regions_kept=len(keep_ids), regions_found=int(n),
                 bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None)
    return L, stats


meta = dict(width=W, height=H, focal_px=None, cam_h=CAM_H, lights=[])
for path in sorted(glob.glob(f'{SRC}/off_*.jpg')):
    name = os.path.basename(path)[4:-4]
    L, stats = light_layer(path, HINT.get(name))
    Image.fromarray((to_srgb(L) * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/light_{name}.png')
    meta['lights'].append(dict(name=name, **stats))
    print(name, stats)

# ---------------------------------------------------------------- depth → metres
import cv2
d = load(f'{SRC}/depth.jpg', (W, H)).mean(2).astype(np.float32) / 255.0
d = cv2.medianBlur(d, 5)
for _ in range(3):                               # smooth jpeg steps, keep edges
    d = cv2.bilateralFilter(d, 9, 0.04, 6)
fx = W * FOCAL_MM / 36.0
meta['focal_px'] = fx
cx = W / 2
# The map's grey level follows log-distance. Fit log z = a*d + b on road
# pixels against flat-ground geometry z = h*fx/(v - horizon).
horizon = 0.635 * H
vv, uu = np.mgrid[0:H, 0:W]
road = (vv > horizon + 0.08 * H) & (uu > 0.45 * W) & (uu < 0.9 * W)
z_ground = CAM_H * fx / (vv[road] - horizon)
A = np.stack([d[road], np.ones(road.sum())], 1)
a, b = np.linalg.lstsq(A, np.log(z_ground), rcond=None)[0]
Z = np.exp(a * d + b)
sky = d < 0.035
Z[sky] = 400.0
# 8-bit depth is stair-stepped on the near road; where the map agrees with
# the flat-ground model, use the analytic ground instead (clean "up" normals)
below = vv > horizon + 2
Zg = np.where(below, CAM_H * fx / np.maximum(vv - horizon, 1e-3), 400.0)
agree = below & (np.abs(np.log(Z) - np.log(Zg)) < 0.18)
agree = ndi.binary_opening(agree, iterations=2)
w = np.clip(ndi.gaussian_filter(agree.astype(float), 3), 0, 1)
Z = np.exp((1 - w) * np.log(Z) + w * np.log(Zg))
meta['ground_px_share'] = float(agree.mean())
inv = 1.0 / Z
meta.update(horizon=horizon, depth_fit=[float(a), float(b)], depth_model='z=exp(a*d+b)')
print('depth fit a=%.4f b=%.4f  near=%.2fm far(non-sky)=%.1fm' % (a, b, Z.min(), Z[~sky].max()))

# view-space positions (y up, camera looks down -z) and normals from them
X = (uu - cx) / fx * Z
Y = (horizon - vv) / fx * Z
Pos = np.stack([X, Y, -Z], -1)
k = 3                                            # wider stencil, less noise
dx = np.zeros_like(Pos); dy = np.zeros_like(Pos)
dx[:, k:-k] = Pos[:, 2 * k:] - Pos[:, :-2 * k]
dy[k:-k] = Pos[2 * k:] - Pos[:-2 * k]
dx[:, :k] = dx[:, k:k + 1]; dx[:, -k:] = dx[:, -k - 1:-k]
dy[:k] = dy[k:k + 1]; dy[-k:] = dy[-k - 1:-k]
N = np.cross(dy, dx)
N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-9
N[(N * -Pos).sum(2) < 0] *= -1                  # face the camera
N[sky] = [0, 0, 1]
for c in range(3):
    N[..., c] = ndi.gaussian_filter(N[..., c], 2.0)
N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-9
Image.fromarray(((N * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/normal.png')

# geo.png: R,G = inverse depth as 16 bits, B = wet ground mask
q = np.clip((inv - 1 / 400.0) / (1 / Z.min() - 1 / 400.0), 0, 1)
q16 = (q * 65535 + 0.5).astype(np.uint32)
ground = np.clip((N[..., 1] - 0.55) / 0.3, 0, 1) * (vv > horizon - 0.01 * H)
ground = ndi.gaussian_filter(ground, 2)
geo = np.stack([q16 >> 8, q16 & 255, (ground * 255 + 0.5).astype(np.uint32)], -1).astype(np.uint8)
Image.fromarray(geo).save(f'{OUT}/geo.png')
meta.update(inv_near=float(1 / Z.min()), inv_far=1 / 400.0)

# ---------------------------------------------------------------- background
# What the walk reveals: src/plate.jpg (foreground removed) + plate_depth.jpg,
# and src/wide.jpg (the scene widened left and right) + wide_depth.jpg.
# They are merged into one bigger background, plate.jpg + plate_geo.png, laid
# out in the photo's own camera: meta.bg_lo / bg_hi give its corners in the
# photo's normalised coordinates (0..1 is the photo itself).
def smooth_depth(dm):
    dm = cv2.medianBlur(dm.astype(np.float32), 5)
    for _ in range(3):
        dm = cv2.bilateralFilter(dm, 9, 0.04, 6)
    return dm


def fit_log(dm, Zref, mask):
    """log Zref = a*dm + b, refit twice without the worst quarter"""
    m = mask & (Zref < 300) & (dm > 0.04)
    x, y = dm[m], np.log(Zref[m])
    for _ in range(3):
        A = np.stack([x, np.ones_like(x)], 1)
        ab = np.linalg.lstsq(A, y, rcond=None)[0]
        r = np.abs(A @ ab - y)
        keep = r < np.percentile(r, 75)
        x, y = x[keep], y[keep]
    return ab


def to_Z(dm, ab, hor, f):
    Zm = np.exp(ab[0] * dm + ab[1])
    Zm[dm < 0.035] = 400.0
    hh, ww = dm.shape
    v = np.mgrid[0:hh, 0:ww][0]
    below = v > hor + 2
    Zg = np.where(below, CAM_H * f / np.maximum(v - hor, 1e-3), 400.0)
    ag = below & (np.abs(np.log(Zm) - np.log(Zg)) < 0.18)
    ag = ndi.binary_opening(ag, iterations=2)
    wg = np.clip(ndi.gaussian_filter(ag.astype(float), 3), 0, 1)
    return np.exp((1 - wg) * np.log(Zm) + wg * np.log(Zg))


meta['plate'] = False
has_plate = os.path.exists(f'{SRC}/plate.jpg') and os.path.exists(f'{SRC}/plate_depth.jpg')
has_wide = os.path.exists(f'{SRC}/wide.jpg') and os.path.exists(f'{SRC}/wide_depth.jpg')
if has_plate or has_wide:
    sc, ox, oy = 1.0, 0.0, 0.0                       # bg px = photo px * sc + o
    BW, BH = W, H
    if has_wide:
        wi = Image.open(f'{SRC}/wide.jpg').convert('RGB')
        # find the photo inside the widened image: scale search + template match
        g = cv2.cvtColor(np.asarray(wi), cv2.COLOR_RGB2GRAY).astype(np.float32)
        pg = cv2.cvtColor(P8.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        best = (-1, None, None)
        for k in np.linspace(0.55, 1.0, 46):
            t = cv2.resize(pg, (round(W * k * wi.size[1] / H * 0 + W * k), round(H * k)), interpolation=cv2.INTER_AREA)
            if t.shape[0] > g.shape[0] or t.shape[1] > g.shape[1]:
                continue
            t = t[int(.1 * t.shape[0]):int(.9 * t.shape[0]), int(.1 * t.shape[1]):int(.9 * t.shape[1])]
            r = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(r)
            if mv > best[0]:
                best = (mv, k, ml)
        mv, k, ml = best
        wox, woy = ml[0] - .1 * W * k, ml[1] - .1 * H * k   # photo origin in wide px
        print('wide: match %.3f scale %.4f origin %.1f,%.1f' % (mv, k, wox, woy))
        up = 1.0 / k                                       # wide px -> photo px
        BW, BH = round(wi.size[0] * up), round(wi.size[1] * up)
        sc, ox, oy = 1.0, wox * up, woy * up
        bgc = np.asarray(wi.resize((BW, BH), Image.LANCZOS)).astype(np.float64)
        wd = np.asarray(Image.open(f'{SRC}/wide_depth.jpg').convert('L').resize((BW, BH), Image.LANCZOS)).astype(np.float32) / 255
        wd = smooth_depth(wd)
        # fit its grey scale on the part that overlaps the photo
        xs0, ys0 = int(round(ox)), int(round(oy))
        sub = wd[max(ys0, 0):max(ys0, 0) + H, max(xs0, 0):max(xs0, 0) + W]
        hh, ww = sub.shape
        abw = fit_log(sub, Z[:hh, :ww], np.ones((hh, ww), bool))
        bgZ = to_Z(wd, abw, horizon + oy, fx)
        print('wide depth fit', abw)
    else:
        bgc = P8.copy()
        bgZ = Z.copy()
    if has_plate:
        pl = load(f'{SRC}/plate.jpg', (W, H))
        shift, _, _ = phase_cross_correlation(lum(P8), lum(pl), upsample_factor=50)
        pl = np.stack([ndi.shift(pl[..., c], shift, order=3, mode='nearest') for c in range(3)], -1)
        pd = smooth_depth(load(f'{SRC}/plate_depth.jpg', (W, H)).mean(2).astype(np.float32) / 255.0)
        # fit where nothing was removed: plate and photo look alike there
        same = ndi.gaussian_filter(np.abs(pl - P8).mean(2), 4) < 12
        abp = fit_log(pd, Z, same)
        pZ = to_Z(pd, abp, horizon, fx)
        print('plate: shift', shift, 'depth fit', abp)
        # paste into the background with a feathered border
        x0, y0 = int(round(ox)), int(round(oy))
        # grow the canvas if the photo pokes out of it (edge pixels repeat)
        pt, pb = max(0, -y0), max(0, y0 + H - bgc.shape[0])
        pL, pR = max(0, -x0), max(0, x0 + W - bgc.shape[1])
        if pt or pb or pL or pR:
            bgc = np.pad(bgc, ((pt, pb), (pL, pR), (0, 0)), mode='edge')
            bgZ = np.pad(bgZ, ((pt, pb), (pL, pR)), mode='edge')
            ox, oy, x0, y0 = ox + pL, oy + pt, x0 + pL, y0 + pt
            BH, BW = bgc.shape[:2]
        bw = 0.03 * W                                     # feather width
        dist = np.minimum(uu[:H, :W], W - 1 - uu[:H, :W]).astype(float)
        if y0 > 0:
            dist = np.minimum(dist, vv[:H, :W])
        if y0 + H < BH:
            dist = np.minimum(dist, H - 1 - vv[:H, :W])
        ramp = np.clip(dist / bw, 0, 1) if has_wide else np.ones((H, W))
        ys, xs = slice(y0, y0 + H), slice(x0, x0 + W)
        r = ramp[..., None]
        bgc[ys, xs] = bgc[ys, xs] * (1 - r) + pl * r
        bgZ[ys, xs] = np.exp(np.log(bgZ[ys, xs]) * (1 - ramp) + np.log(pZ) * ramp)
    # thin near things left in the background (sign posts, lamp poles, wires)
    # would stretch into sheets when the view moves: push them onto what is
    # behind them, so they stay painted on the backdrop instead
    bgZ = 1.0 / ndi.grey_opening(1.0 / bgZ, size=(21, 41))
    Image.fromarray(np.clip(bgc, 0, 255).astype(np.uint8)).save(f'{OUT}/plate.jpg', quality=90)
    pq = np.clip((1 / bgZ - 1 / 400.0) / (meta['inv_near'] - 1 / 400.0), 0, 1)
    pq16 = (pq * 65535 + 0.5).astype(np.uint32)
    pgeo = np.stack([pq16 >> 8, pq16 & 255, np.zeros_like(pq16)], -1).astype(np.uint8)
    Image.fromarray(pgeo).save(f'{OUT}/plate_geo.png')
    meta['plate'] = True
    meta['bg_lo'] = [-ox / W, -oy / H]
    meta['bg_hi'] = [(BW - ox) / W, (BH - oy) / H]
    meta['bg_size'] = [BW, BH]
    print('background', BW, 'x', BH, 'covers', meta['bg_lo'], meta['bg_hi'])

with open(f'{OUT}/meta.json', 'w') as f:
    json.dump(meta, f, indent=1)
print('wrote', W, 'x', H)
