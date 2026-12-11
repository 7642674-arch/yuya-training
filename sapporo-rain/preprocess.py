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
def light_layer(off_path):
    Q8 = load(off_path, (W, H))
    # 1. sub-pixel alignment (skimage; cv2.phaseCorrelate overestimates small shifts)
    shift, _, _ = phase_cross_correlation(lum(P8), lum(Q8), upsample_factor=50)
    Q8 = np.stack([ndi.shift(Q8[..., c], shift, order=3, mode='nearest') for c in range(3)], -1)
    Ql = to_lin(Q8)

    # 2. the edit darkens the whole frame a few percent: match colour using the
    #    per-pixel ratio median, measured where this light does not reach
    coarse = ndi.gaussian_filter(lum(Pl) - lum(Ql), 12)
    far = coarse < np.percentile(coarse, 70)
    ok = far & (lum(Ql) > 0.004) & (lum(Pl) < 0.9)
    gain = np.array([np.median(Pl[..., c][ok] / Ql[..., c][ok]) for c in range(3)])
    Ql = Ql * gain

    # 3. difference in linear light, then drop the scattered speckle that comes
    #    from details being redrawn: keep connected regions by energy share
    D = np.clip(Pl - Ql, 0, None)
    Ds = ndi.gaussian_filter(lum(D), 6)
    thr = max(0.004, np.percentile(Ds, 97) * 0.5)
    lab, n = ndi.label(Ds > thr)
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
    L, stats = light_layer(path)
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

# ---------------------------------------------------------------- clean plate
# Optional: the same view with foreground objects removed (src/plate.jpg) and
# its depth map (src/plate_depth.jpg). Fills what the walk reveals.
meta['plate'] = False
if os.path.exists(f'{SRC}/plate.jpg') and os.path.exists(f'{SRC}/plate_depth.jpg'):
    pl = load(f'{SRC}/plate.jpg', (W, H))
    shift, _, _ = phase_cross_correlation(lum(P8), lum(pl), upsample_factor=50)
    pl = np.stack([ndi.shift(pl[..., c], shift, order=3, mode='nearest') for c in range(3)], -1)
    Image.fromarray(np.clip(pl, 0, 255).astype(np.uint8)).save(f'{OUT}/plate.jpg', quality=92)
    pd = load(f'{SRC}/plate_depth.jpg', (W, H)).mean(2).astype(np.float32) / 255.0
    pd = cv2.medianBlur(pd, 5)
    for _ in range(3):
        pd = cv2.bilateralFilter(pd, 9, 0.04, 6)
    pZ = np.exp(a * pd + b)
    pZ[pd < 0.035] = 400.0
    pq = np.clip((1 / pZ - 1 / 400.0) / (meta['inv_near'] - 1 / 400.0), 0, 1)
    pq16 = (pq * 65535 + 0.5).astype(np.uint32)
    pgeo = np.stack([pq16 >> 8, pq16 & 255, np.zeros_like(pq16)], -1).astype(np.uint8)
    Image.fromarray(pgeo).save(f'{OUT}/plate_geo.png')
    meta['plate'] = True
    print('plate: shift', shift)

with open(f'{OUT}/meta.json', 'w') as f:
    json.dump(meta, f, indent=1)
print('wrote', W, 'x', H)
