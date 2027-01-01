"""Fingerprint minutiae pipeline: enhance, binarise, thin, extract, match."""
import argparse
import numpy as np
from scipy import ndimage
from skimage import io, filters, morphology
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fuzzy_enhance(img):
    """Fuzzy contrast rules: dark -> darker, gray -> gray, bright -> brighter."""
    g = (img - img.min()) / (np.ptp(img) + 1e-9)
    dark = np.clip((0.5 - g) / 0.5, 0, 1)
    bright = np.clip((g - 0.5) / 0.5, 0, 1)
    gray = 1 - dark - bright
    return dark * g ** 2 + gray * g + bright * (1 - (1 - g) ** 2)


def binarise(img):
    """Ridges (dark pixels) become True."""
    return img < filters.threshold_local(img, block_size=25)


def thin(binary, min_object_size=29):
    """Remove small foreground components, then skeletonise the ridge mask.

    scikit-image names this parameter min_size; max_size is not a valid
    keyword and raises TypeError.
    """
    clean = morphology.remove_small_objects(
        np.asarray(binary, dtype=bool), min_size=min_object_size
    )
    return morphology.skeletonize(clean)


def extract(skel, border=12, min_dist=8):
    """Crossing-number method: CN=1 is a ridge ending, CN=3 a bifurcation."""
    s = np.pad(skel.astype(int), 1)
    ring = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    n = [np.roll(s, (-dy, -dx), (0, 1)) for dy, dx in ring]
    cn = sum(np.abs(n[i] - n[(i + 1) % 8]) for i in range(8))[1:-1, 1:-1] // 2
    h, w = skel.shape
    found = []
    for kind, value in (("ending", 1), ("bifurcation", 3)):
        for y, x in zip(*np.nonzero(skel & (cn == value))):
            if border <= y < h - border and border <= x < w - border:
                found.append((int(x), int(y), kind))
    return [p for p in found
            if all(p is q or np.hypot(p[0] - q[0], p[1] - q[1]) >= min_dist
                   for q in found)]


def process(img):
    skel = thin(binarise(fuzzy_enhance(img)))
    return skel, extract(skel)


def _descriptors(points, k=4):
    xy = np.array([p[:2] for p in points], float)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    return np.sort(d, axis=1)[:, 1:k + 1]


def match(a, b, tol=4.0):
    """Score 0..1: share of minutiae whose neighbour distances agree."""
    if min(len(a), len(b)) < 5:
        return 0.0
    da, db = _descriptors(a), _descriptors(b)
    free, hits = set(range(len(db))), 0
    for row in da:
        best = min(free, key=lambda j: np.abs(row - db[j]).mean(), default=None)
        if best is not None and np.abs(row - db[best]).mean() < tol:
            free.remove(best)
            hits += 1
    return hits / max(len(a), len(b))


def synthetic_print(seed=0, size=256):
    """Ridge-like test pattern (not a real fingerprint)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size]
    cx, cy = rng.uniform(0.35, 0.65, 2) * size
    phase = 2 * np.pi * np.hypot(x - cx, (y - cy) * 1.3) / 10
    for _ in range(12):
        px, py = rng.uniform(30, size - 30, 2)
        phase += rng.choice([-1, 1]) * np.arctan2(y - py, x - px)
    img = 0.5 + 0.35 * np.cos(phase) + rng.normal(0, 0.03, x.shape)
    return np.clip(ndimage.gaussian_filter(img, 0.7), 0, 1)


def load(path):
    img = io.imread(path)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    return img.astype(float) / max(img.max(), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", nargs="?", help="grayscale fingerprint (default: synthetic)")
    ap.add_argument("-o", "--out", default="result.png")
    args = ap.parse_args()
    img = load(args.image) if args.image else synthetic_print()
    skel, pts = process(img)
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.3))
    for a, im, t in zip(ax, [img, fuzzy_enhance(img), ~skel, ~skel],
                        ["Input", "Fuzzy enhanced", "Thinned", f"Minutiae ({len(pts)})"]):
        a.imshow(im, cmap="gray")
        a.set_title(t)
        a.axis("off")
    for x, y, kind in pts:
        ax[3].plot(x, y, "o", mfc="none", color="red" if kind == "ending" else "blue")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"{len(pts)} minutiae found, figure saved to {args.out}")


if __name__ == "__main__":
    main()
