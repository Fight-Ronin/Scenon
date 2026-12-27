"""Evidence -> testable rules. No class vocabulary or object-size priors."""
import numpy as np


def plane(points, tolerance, *, trials=300, preferred=None, degrees=15, seed=0):
    """Robust plane n dot p = offset. Return original inlier indices and RMS.

    Optionally constrain the normal to an unsigned cone (e.g. gravity).
    """
    p = np.asarray(points, float)
    if (p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all()
            or not 0 < tolerance < np.inf or not 0 <= degrees <= 90):
        raise ValueError("invalid points or parameters")
    rng = np.random.default_rng(seed)
    d = None
    if preferred is not None:
        d = np.asarray(preferred, float)
        if d.shape != (3,) or not np.isfinite(d).all() or not np.linalg.norm(d):
            raise ValueError("bad axis")
        d = d / np.linalg.norm(d)
    limit = np.cos(np.deg2rad(degrees)) - 1e-10
    best = (0, -np.inf)
    for _ in range(trials):
        a,b,c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b-a, c-a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        if d is not None and abs(n @ d) < limit:
            continue
        dist = abs(p @ n - a @ n)
        mask = dist <= tolerance
        score = (int(mask.sum()), -float(dist[mask].mean()))
        if score > best:
            best, selected, normal, offset = score, mask, n, a @ n
    if best[0] < 3:
        raise ValueError("no non-collinear support within orientation constraint")
    for _ in range(3):
        center = p[selected].mean(0)
        _, s, vh = np.linalg.svd(p[selected]-center, full_matrices=False)
        v = vh[-1]
        mask = abs(p @ v-center @ v) <= tolerance
        if s[1] < 1e-10 or (d is not None and abs(v @ d) < limit) or mask.sum() < selected.sum():
            break
        normal, offset, selected = v, center @ v, mask
    if (normal[np.argmax(abs(normal))] if d is None else normal @ d) < 0:
        normal, offset = -normal, -offset
    return dict(normal=normal.tolist(), offset=float(offset), support=np.flatnonzero(selected).tolist(),
                rms=float(np.sqrt(np.mean((p[selected] @ normal-offset)**2))))


def lattice(centers, tolerance, *, max_skip=3):
    """Infer 1D pitch from 3..128 candidate coordinates. Penalize unsupported slots.

    Return source indices per slot, holes only *inside* the observed span and
    outliers. Never complete missing instances automatically.
    """
    x = np.asarray(centers, float)
    if (x.ndim != 1 or not 3 <= len(x) <= 128 or not np.isfinite(x).all()
            or not 0 < tolerance < np.inf or max_skip < 1):
        raise ValueError("invalid candidates")
    best = None
    ix = np.argsort(x)
    for rank, a in enumerate(x[ix]):
        for b in x[ix[rank+1:]]:
            for k in range(1, max_skip+1):
                pitch = (b-a)/k
                if pitch <= 2*tolerance:
                    continue
                slot = np.rint((x-a)/pitch).astype(int)
                err = abs(x-a-slot*pitch)
                keep = {}
                for i in np.argsort(err):
                    if err[i] > tolerance:
                        break
                    keep.setdefault(int(slot[i]), int(i))
                if len(keep) < 3:
                    continue
                length = max(keep)-min(keep)+1
                quality = len(keep)-.55*(length-len(keep))
                score = (quality, -float(err[list(keep.values())].mean()))
                if best is None or score > best[0]:
                    best = score, keep, pitch, a+min(keep)*pitch
    if best is None:
        raise ValueError("no repeated spacing")
    _, keep, pitch, start = best
    slots = [keep.get(j) for j in range(min(keep), max(keep)+1)]
    j = np.array([k for k,i in enumerate(slots) if i is not None])
    target = x[[slots[k] for k in j]]
    step, base = np.polyfit(j, target, 1)
    if step > 2*tolerance and max(abs(target-base-step*j)) <= tolerance:
        start, pitch = base, step
    return dict(start=float(start), pitch=float(pitch), slots=slots,
                missing=[k for k,i in enumerate(slots) if i is None],
                rejected=sorted(set(range(len(x)))-set(keep.values())))
