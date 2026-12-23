import os, sys, time, hashlib, io, json, zipfile, math, itertools, platform, subprocess, importlib.util
import re, tarfile, threading, shutil, contextlib, gc, linecache
from pathlib import Path
from urllib.request import urlopen
from importlib.metadata import version
from collections import defaultdict
from xml.etree import ElementTree as ET
from time import perf_counter as clock

START = clock()
SMOKE = os.getenv("VIRE_SMOKE") == "1"
MODE = "SMOKE" if SMOKE else "FULL"
KEY_SEED = 606019
DRAWS = 20 if SMOKE else 1000
BATCH = 4
BASE = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
INPUT = Path("/kaggle/input")
CACHE = BASE / "cache"
CACHE.mkdir(exist_ok=True)


def say(msg):
    print(time.strftime("%H:%M:%S"), str(msg), flush=True)


def verify(ok, msg):
    if not ok:
        raise ValueError(msg)


say("VIRE " + MODE + " | checking dependencies")
for mod, pkg in [
    ("pycocotools", "pycocotools"),
    ("sklearn", "scikit-learn"),
    ("threadpoolctl", "threadpoolctl"),
]:
    if importlib.util.find_spec(mod) is None:
        say("Installing " + pkg)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--timeout",
                "25",
                "--retries",
                "2",
                pkg,
            ],
            timeout=180,
            check=True,
        )
say("Importing torch, torchvision and numerical libraries")
import numpy as np, pandas as pd, torch, torchvision
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import torchvision.models.detection as det
from torchvision.ops import boxes as boxops

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
say(f"{DEVICE} | {torch.__version__} | {torchvision.__version__}")
if DEVICE == "cpu" and not SMOKE and str(BASE) == "/kaggle/working":
    raise RuntimeError("Enable a GPU in Kaggle Settings before starting the full experiment.")
torch.manual_seed(KEY_SEED)
np.random.seed(KEY_SEED)
torch.set_num_threads(min(3, torch.get_num_threads()))
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def digest(p, algo="sha256"):
    h = hashlib.new(algo)
    with p.open("rb") as hfile:
        for b in iter(lambda: hfile.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def write(p, data):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(data, sort_keys=True, indent=1, allow_nan=False), encoding="utf8")
    t.replace(p)


def acquire(name, urls, checksum):
    dst = CACHE / name
    algo = "md5" if len(checksum) == 32 else "sha256"
    for p in itertools.chain([dst], INPUT.rglob(name)):
        if p.is_file() and digest(p, algo) == checksum:
            return p
    for url in urls * 2:
        say("Downloading " + url)
        tmp = dst.with_suffix(".part")
        try:
            with urlopen(url, timeout=90) as f, tmp.open("wb") as g:
                last = clock()
                while chunk := f.read(2**20):
                    g.write(chunk)
                    if clock() - last > 12:
                        say(f"{name}: {g.tell()>>20} MiB")
                        last = clock()
            verify(digest(tmp, algo) == checksum, "Checksum mismatch " + name)
            tmp.replace(dst)
            return dst
        except Exception as ex:
            say(repr(ex))
            time.sleep(2)
    raise RuntimeError("Attach the official file " + name + " under /kaggle/input and rerun.")


LEVELS = (1, 2, 3)
CLASSES = {1: "person"}
EFFECTS = ("dark", "fog", "noise", "blur", "pixelate")
SEEN = (
    ("dark", "noise"),
    ("dark", "blur"),
    ("fog", "blur"),
    ("fog", "pixelate"),
    ("noise", "pixelate"),
    ("blur", "pixelate"),
)
UNSEEN = tuple(p for p in itertools.combinations(EFFECTS, 2) if p not in SEEN)
PAIRED = [((), 0, "clean")] + [(p, l, "unseen") for l in LEVELS for p in UNSEEN]


def stable_seed(*parts):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little"
    ) % (2**63 - 1)


def condition_name(pair=(), level=0):
    return "clean" if not pair else "+".join(pair) + f"_s{level}"


def effect(x, name, level, ids, seed):
    """Photometric/resolution corruptions; preserve box coordinates. Same noise field in matched views."""
    import torch
    import torch.nn.functional as F

    k = int(level) - 1
    if k not in (0, 1, 2):
        raise ValueError("Severity must be 1..3")
    if name == "dark":
        out = x.pow((1.15, 1.5, 2.0)[k]) * (0.75, 0.50, 0.30)[k]
    elif name == "fog":
        strength = (0.18, 0.34, 0.52)[k]
        out = x * (1 - strength) + strength * 0.82
    elif name == "noise":
        noise = torch.stack(
            [
                torch.randn(
                    x.shape[1:],
                    device=x.device,
                    generator=torch.Generator(device=x.device).manual_seed(
                        stable_seed(seed, i, "noise", level)
                    ),
                )
                for i in ids
            ]
        )
        out = x + noise * (0.035, 0.075, 0.13)[k]
    elif name == "blur":
        size = (5, 9, 15)[k]
        sigma = (0.9, 2.0, 3.5)[k]
        z = torch.arange(size, device=x.device, dtype=x.dtype) - size // 2
        g = torch.exp(-z.square() / (2 * sigma * sigma))
        g = g / g.sum()
        kernel = (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()
        out = F.conv2d(F.pad(x, (size // 2,) * 4, mode="reflect"), kernel, groups=3)
    elif name == "pixelate":
        factor = (2, 4, 8)[k]
        out = F.interpolate(
            F.interpolate(x, scale_factor=1 / factor, mode="area"),
            size=x.shape[-2:],
            mode="nearest",
        )
    else:
        raise ValueError(name)
    return out.clamp(0, 1)


def apply_condition(x, pair, level, ids, seed):
    for name in pair:
        x = effect(x, name, level, ids, seed)
    return x


def restore_rgb(x):
    """Single-frame RGB correction. The only input is a BCHW tensor in [0, 1].

    Estimate noise with the median absolute diagonal Haar coefficient.
    Use a small edge-aware low pass and robust luminance percentiles.
    The tone curve is identity for images with normal black/white levels.
    Statistics are per image, so other batch members cannot change the result.
    """
    import torch
    import torch.nn.functional as F

    if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 8:
        raise ValueError("Expected RGB frames of at least 8 x 8 pixels")
    with torch.no_grad():
        rgb = x.float().clamp(0, 1)
        h, w = rgb.shape[-2:]
        crop = rgb[..., : h - h % 2, : w - w % 2]
        detail = (
            (crop[..., ::2, ::2] - crop[..., 1::2, ::2])
            - (crop[..., ::2, 1::2] - crop[..., 1::2, 1::2])
        ) * 0.5
        sigma = detail.abs().flatten(1).median(dim=1).values.view(-1, 1, 1, 1) / 0.67449
        amount = ((sigma - 0.020) / 0.055).clamp(0, 1)
        # Suppress chromatic noise with little smoothing at strong edges.
        smooth = F.avg_pool2d(F.pad(rgb, (1, 1, 1, 1), mode="reflect"), 3, 1)
        residual = rgb - smooth
        edge = residual.abs().mean(1, keepdim=True) / (sigma + 0.008)
        denoised = rgb - residual * amount * (0.95 / (1.0 + (edge / 2.5).square()))
        y = denoised[:, 0:1] * 0.299 + denoised[:, 1:2] * 0.587 + denoised[:, 2:3] * 0.114
        patch = F.avg_pool2d(y, 4, 4).flatten(1)
        lo, mid, hi = torch.quantile(patch, patch.new_tensor([0.02, 0.50, 0.98]), dim=1)
        lo, mid, hi = (u.reshape(-1, 1, 1, 1) for u in (lo, mid, hi))
        span = hi - lo
        dark = ((0.74 - hi) / 0.32).clamp(0, 1)
        haze = ((lo - 0.13) / 0.20).clamp(0, 1)
        strength = torch.maximum(dark, haze) * ((span - 0.025) / 0.095).clamp(0, 1)
        # Pad the percentile range, bound amplification, and protect flat images.
        black = (lo - 0.06 * span).clamp_min(0)
        width = (hi + 0.08 * span - black).clamp(0.20, 1.0)
        center = ((mid - black) / width).clamp(0.04, 0.96)
        gamma = (math.log(0.43) / center.log()).clamp(0.52, 1.10)
        corrected = ((denoised - black) / width).clamp(0, 1).pow(gamma)
        return (denoised + strength * (corrected - denoised)).clamp(0, 1)


DATA = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
WEIGHTS = {
    "SSDLite": (
        "ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
        "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2",
    ),
    "FasterRCNN": (
        "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth",
        "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5",
    ),
}


def valid_people(rows):
    """Use identical positive-area person predictions for both methods."""
    x = np.asarray(rows)
    if x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all():
        raise ValueError("Malformed or nonfinite detector output")
    return (x[:, 4] == 1) & (x[:, 5] > 0) & (x[:, 2] > x[:, 0]) & (x[:, 3] > x[:, 1])


def dataset(path, smoke):
    images, annotations, frames = [], [], []
    pattern = rb"Bounding box.*?:\s*\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)"
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if "/Annotation/" in n and n.endswith(".txt"))
        verify(len(names) == 170, "Unexpected dataset")
        for i, n in enumerate(names, 1):
            name = Path(n).stem + ".png"
            with Image.open(io.BytesIO(z.read("PennFudanPed/PNGImages/" + name))) as im:
                w, h = im.size
                images.append(dict(id=i, file_name=name, width=w, height=h))
                if not smoke or i in (1, 2, 3, 4, 167, 168, 169, 170):
                    frames.append(
                        torch.from_numpy(
                            np.array(
                                im.convert("RGB").resize((320, 320), Image.Resampling.BILINEAR)
                            )
                        ).permute(2, 0, 1)
                    )
            txt = z.read(n)
            boxes = re.findall(pattern, txt)
            verify(len(boxes) == txt.count(b"Bounding box") > 0, "Empty or invalid annotation")
            for raw in boxes:
                l, t, r, b = map(int, raw)
                # Source annotations use one-based, inclusive XYXY coordinates.
                l, t = max(0, l - 1), max(0, t - 1)
                r, b = min(w, r), min(h, b)
                verify(l < r and t < b, "Invalid rectangle")
                annotations.append(
                    dict(
                        id=len(annotations) + 1,
                        image_id=i,
                        bbox=[l, t, r - l, b - t],
                        category_id=1,
                        area=(r - l) * (b - t),
                        iscrowd=0,
                    )
                )
    verify(len(annotations) == 423, "Annotation count mismatch")
    if smoke:
        images = images[:4] + images[-4:]
        annotations = [a for a in annotations if a["image_id"] in {m["id"] for m in images}]
    c = COCO()
    c.dataset = dict(images=images, annotations=annotations, categories=[dict(id=1, name="person")])
    c.createIndex()
    return c, torch.stack(frames)


def resampled_ap(e, weights):
    """Rows hold image weights, columns follow sorted COCO image IDs."""
    from scipy.sparse import csr_matrix

    n = len(e.params.imgIds)
    verify(weights.shape[1] == n, "AP resampling input or identity check failed")
    result = np.zeros(len(weights))
    ncat = np.zeros(len(weights))
    for j in range(len(e.params.catIds)):
        items = e.evalImgs[j * n : (j + 1) * n]
        gt = np.array(
            [np.count_nonzero(s["gtIgnore"] == 0) if s is not None else 0 for s in items],
            dtype=np.int32,
        )
        gt = weights @ gt
        ncat += gt > 0
        present = [s for s in items if s is not None]
        if not present:
            continue
        scores = np.concatenate([s["dtScores"] for s in present])
        order = np.argsort(-scores, kind="mergesort")
        images = np.repeat(
            np.arange(n), [len(s["dtScores"]) if s is not None else 0 for s in items]
        )[order]
        hit = np.concatenate([s["dtMatches"] > 0 for s in present], axis=1)[:, order]
        ignore = np.concatenate([s["dtIgnore"] for s in present], axis=1)[:, order]
        for good, skip in zip(hit, ignore):
            positions = np.flatnonzero(good & ~skip)
            if len(positions) == 0:
                continue
            # Pool detection ranks in the intervals ending at true positives.
            ends = positions[-1] + 1
            valid = np.flatnonzero(~skip[:ends])
            bucket = np.searchsorted(positions, valid)
            M = csr_matrix(
                (np.ones(len(valid), dtype=np.int32), (bucket, images[valid])),
                shape=(len(positions), n),
            )
            groups = images[positions]
            for start in range(0, len(weights), 128):
                sl = slice(start, start + 128)
                W = weights[sl]
                den = (M @ W.T).T.cumsum(1)
                tp = W[:, groups].cumsum(1)
                precision = tp / np.maximum(den, 1)
                envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
                recall = tp / np.maximum(gt[sl, None], 1)
                bins = np.searchsorted(e.params.recThrs, recall, side="right")
                bins[tp == 0] = 0
                new = np.diff(bins, axis=1, prepend=0)
                result[sl] += (envelope * new).sum(1) / len(e.params.recThrs)
    return np.divide(
        result, ncat * len(e.params.iouThrs), out=np.full_like(result, np.nan), where=ncat > 0
    )


def boot_weights(n, draws):
    rng = np.random.default_rng(KEY_SEED)
    return np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=draws)]).astype(
        np.int32
    )


def features(a):
    if len(a) == 0:
        return np.empty((0, 18))
    s = a[:, 5]
    w, h = (a[:, 2:4] - a[:, :2]).T
    area = w * h
    center = (a[:, :2] + a[:, 2:4]) * 0.5
    gaps = np.minimum(a[:, :2], 320 - a[:, 2:4])
    intersection = np.maximum(
        0, np.minimum(a[:, None, 2:4], a[None, :, 2:4]) - np.maximum(a[:, None, :2], a[None, :, :2])
    ).prod(-1)
    np.fill_diagonal(intersection, 0)
    cover = intersection / area[:, None]
    iou = intersection / (area[:, None] + area - intersection)
    stronger = s[None, :] > s[:, None]
    competition = stronger * s[None, :]
    near = np.exp(-np.abs(center[:, None] - center[None, :]).sum(-1) / np.sqrt(area[:, None]))
    np.fill_diagonal(near, 0)
    return np.column_stack(
        [
            s,
            w,
            h,
            w / h,
            area,
            gaps,
            center,
            (competition * cover).max(1),
            (competition * iou).max(1),
            (cover.T * competition).max(1),
            (near * competition).max(1),
            (iou * s).sum(1),
            (near * s).sum(1),
            np.full(len(s), s.max()),
            np.full(len(s), (s > 0.2).sum()),
            np.full(len(s), len(s)),
        ]
    ).astype("float32")


def match(coco, rows, scores):
    images = coco.dataset["images"]
    rec = []
    offset = 0
    for im, a in zip(images, rows):
        w, h = im["width"] / 320, im["height"] / 320
        for (x, y, r, b), score in zip(
            a[:, :4].tolist(), scores[offset : offset + len(a)].tolist()
        ):
            rec.append(
                dict(
                    image_id=im["id"],
                    category_id=1,
                    score=score,
                    bbox=[x * w, y * h, (r - x) * w, (b - y) * h],
                )
            )
        offset += len(a)
    assert offset == len(scores)
    with contextlib.redirect_stdout(io.StringIO()):
        if rec:
            dt = coco.loadRes(rec)
        else:
            dt = COCO()
            dt.dataset = dict(images=images, annotations=[], categories=coco.dataset["categories"])
            dt.createIndex()
        e = COCOeval(coco, dt, "bbox")
        e.params.catIds = [1]
        e.params.areaRng = e.params.areaRng[:1]
        e.params.areaRngLbl = ["all"]
        e.params.maxDets = [100]
        e.evaluate()
    return e


def targets(e):
    items = [i for i in e.evalImgs if i is not None]
    hit = np.hstack([i["dtMatches"] > 0 for i in items])
    valid = np.hstack([~i["dtIgnore"] for i in items])
    return (hit * valid).sum(0) / valid.sum(0).clip(1), valid[0]


def ranked(e):
    items = [(i, x) for i, x in enumerate(e.evalImgs) if x is not None]
    y = np.concatenate([x["dtMatches"][0] > 0 for i, x in items])
    ok = np.concatenate([~x["dtIgnore"][0] for i, x in items])
    s = np.concatenate([x["dtScores"] for i, x in items])
    idx = np.repeat([i for i, x in items], [len(x["dtScores"]) for i, x in items])
    gt = np.array([int((x["gtIgnore"] == 0).sum()) if x else 0 for x in e.evalImgs])
    order = np.argsort(-s, kind="stable")
    order = order[ok[order]]
    return s[order], y[order], idx[order], gt


def choose(items):
    grid = np.arange(1, 1000) / 1000
    result = []
    for s, y, idx, gt in items:
        counts = np.searchsorted(-s, -grid, side="right")
        result.append(200 * np.r_[0, y.cumsum()][counts] / (counts + gt.sum()))
    return float(grid[np.argmax(np.mean(result, axis=0))])


def portable(model):
    trees = []
    for group in model._predictors:
        nodes = group[0].nodes
        trees.append(
            [
                [
                    int(n["feature_idx"]),
                    float(n["num_threshold"]),
                    int(n["left"]),
                    int(n["right"]),
                    float(n["value"]),
                    int(n["is_leaf"]),
                ]
                for n in nodes
            ]
        )
    return dict(base=float(model._baseline_prediction.item()), trees=trees)


def portable_rank(obj, X):
    # The vectorized evaluator is independent of sklearn after export.
    y = np.full(len(X), obj["base"])
    i = np.arange(len(X))
    for tree in obj["trees"]:
        nodes = np.array(tree)
        ix = np.zeros(len(X), dtype=int)
        for _ in range(len(tree)):
            v = nodes[ix]
            active = v[:, 5] == 0
            if not active.any():
                break
            left = X[i, v[:, 0].astype(int)].astype(float) <= v[:, 1]
            ix = np.where(active, np.where(left, v[:, 2], v[:, 3]), ix).astype(int)
        y += nodes[ix, 4]
    return 0.8 * np.clip(y, 0, 1) + 0.2 * X[:, 0]


def rank_small(model, X):
    values = []
    for x in X.tolist():
        q = model["base"]
        for tree in model["trees"]:
            node = tree[0]
            while not node[5]:
                node = tree[node[2] if x[node[0]] <= node[1] else node[3]]
            q += node[4]
        values.append(0.8 * min(max(q, 0.0), 1.0))
    return np.asarray(values) + 0.2 * X[:, 0]


WEIGHTS["RetinaNet"] = (
    "retinanet_resnet50_fpn_coco-eeacb38b.pth",
    "eeacb38b7cec8cf93c57867e05eaab621047f19b0d2ec5accaa405f690da15b7",
)
WIDTHS = {"Score": 1, "Geometry": 9, "Competition": 13, "Density": 15, "Context": 18}
NMS = ["Hard", "Soft", "DIoU", "Matrix"]
ARMS = ("heldout", "historical")
DEVELOPMENT = ("E1", "C500", "H200")
TEST_PLAN = PAIRED if not SMOKE else PAIRED[:2]
DEV_PLAN = [((), 0, "clean")] + [(p, l, "development") for l in LEVELS for p in SEEN]
if SMOKE:
    DEV_PLAN = DEV_PLAN[:2]


def plan(stage, arm):
    verify(arm in ARMS, "Unknown protocol")
    if stage in DEVELOPMENT and arm == "heldout":
        return DEV_PLAN
    return TEST_PLAN


def jobs(stage):
    return list(dict.fromkeys(c for arm in ARMS for c in plan(stage, arm)))


def validate_protocol():
    verify(len(SEEN) == 6 and len(UNSEEN) == 4 and not set(SEEN) & set(UNSEEN), "Pair split")
    verify(set(SEEN) | set(UNSEEN) == set(itertools.combinations(EFFECTS, 2)), "Pair coverage")
    verify(
        not {frozenset(p) for p in SEEN} & {frozenset(p) for p in UNSEEN}, "Reverse pair overlap"
    )
    if not SMOKE:
        verify((len(DEV_PLAN), len(TEST_PLAN)) == (19, 13), "Conditions")
    for stage in DEVELOPMENT:
        verify(
            {p for p, l, _ in plan(stage, "heldout") if p}.isdisjoint(UNSEEN),
            "Test combination used in development",
        )
    for stage in TESTS:
        verify(all(plan(stage, a) == TEST_PLAN for a in ARMS), "Evaluation mismatch")


def names(stage, arm):
    return [condition_name(p, l) for p, l, _ in plan(stage, arm)]


def source_text():
    name = source_text.__code__.co_filename
    s = "".join(linecache.getlines(name))
    if not s and "get_ipython" in globals():
        s = get_ipython().history_manager.input_hist_raw[-1]
    verify(
        "def source_text(" in s and "def main(" in s,
        "Please run the complete file as a single cell",
    )
    return s.strip() + "\n"


def coco_object(images, annotations):
    c = COCO()
    c.dataset = dict(
        images=sorted(images, key=lambda x: x["id"]),
        annotations=annotations,
        categories=[dict(id=1, name="person")],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def read_rgb(f):
    with Image.open(f) as im:
        w, h = im.size
        a = np.array(im.convert("RGB").resize((320, 320), Image.Resampling.BILINEAR))
        return w, h, torch.from_numpy(a).permute(2, 0, 1)


def split_coco(ann, photos):
    with zipfile.ZipFile(ann) as z:
        raw = json.loads(z.read("annotations/instances_val2017.json"))
    people = [a for a in raw["annotations"] if a["category_id"] == 1]
    pos = {a["image_id"] for a in people if not a["iscrowd"]}
    neg = {i["id"] for i in raw["images"]} - {a["image_id"] for a in people}

    def order(pool, key):
        return sorted(pool, key=lambda i: stable_seed(key, i))

    c = set(order(pos, "VIRE-Single-C500")[:500])
    h = set(order(pos - c, "VIRE-H200-01")[:160] + order(neg, "VIRE-H200-01")[:40])
    p, n = [order(q - c - h, "VIRE-confirm-2026-v1") for q in (pos, neg)]
    parts = dict(C500=c, H200=h, CHECK=set(p[:80] + n[:40]), FINAL=set(p[80:880] + n[40:240]))
    verify(len(set.union(*parts.values())) == 1820, "COCO identity overlap")
    if SMOKE:
        parts = dict(
            C500=set(sorted(c)[:14]),
            H200=set(sorted(h & pos)[:6] + sorted(h & neg)[:2]),
            CHECK=set(p[:3] + n[:1]),
            FINAL=set(p[80:86] + n[40:42]),
        )
    write(OUT / "split.json", {k: sorted(v) for k, v in parts.items()})
    with zipfile.ZipFile(photos) as z:
        for key, ids in parts.items():
            co = coco_object(
                [x for x in raw["images"] if x["id"] in ids],
                [a for a in people if a["image_id"] in ids],
            )
            frames = [
                read_rgb(io.BytesIO(z.read("val2017/" + im["file_name"])))[2]
                for im in co.dataset["images"]
            ]
            yield key, co, torch.stack(frames)


def external(path, crowd=False):
    # Unified COCO-style person evaluation. Exclude ambiguous images instead of
    # treating difficult or ignored persons as negatives. CrowdHuman uses full boxes.
    pool = [[], []]
    with contextlib.ExitStack() as stack:
        if crowd:
            byname = {p.stem: p for p in INPUT.rglob("*.jpg")}
            for line in path.read_text().splitlines():
                row = json.loads(line)
                boxes = row["gtboxes"]
                if any(b["tag"] != "person" or b.get("extra", {}).get("ignore", 0) for b in boxes):
                    continue
                pool[int(bool(boxes))].append((row["ID"], [b["fbox"] for b in boxes]))
        else:
            z = stack.enter_context(tarfile.open(path, "r:"))
            for m in z:
                if "/Annotations/" not in m.name or not m.name.endswith(".xml"):
                    continue
                root = ET.fromstring(z.extractfile(m).read())
                objs = [o for o in root.findall("object") if o.findtext("name") == "person"]
                if any(int(o.findtext("difficult", "0")) for o in objs):
                    continue
                boxes = []
                for o in objs:
                    l, t, r, b = [
                        int(float(o.findtext("bndbox/" + k)))
                        for k in ("xmin", "ymin", "xmax", "ymax")
                    ]
                    boxes.append([l - 1, t - 1, r - l + 1, b - t + 1])
                pool[int(bool(boxes))].append((Path(m.name).stem, boxes))
        chosen = []
        for group, limit in zip(pool, [200, 800]):
            group.sort(key=lambda x: stable_seed("external-v1", x[0]))
            chosen += group[: (2 if SMOKE else limit)]
        verify(len(chosen) > 0 and pool[1], "No eligible external persons")
        if not crowd and not SMOKE:
            verify(len(chosen) == 1000, "VOC count")
        images = []
        frames = []
        ann = []
        for i, (key, boxes) in enumerate(sorted(chosen), 1):
            f = (
                byname[key]
                if crowd
                else io.BytesIO(
                    z.extractfile("VOCdevkit/VOC2007/JPEGImages/" + key + ".jpg").read()
                )
            )
            w, h, x = read_rgb(f)
            images.append(dict(id=i, file_name=key + ".jpg", width=w, height=h))
            frames.append(x)
            for l, t, bw, bh in boxes:
                a, b = max(0, l), max(0, t)
                bw, bh = min(w, l + bw) - a, min(h, t + bh) - b
                verify(bw > 0 and bh > 0, "External annotation outside image " + key)
                ann.append(
                    dict(
                        id=len(ann) + 1,
                        image_id=i,
                        category_id=1,
                        bbox=[a, b, bw, bh],
                        area=bw * bh,
                        iscrowd=0,
                    )
                )
        return coco_object(images, ann), torch.stack(frames)


def detector(arch):
    if arch == "SSDLite":
        net = det.ssdlite320_mobilenet_v3_large(
            weights=det.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1,
            score_thresh=0.001,
            detections_per_img=100,
            topk_candidates=200,
        )
    elif arch == "FasterRCNN":
        net = det.fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=det.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1,
            box_score_thresh=0.001,
            box_detections_per_img=100,
        )
    else:
        net = det.retinanet_resnet50_fpn(
            weights=det.RetinaNet_ResNet50_FPN_Weights.COCO_V1,
            min_size=320,
            max_size=320,
            score_thresh=0.001,
            detections_per_img=100,
        )
    return net.eval()


def pad(rows):
    out = np.zeros((len(rows), 100, 6), np.float32)
    for i, r in enumerate(rows):
        a = r.detach().cpu().numpy()
        a = a[valid_people(a)]
        a = a[np.argsort(-a[:, 5], kind="stable")[:100]]
        out[i, : len(a)] = a
    return out


@torch.inference_mode()
def forward(net, x, capture):
    # Observe the final per-image class NMS, leaving its return value untouched.
    # The RPN may invoke the same function earlier. Only the last B calls belong to the head.
    original = boxops.batched_nms
    seen = []

    def observe(boxes, scores, idxs, *args, **kw):
        seen.append((boxes, scores, idxs))
        return original(boxes, scores, idxs, *args, **kw)

    try:
        if capture:
            boxops.batched_nms = observe
        result = net(list(restore_rgb(x)))
    finally:
        boxops.batched_nms = original

    def join(b, s, l):
        return torch.cat([b, l[:, None].float(), s[:, None]], 1)

    post = pad([join(o["boxes"], o["scores"], o["labels"]) for o in result])
    if not capture:
        return post, None
    verify(len(seen) >= len(x), "Torchvision NMS hook missing")
    pre = []
    for b, s, l in seen[-len(x) :]:
        j = torch.where(l == 1)[0]
        j = j[torch.argsort(s[j], descending=True, stable=True)[:100]]
        pre.append(join(b[j], s[j], l[j]))
    return post, pad(pre)


def unpack(a):
    return [x[valid_people(x)].astype(float) for x in a]


def folder(stage, arch):
    return ROOT / "predictions" / stage / arch


def infer(stage, co, frames, arch, net):
    root = folder(stage, arch)
    root.mkdir(parents=True, exist_ok=True)
    write(root.parent / "annotations.json", co.dataset)
    ids = [x["id"] for x in co.dataset["images"]]
    for j, (pair, level, _) in enumerate(jobs(stage)):
        name = condition_name(pair, level)
        path = root / (name + ".npz")
        capture = stage in ("H200", "FINAL", "VOC", "CrowdHuman")
        if path.exists():
            try:
                with np.load(path) as z:
                    assert z["post"].shape == (len(ids), 100, 6) and np.array_equal(z["ids"], ids)
                    if capture:
                        assert z["pre"].shape == z["post"].shape
                say("Resumed " + str(path.relative_to(OUT)))
                continue
            except Exception:
                path.unlink()
        say(f"{stage} {arch} {j+1}/{len(jobs(stage))} {name} | {len(ids)} images")
        rows = []
        before = []
        start = last = clock()
        for i in range(0, len(ids), BATCH):
            x = apply_condition(
                frames[i : i + BATCH].to(DEVICE).float() / 255,
                pair,
                level,
                ids[i : i + BATCH],
                41021,
            )
            post, pre = forward(net, x, capture)
            rows.append(post)
            if capture:
                before.append(pre)
            if clock() - last > 15:
                last = clock()
                done = min(i + BATCH, len(ids))
                say(
                    f"{stage} {arch} {name} {done/len(ids):.1%} | condition ETA {(last-start)*(len(ids)-done)/done:.0f}s"
                )
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(
                f,
                ids=ids,
                post=np.concatenate(rows),
                **({"pre": np.concatenate(before)} if capture else {}),
            )
        path.with_suffix(".tmp").replace(path)


def groups(stage, arch):
    root = folder(stage, arch)
    co = COCO()
    co.dataset = json.loads((root.parent / "annotations.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        co.createIndex()
    for pair, level, _ in plan(stage, ARM):
        name = condition_name(pair, level)
        if ARM == "heldout" and stage in DEVELOPMENT:
            verify(not pair or pair in SEEN, "Training leakage")
        ACCESSED[ARM, stage, arch].append(name)
        with np.load(root / (name + ".npz")) as z:
            verify(
                np.array_equal(z["ids"], [i["id"] for i in co.dataset["images"]]),
                "Identity mismatch",
            )
            yield name, co, unpack(z["post"]), unpack(z["pre"]) if "pre" in z else None


def fit(arch):
    # E1 and C500 only. Fold membership never changes across views of a source.
    xs = []
    ys = []
    fs = []
    offset = 0
    validation = []
    for stage in ("E1", "C500"):
        for name, co, rows, _ in groups(stage, arch):
            say(f"Labels {arch} {stage} {name}")
            X = np.vstack([features(a) for a in rows]).astype("float32")
            y, valid = targets(match(co, rows, X[:, 0]))
            y[~valid] = -1
            xs.append(X)
            ys.append(y)
            fs.append(
                np.repeat(
                    [stable_seed("fold-v1", stage, i["id"]) % 5 for i in co.dataset["images"]],
                    [len(a) for a in rows],
                )
            )
            if stage == "C500" and name != "clean":
                validation.append((co, rows, slice(offset, offset + len(X))))
            offset += len(X)
    X, y, fold = map(np.concatenate, (xs, ys, fs))
    verify(len(y) == len(X) and np.isfinite(X).all(), "training labels")
    scores = {"Raw": X[:, 0]}
    models = {}
    for method, k in WIDTHS.items():
        out = np.zeros(len(y))
        for f in range(6):
            train = (fold != f) & (y >= 0)
            g = HistGradientBoostingRegressor(
                max_iter=65,
                max_leaf_nodes=12,
                learning_rate=0.08,
                min_samples_leaf=80,
                l2_regularization=4,
                random_state=104,
                early_stopping=False,
            )
            g.fit(X[train, :k], y[train])
            if f == 5:
                models[method] = g
                test = X[:1000, :k]
                np.testing.assert_allclose(
                    portable_rank(portable(g), test),
                    0.8 * np.clip(g.predict(test), 0, 1) + 0.2 * test[:, 0],
                    atol=1e-7,
                )
            elif (fold == f).any():
                out[fold == f] = (
                    0.8 * np.clip(g.predict(X[fold == f, :k]), 0, 1) + 0.2 * X[fold == f, 0]
                )
            say(f"{arch} {method} fit {f+1}/6")
        scores[method] = out
    cuts = {}
    for m, v in scores.items():
        cuts[m] = choose([ranked(match(co, rows, v[sl])) for co, rows, sl in validation])
        say(f"{arch} out-of-fold {m}: {cuts[m]}")
    write(OUT / (arch + "_trees.json"), {m: portable(g) for m, g in models.items()})
    np.savez_compressed(OUT / (arch + "_training.npz"), X=X, y=y, fold=fold, **scores)
    return models, cuts


def suppression(a):
    # Common top-100 pre-NMS person candidates. Matrix is the Gaussian box analogue.
    if not len(a):
        return {m: a.copy() for m in NMS}
    b = a[:, :4]
    wh = b[:, 2:] - b[:, :2]
    ar = wh.prod(1)
    high = np.maximum(b[:, None, 2:], b[None, :, 2:])
    low = np.minimum(b[:, None, :2], b[None, :, :2])
    inter = np.maximum(
        0, np.minimum(b[:, None, 2:], b[None, :, 2:]) - np.maximum(b[:, None, :2], b[None, :, :2])
    ).prod(-1)
    iou = inter / (ar[:, None] + ar - inter)
    c = (b[:, 2:] + b[:, :2]) * 0.5
    diou = iou - ((c[:, None] - c[None, :]) ** 2).sum(-1) / ((high - low) ** 2).sum(-1)
    ans = {}
    for m, q in [("Hard", iou), ("DIoU", diou)]:
        keep = np.ones(len(a), bool)
        for j in range(len(a)):
            if keep[j]:
                keep[j + 1 :] &= q[j, j + 1 :] <= 0.5
        ans[m] = a[keep]
    upper = np.triu(iou, 1)
    factor = np.exp(-2 * (upper**2 - upper.max(0)[:, None] ** 2)).min(0).clip(0, 1)
    x = a.copy()
    x[:, 5] *= factor
    ans["Matrix"] = x[np.argsort(-x[:, 5], kind="stable")]
    s = a[:, 5].copy()
    decay = np.exp(-2 * iou**2)
    x = []
    while len(x) < len(a):
        j = s.argmax()
        if s[j] < 0.001:
            break
        row = a[j].copy()
        row[5] = s[j]
        x.append(row)
        s *= decay[j]
        s[j] = 0
    ans["Soft"] = np.asarray(x).reshape(-1, 6)
    return ans


def scores_for(rows, models):
    X = np.vstack([features(a) for a in rows]).astype("float32")
    s = X[:, 0].astype(float)
    scores = {"Raw": s}
    for m, g in models.items():
        q = np.clip(g.predict(X[:, : WIDTHS[m]]), 0, 1) if len(X) else np.empty(0)
        scores[m] = 0.8 * q + 0.2 * s
        if m == "Context":
            for w in (0.6, 1.0):
                scores["Mix" + str(int(100 * w))] = w * q + (1 - w) * s
    return scores


def measure(e, rows, cuts, method):
    # Every selected subset is a prefix in the evaluation order. Greedy COCO
    # assignments of prefix detections are unchanged by dropping the suffix.
    n = len(rows)
    methods = {method: cuts[method]}
    if method == "Raw":
        for m in ("RawBudget", "RawTuned"):
            if m in cuts:
                methods[m] = cuts[m]
    if method == "Context":
        methods.update(
            {
                m: cuts["Context"]
                for m in ("Guard", "Gate", "TopK", "CapMinus", "CapPlus", "LowEta", "HighEta")
            }
        )
        methods["LowEta"] *= 0.9
        methods["HighEta"] *= 1.1
    if method == "HardContext":
        methods["HardGuard"] = cuts[method]
    out = {m: np.zeros((n, 4), dtype=int) for m in methods}
    for i, (item, a) in enumerate(zip(e.evalImgs, rows)):
        if item is None:
            verify(not len(a), "missing evaluation")
            continue
        gt = int((item["gtIgnore"] == 0).sum())
        s = np.array(item["dtScores"])
        ok = ~item["dtIgnore"][0]
        tp = np.r_[0, ((item["dtMatches"][0] > 0) & ok).cumsum()]
        valid = np.r_[0, ok.cumsum()]
        k = int((a[:, 5] >= cuts["Hard" if method == "HardContext" else "Raw"]).sum())
        for m, cut in methods.items():
            j = int((s >= cut).sum())
            if m in ("Guard", "HardGuard", "LowEta", "HighEta"):
                j = min(j, k)
            elif m == "Gate" and not k:
                j = 0
            elif m == "TopK":
                j = k
            elif m == "CapMinus":
                j = min(j, max(0, k - 1))
            elif m == "CapPlus":
                j = min(j, k + 1)
            out[m][i] = [tp[j], valid[j] - tp[j], gt, j]
    return out


def variants(before, models):
    results = [suppression(a) for a in before]
    for m in NMS:
        rows = [d[m] for d in results]
        yield m, rows, np.concatenate([a[:, 5] for a in rows])
        if m == "Hard":
            yield "HardContext", rows, scores_for(rows, {"Context": models["Context"]})["Context"]


def budget(items, goal):
    s = np.concatenate([r[0] for r in items])
    y = np.concatenate([r[1] for r in items])
    if not len(s):
        return 1.0
    o = np.argsort(-s, kind="stable")
    s = s[o]
    fp = (~y[o]).cumsum()
    last = np.r_[s[:-1] != s[1:], True]
    # Nearest reachable false-positive count. Ties favor the stricter cutoff.
    return float(
        np.r_[np.nextafter(s[0], np.inf), s[last]][np.abs(np.r_[0, fp[last]] - goal).argmin()]
    )


def tune(arch, models, cuts):
    table = defaultdict(list)
    target = 0
    for name, co, rows, pre in groups("H200", arch):
        if name == "clean":
            continue
        say("Development " + arch + " " + name)
        v = scores_for(rows, {"Context": models["Context"]})
        target += int(
            measure(match(co, rows, v["Context"]), rows, cuts, "Context")["Guard"][:, 1].sum()
        )
        for m in ("Raw", "Mix60", "Mix100"):
            table[m].append(ranked(match(co, rows, v[m])))
        for m, r, s in variants(pre, models):
            table[m].append(ranked(match(co, r, s)))
    for m, items in table.items():
        cuts["RawTuned" if m == "Raw" else m] = choose(items)
    cuts["RawBudget"] = budget(table["Raw"], target)
    achieved = sum(int(((s >= cuts["RawBudget"]) & ~y).sum()) for s, y, _, _ in table["Raw"])
    write(
        OUT / (arch + "_thresholds.json"),
        dict(cuts=cuts, H200_guard_fp=target, H200_budget_fp=achieved),
    )
    say(f"{arch} H200 FP target {target}, reached {achieved}")


def stat(a, W):
    t, f, h = (W @ a[:, :3]).T
    return dict(
        F1=200 * t / np.maximum(1, t + f + h),
        precision=100 * t / np.maximum(1, t + f),
        recall=100 * t / np.maximum(1, h),
        FPPI=f / len(a),
    )


def exact_sweep(items):
    ss = [s for s, _, _, _ in items]
    grid = np.unique(np.r_[0.0, 1.0, *ss])
    result = np.zeros(len(grid))
    for s, y, idx, gt in items:
        n = np.searchsorted(-s, -grid, "right")
        result += 200 * np.r_[0, y.cumsum()][n] / np.maximum(1, gt.sum() + n) / len(items)
    best = result.argmax()
    return dict(
        diagnostic_only=True, cut=float(grid[best]), F1=float(result[best]), thresholds=len(grid)
    )


def interval(d):
    q = np.quantile(d[1:], [0.025, 0.975, 0.0125, 0.9875])
    return dict(delta=d[0], low=q[0], high=q[1], low975=q[2], high975=q[3])


def evaluate(stage, arch, models, cuts):
    root = OUT / stage / arch
    root.mkdir(exist_ok=True, parents=True)
    stats = defaultdict(list)
    ranks = defaultdict(list)
    raw = []
    all_images = []
    conditions = []
    aprows = []
    bindings = []
    for name, co, rows, pre in groups(stage, arch):
        say(f"Evaluation {arch} {stage} {name}")
        ids = [im["id"] for im in co.dataset["images"]]
        W = boot_weights(len(ids), DRAWS).astype(float)
        prefix = dict(detector=arch, stage=stage, condition=name)
        path = root / (name + "_measure.npz")
        sets = {}
        ap = {}
        key = hashlib.sha256(
            (
                digest(folder(stage, arch) / (name + ".npz"))
                + digest(OUT / (arch + "_trees.json"))
                + digest(OUT / (arch + "_thresholds.json"))
            ).encode()
        ).hexdigest()
        if path.exists():
            try:
                with np.load(path) as z:
                    assert z["key"].item() == key
                    for field in z.files:
                        z[field]
            except Exception:
                path.unlink()
        if not path.exists():

            def compute(m, r, s):
                e = match(co, r, s)
                sets.update(measure(e, r, cuts, m))
                if m == "Raw":
                    sr, y, ii, gt = ranked(e)
                    sets["_scores"] = sr
                    sets["_hits"] = y
                if m in ["Raw", "Context"]:
                    ap[m] = 100 * resampled_ap(e, W.astype(np.int32))
                    with contextlib.redirect_stdout(io.StringIO()):
                        e.accumulate()
                    pr = e.eval["precision"]
                    if (pr >= 0).any():
                        np.testing.assert_allclose(ap[m][0], 100 * pr[pr >= 0].mean(), atol=1e-6)

            for m, s in scores_for(rows, models).items():
                if m in ("Raw", "Context"):
                    say(f"{arch} {stage} {name} | {m} AP and paired bootstrap")
                compute(m, rows, s)
            if pre is not None:
                for m, r, s in variants(pre, models):
                    compute(m, r, s)
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, key=key, **sets, APraw=ap["Raw"], APctx=ap["Context"])
            path.with_suffix(".tmp").replace(path)
        with np.load(path) as z:
            sets = {k: z[k] for k in z.files if k != "key"}
        ap = dict(Raw=sets.pop("APraw"), Context=sets.pop("APctx"))
        sr = sets.pop("_scores")
        hits = sets.pop("_hits")
        if name != "clean":
            raw.append((sr, hits, None, sets["Raw"][:, 2]))
        k = sets["Raw"][:, 3]
        c = sets["Context"][:, 3]
        g = sets["Guard"][:, 3]
        verify(np.array_equal(g, np.minimum(k, c)), "Guard bound failed")
        verify(np.array_equal(sets["TopK"][:, 3], k), "TopK bound failed")
        verify(np.all(sets["Guard"][:, :2] <= sets["Context"][:, :2]), "Prefix check failed")
        if pre is not None:
            verify(np.all(sets["HardGuard"][:, 3] <= sets["Hard"][:, 3]), "HardGuard bound")
        bindings.append(
            dict(
                **prefix,
                views=len(k),
                binding=(k < c).sum(),
                silent=((k == 0) & (c > 0)).sum(),
                removed=(c - g).sum(),
                violations=(g > k).sum(),
            )
        )
        for m, a in sets.items():
            rec = stat(a, W)
            if name != "clean":
                stats[m].append(rec)
            empty = a[:, 2] == 0
            conditions.append(
                dict(
                    **prefix,
                    method=m,
                    **{v: b[0] for v, b in rec.items()},
                    TP=a[:, 0].sum(),
                    FP=a[:, 1].sum(),
                    GT=a[:, 2].sum(),
                    decisions=a[:, 3].sum(),
                    FP_empty=a[empty, 1].sum(),
                    alarms_empty=(a[empty, 1] > 0).sum(),
                )
            )
            all_images.append(
                pd.DataFrame(
                    dict(
                        **prefix,
                        method=m,
                        image_id=ids,
                        tp=a[:, 0],
                        fp=a[:, 1],
                        gt=a[:, 2],
                        decisions=a[:, 3],
                    )
                )
            )
        for m, b in ap.items():
            if name != "clean":
                ranks[m].append(b)
        aprows.append(
            dict(
                **prefix,
                AP_raw=ap["Raw"][0],
                AP_context=ap["Context"][0],
                **interval(ap["Context"] - ap["Raw"]),
            )
        )
    im = pd.concat(all_images, ignore_index=True)
    verify(not im.duplicated(["condition", "method", "image_id"]).any(), "duplicate source")
    im.to_csv(root / "images.csv.gz", index=False)
    t = pd.DataFrame(conditions)
    t.to_csv(root / "conditions.csv", index=False)
    pd.DataFrame(bindings).to_csv(root / "bounds.csv", index=False)
    pd.DataFrame(aprows).to_csv(root / "ranking.csv", index=False)
    info = dict(stage=stage, detector=arch)
    means = {
        m: {v: np.mean([a[v] for a in block], axis=0) for v in block[0]}
        for m, block in stats.items()
    }
    summary = []
    contrasts = []
    for m, values in means.items():
        j = t[(t.condition != "clean") & (t.method == m)]
        z = im[(im.condition != "clean") & (im.method == m) & (im["gt"] == 0) & (im.fp > 0)]
        counts = {
            k: int(j[k].sum()) for k in ("TP", "FP", "GT", "decisions", "FP_empty", "alarms_empty")
        }
        summary.append(
            dict(
                **info,
                method=m,
                **{v: b[0] for v, b in values.items()},
                **counts,
                affected_empty=z.image_id.nunique(),
            )
        )
    pairs = [("Guard", m) for m in means if m != "Guard"] + [
        ("Context", m) for m in WIDTHS if m != "Context"
    ]
    if "HardGuard" in means:
        pairs.extend([("HardGuard", m) for m in NMS])
    for m, r in pairs:
        for metric in means[m]:
            contrasts.append(
                dict(
                    **info,
                    method=m,
                    reference=r,
                    metric=metric,
                    **interval(means[m][metric] - means[r][metric]),
                )
            )
    apmean = {m: np.mean(a, axis=0) for m, a in ranks.items()}
    contrasts.append(
        dict(
            **info,
            method="Context",
            reference="Raw",
            metric="AP",
            **interval(apmean["Context"] - apmean["Raw"]),
        )
    )
    pd.DataFrame(contrasts).to_csv(root / "paired.csv", index=False)
    pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
    write(
        root / "diagnostic.json",
        dict(sweep=exact_sweep(raw), AP={m: float(a[0]) for m, a in apmean.items()}),
    )
    say(
        f"{stage} {arch} | Guard F1 {means['Guard']['F1'][0]:.3f} | RawBudget {means['RawBudget']['F1'][0]:.3f}"
    )


def latency(net, arch, frames, model, cuts):
    # Synchronized batch-one timing, including RGB07 and CPU output transfer.
    # Inputs already decoded and resident on device. Excludes disk I/O and corruption.
    records = []
    for device in dict.fromkeys([DEVICE, "cpu"]):
        net.to(device)

        def sync():
            if device == "cuda":
                torch.cuda.synchronize()

        repeats = 3 if SMOKE else min(100, len(frames))
        warm = 1 if SMOKE else 8
        say(f"Latency {arch} {device} n={repeats}")
        for i in range(-warm, repeats):
            x = frames[i % len(frames) : i % len(frames) + 1].to(device).float() / 255
            sync()
            t0 = clock()
            post, _ = forward(net, x, False)
            sync()
            t1 = clock()
            a = unpack(post)[0]
            k = int((a[:, 5] >= cuts["Raw"]).sum())
            s = rank_small(model, features(a))
            keep = np.argsort(-s, kind="stable")[:k]
            chosen = keep[s[keep] >= cuts["Context"]]
            verify(len(chosen) <= k, "latency invariant")
            t2 = clock()
            if i >= 0:
                records.append(
                    dict(
                        detector=arch,
                        device=device,
                        index=i,
                        boxes=len(a),
                        forward_ms=1000 * (t1 - t0),
                        post_ms=1000 * (t2 - t1),
                        total_ms=1000 * (t2 - t0),
                    )
                )
    pd.DataFrame(records).to_csv(OUT / (arch + "_latency.csv"), index=False)


def inputs():
    say("Verifying public archives and COCO weights before inference")
    penn = acquire(
        "PennFudanPed.zip",
        [DATA],
        "9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2",
    )
    hosts = [
        "https://s3.us-east-1.amazonaws.com/images.cocodataset.org/",
        "https://s3.amazonaws.com/images.cocodataset.org/",
    ]
    ann = acquire(
        "annotations_trainval2017.zip",
        [h + "annotations/annotations_trainval2017.zip" for h in hosts],
        "f4bbac642086de4f52a3fdda2de5fa2c",
    )
    photos = acquire(
        "val2017.zip", [h + "zips/val2017.zip" for h in hosts], "442b8da7639aecaf257c1dceb8ba8c80"
    )
    voc = acquire(
        "VOCtest_06-Nov-2007.tar",
        [
            "https://data.brainchip.com/dataset-mirror/voc/VOCtest_06-Nov-2007.tar",
            "https://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
        ],
        "b6e924de25625d8de591ea690078ad9f",
    )
    torch.hub.set_dir(str(CACHE / "torch"))
    ck = Path(torch.hub.get_dir()) / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)
    for name, sha in WEIGHTS.values():
        p = acquire(name, ["https://download.pytorch.org/models/" + name], sha)
        if not (ck / name).exists() or digest(ck / name) != sha:
            shutil.copyfile(p, ck / name)
    yield "E1", *dataset(penn, SMOKE)
    yield from split_coco(ann, photos)
    yield "VOC", *external(voc)
    if CROWD:
        yield "CrowdHuman", *external(CROWD, True)


def compare_arms():
    result = []
    for stage in TESTS:
        for arch in WEIGHTS:
            frames = []
            for arm in ARMS:
                d = pd.read_csv(ROOT / arm / stage / arch / "images.csv.gz")
                d = d[
                    (d.condition != "clean")
                    & d.method.isin(["Guard", "Raw", "RawBudget", "Context"])
                ]
                frames.append(d.set_index(["method", "condition", "image_id"]).sort_index())
            verify(
                frames[0].index.equals(frames[1].index) and frames[0]["gt"].equals(frames[1]["gt"]),
                "Unpaired groups",
            )
            n = frames[0].index.get_level_values("image_id").nunique()
            W = boot_weights(n, DRAWS).astype(float)
            for m in ("Guard", "Raw", "RawBudget", "Context"):
                samples = []
                for d in frames:
                    block = [
                        stat(b[["tp", "fp", "gt"]].to_numpy(), W)
                        for _, b in d.loc[m].groupby(level="condition")
                    ]
                    samples.append({v: np.mean([r[v] for r in block], axis=0) for v in block[0]})
                for metric in samples[0]:
                    result.append(
                        dict(
                            stage=stage,
                            detector=arch,
                            method=m,
                            metric=metric,
                            **interval(samples[0][metric] - samples[1][metric]),
                        )
                    )
    pd.DataFrame(result).to_csv(ROOT / "heldout_minus_historical.csv", index=False)


def package():
    (OUT / "PROTOCOL.txt").write_text(__doc__ + "\n" + PROTOCOL, encoding="utf8")
    tables = ["summary", "conditions", "ranking", "paired", "bounds"]
    for name in tables:
        paths = sorted(OUT.glob("*/*/*/" + name + ".csv"))
        verify(len(paths) == len(ARMS) * len(WEIGHTS) * len(TESTS), "incomplete " + name)
        pd.concat(
            [pd.read_csv(p).assign(protocol=p.parents[2].name) for p in paths], ignore_index=True
        ).to_csv(OUT / (name + ".csv"), index=False)
    latency_all = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("heldout/*_latency.csv"))])
    latency_all.to_csv(OUT / "latency.csv", index=False)

    def p95(s):
        return s.quantile(0.95)

    latency_all.groupby(["detector", "device"])[["forward_ms", "post_ms", "total_ms"]].agg(
        ["mean", "median", p95]
    ).to_csv(OUT / "latency_summary.csv")
    t = pd.read_csv(OUT / "summary.csv")
    verify(np.isfinite(t.select_dtypes("number")).all().all(), "invalid summary")
    verify(pd.read_csv(OUT / "bounds.csv").violations.sum() == 0, "count violation")
    say("Verifying outputs and building archives")
    files = [
        p
        for p in sorted(OUT.rglob("*"))
        if p.is_file() and p.suffix != ".tmp" and p.name != "checksums.json"
    ]
    for light in [True, False]:
        dst = BASE / ("VIRE2_" + MODE + ("_analysis.zip" if light else "_audit.zip"))
        items = {p.relative_to(OUT).as_posix(): p for p in files if not light or p.suffix != ".npz"}
        hashes = {k: digest(v) for k, v in items.items()}
        tmp = dst.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for k, p in items.items():
                z.write(
                    p,
                    k,
                    compress_type=(
                        zipfile.ZIP_STORED if p.suffix in [".npz", ".gz"] else zipfile.ZIP_DEFLATED
                    ),
                )
            z.writestr("checksums.json", json.dumps(hashes, indent=1))
        with zipfile.ZipFile(tmp) as z:
            for k, h in hashes.items():
                check = hashlib.sha256()
                with z.open(k) as entry:
                    while buf := entry.read(1048576):
                        check.update(buf)
                verify(check.hexdigest() == h, k)
        tmp.replace(dst)
        say(f"{dst} | {dst.stat().st_size/2**20:.1f} MiB")


PROTOCOL = """VIRE experiment. SMOKE runs must never be used as paper results.
Keep FINAL and VOC separate. The earlier FINAL sample has already been examined.
Rebuilding on these IDs is a replication. Do not describe it as a new blind test.
COCO: disjoint C500 training, H200 threshold development, CHECK engineering, FINAL evaluation.
Penn-Fudan E1 enters training only. Five source-grouped folds calibrate C500 cutoffs.
Primary heldout arm: six development pairs x three levels for E1, C500 and H200.
Training includes clean. Threshold tuning excludes clean. Four disjoint pairs x three levels
are evaluated on CHECK, FINAL and VOC. Individual effects are known, combinations held out.
Historical arm: the same four evaluation pairs also used in development as in the earlier study.
Each arm fits its own trees and thresholds. The arms share only detector predictions.
The arm contrast is descriptive: training volume and corruption composition both change.
Only heldout has latency measurements. input_audit.csv lists accessed conditions by arm.
The earlier evaluation pairs were known to researchers. No prospective novelty is claimed. Noise seed 41021, bootstrap seed 606019.
VOC2007 test: deterministic 800 positive and 200 negative images without difficult persons.
Optional CrowdHuman: eligible subset without ignored boxes. This is not the official benchmark.
COCO matching for person only. Decisions use IoU .50. AP uses .50:.05:.95 before truncation.
Conditions include clean. Summary and paired tables average the 12 degraded views only.
Raw, Score, Geometry, Competition, Density and Context use original or 1/9/13/15/18 features.
Guard, TopK and Gate use the same Context score. LowEta and HighEta scale eta by 0.9 and 1.1.
CapMinus and CapPlus shift K by one. Mix60 and Mix100 retune the cutoff on H200.
RawTuned and RawBudget use H200. Budget matches closest aggregate FP count in development.
Hard, DIoU, Gaussian Soft and Gaussian box Matrix use identical top-100 pre-final-NMS person
candidates. HardContext and HardGuard apply frozen Context trees to Hard survivors with H200
thresholds. Matrix here is a box adaptation, not the original instance-segmentation implementation.
Use HardGuard vs these four controls for the matched candidate comparison.
Bootstrap shared over sources across conditions. low/high are nominal 95% intervals.
low975/high975 are 97.5% per contrast, for the original two-detector primary family only.
Other comparisons exploratory. No threshold tuning on test. diagnostic.json contains a post-hoc
raw threshold maximum. CPU/GPU timing is sequential batch one on CHECK after warmup.
Audit archive contains native predictions, training matrices and split metadata. The lighter
analysis archive excludes NPZ files. Public source photographs and weight files are not bundled.
"""


def main():
    global OUT, CROWD, TESTS, ARM, ROOT, ACCESSED
    src = source_text()
    CROWD = next(INPUT.rglob("annotation_val.odgt"), None)
    if CROWD and next(INPUT.rglob("*.jpg"), None) is None:
        say("Skipping optional CrowdHuman: attach extracted .jpg images with the annotation file")
        CROWD = None
    TESTS = ["CHECK", "FINAL", "VOC"] + (["CrowdHuman"] if CROWD else [])
    config = dict(
        mode=MODE,
        detectors=WEIGHTS,
        device=DEVICE,
        gpu=torch.cuda.get_device_name() if DEVICE == "cuda" else None,
        python=platform.python_version(),
        versions={
            k: version(k)
            for k in [
                "torch",
                "torchvision",
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "pycocotools",
                "Pillow",
            ]
        },
        code=hashlib.sha256(src.encode()).hexdigest(),
        crowd=digest(CROWD) if CROWD else None,
        stages=TESTS,
        conditions={a: {s: names(s, a) for s in list(DEVELOPMENT) + TESTS} for a in ARMS},
        bootstrap=DRAWS,
        seed=KEY_SEED,
        noise_seed=41021,
        features=WIDTHS,
    )
    tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    validate_protocol()
    ROOT = OUT = BASE / ("VIRE2_" + MODE + "_" + tag)
    ACCESSED = defaultdict(list)
    OUT.mkdir(exist_ok=True)
    write(OUT / "config.json", config)
    (OUT / "VIRE2.py").write_text(src, encoding="utf8")
    say(f"Run {tag} | {MODE} | {TESTS} | {OUT}")
    say("Rebuilding from public data. Only compatible checkpoints from this pipeline are reused.")
    if not CROWD:
        say("CrowdHuman not attached. VOC is the automatic external test.")
    # Resume from a saved Kaggle output directory, never from the previous study.
    for d in INPUT.rglob(OUT.name):
        if (
            d.is_dir()
            and (d / "config.json").exists()
            and (d / "config.json").read_bytes() == (OUT / "config.json").read_bytes()
        ):
            for p in d.glob("*/*/*/*.npz"):
                q = OUT / p.relative_to(d)
                if not q.exists():
                    q.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, q)
            say("Resumed compatible predictions from " + str(d))
            break
    nets = {}
    stages = []
    for stage_index, (stage, co, frames) in enumerate(inputs(), 1):
        say(f"Inference stage {stage_index}/{3+len(TESTS)}")
        stages.append(stage)
        say(f"{stage} | {len(frames)} sources")
        if stage == "CHECK":
            bench = frames.clone()
        for arch in WEIGHTS:
            if arch not in nets:
                nets[arch] = detector(arch).to(DEVICE)
            infer(stage, co, frames, arch, nets[arch])
        del frames, co
        gc.collect()
    verify(stages == ["E1", "C500", "H200"] + TESTS, "missing stages")
    for ARM in ARMS:
        OUT = ROOT / ARM
        OUT.mkdir(exist_ok=True)
        for arch in WEIGHTS:
            say(f"Protocol {ARM} | {arch}")
            with threadpool_limits(limits=1):
                models, cuts = fit(arch)
                tune(arch, models, cuts)
                for s in DEVELOPMENT:
                    verify(ACCESSED[ARM, s, arch] == names(s, ARM), "Incorrect development data")
                write(
                    OUT / (arch + "_freeze.json"),
                    dict(
                        trees=digest(OUT / (arch + "_trees.json")),
                        thresholds=digest(OUT / (arch + "_thresholds.json")),
                        inputs={s: ACCESSED[ARM, s, arch] for s in DEVELOPMENT},
                    ),
                )
                for stage in TESTS:
                    evaluate(stage, arch, models, cuts)
            if ARM == "heldout":
                latency(nets[arch], arch, bench, portable(models["Context"]), cuts)
            del models
            gc.collect()
    OUT = ROOT
    checks = []
    for a in ARMS:
        for s in list(DEVELOPMENT) + TESTS:
            for arch in WEIGHTS:
                verify(ACCESSED[a, s, arch] == names(s, a), "Condition audit")
                for item in ACCESSED[a, s, arch]:
                    checks.append(dict(protocol=a, stage=s, detector=arch, condition=item))
    pd.DataFrame(checks).to_csv(ROOT / "input_audit.csv", index=False)
    with threadpool_limits(limits=1):
        compare_arms()
    package()
    say(f"VERIFIED {MODE} | elapsed {(clock()-START)/60:.1f} min")


if __name__ == "__main__":
    stop = threading.Event()

    def heartbeat(event, start):
        while not event.wait(45):
            say(f"Process alive | {(clock()-start)/60:.1f} min elapsed")

    threading.Thread(target=heartbeat, args=(stop, START), daemon=True).start()
    try:
        main()
    finally:
        stop.set()
