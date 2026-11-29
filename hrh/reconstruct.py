"""Seeing through a rotation: EEG -> image embedding -> picture.

Plato's Key (Cheng, Liu, Yau & Re, 2026) transplants one network's hidden states
into another through an orthogonal rotation and a scale. Here the source is the
human brain: for each window of EEG, a rotation + scale (after projecting both
sides onto their top-k principal axes) maps brain activity into the CLIP image
embedding space that an image generator (Kandinsky 2.2) is conditioned on.

Questions:
  1. Is a rotation enough? 200-way identification of the 200 test images, which
     belong to concepts never seen in training (chance 0.5%), compared with an
     unconstrained ridge map and a shuffled-pairs control.
  2. When? Identification as a function of time after stimulus onset.
  3. What does the brain hold at each moment? Pictures generated from the early,
     mid and late windows, with a fixed noise seed per image so that only the
     embedding differs between rows.

Fixed before running: windows, bin width, k and alpha grids (chosen on held-out
training concepts), the 8 displayed images (every 25th test image), seeds.

Usage (GPU machine):  python -m hrh.reconstruct --out $OUT --subjects 1,2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess

import numpy as np

from .data import CONFIG, fetch

TRAIN_IMAGES_URL = ("https://files.de-1.osf.io/v1/resources/y63gw/providers/osfstorage/"
                    "60d837c4f83de2006bb02ccc")          # training_images.zip (0.66 GB)
BIN_MS, T0, T1 = 10, -100, 700
SLIDE_WIDTH, SLIDE_STEP = 40, 10
WINDOWS = {"early": (50, 120), "mid": (120, 250), "late": (250, 600), "all": (50, 600)}
K_GRID = (8, 16, 32, 64, 128, 256)
ALPHA_GRID = np.logspace(-3, 2, 11)                    # relative to the mean eigenvalue
VAL_FRAC = 0.1
SHOW = tuple(range(0, 200, 25))
ENCODER = "kandinsky-community/kandinsky-2-2-prior"
DECODER = "kandinsky-community/kandinsky-2-2-decoder"
TMP = "/content/tmp_recon"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def bin_time(x: np.ndarray, times_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, ch, T) -> (N, ch, n_bins) averaged in BIN_MS bins over [T0, T1)."""
    edges = np.arange(T0, T1 + BIN_MS, BIN_MS)
    out = np.empty(x.shape[:2] + (len(edges) - 1,), np.float32)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (times_ms >= a) & (times_ms < b)
        if not sel.any():
            sel = np.abs(times_ms - (a + b) / 2) == np.abs(times_ms - (a + b) / 2).min()
        out[..., i] = x[..., sel].mean(-1)
    return out, (edges[:-1] + BIN_MS / 2).astype(float)


def prep_subject(n: int, out_dir: str) -> str:
    """Download one subject, average repetitions, bin in time, keep ~170 MB."""
    sub = f"sub-{n:02d}"
    dest = os.path.join(out_dir, f"eeg_{sub}.npz")
    if os.path.exists(dest):
        return dest
    os.makedirs(TMP, exist_ok=True)
    zp = os.path.join(TMP, f"{sub}.zip")
    fetch(CONFIG["SUBJECT_ZIP_URL"] + CONFIG["SUBJECT_ZIPS"][sub], zp)
    subprocess.run(["unzip", "-o", "-q", zp, "-d", TMP], check=True)
    os.remove(zp)
    res = {}
    for split in ("training", "test"):
        p = glob.glob(os.path.join(TMP, "**", f"preprocessed_eeg_{split}.npy"), recursive=True)[0]
        d = np.load(p, allow_pickle=True).item()
        times = np.asarray(d["times"], float)
        if np.median(np.diff(times)) < 0.5:
            times = times * 1000.0
        m = d["preprocessed_eeg_data"].mean(1, dtype=np.float32)     # average repetitions
        del d
        res[split], centres = bin_time(m, times)
        del m
        os.remove(p)
    tmp = dest[:-4] + ".tmp.npz"
    np.savez(tmp, train=res["training"].astype(np.float16), test=res["test"].astype(np.float16),
             times=centres)
    os.replace(tmp, dest)
    print(f"[recon] {sub}: train {res['training'].shape}, test {res['test'].shape}", flush=True)
    return dest


def ensure_images(root: str = "/content/things") -> tuple[list[str], list[str], dict]:
    os.makedirs(root, exist_ok=True)
    meta_p = os.path.join(root, "image_metadata.npy")
    if not os.path.exists(meta_p):
        fetch(CONFIG["IMAGE_METADATA_URL"], meta_p)
    meta = np.load(meta_p, allow_pickle=True).item()

    def resolve(split):
        files = glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True)
        by = {os.path.basename(f): f for f in files}
        names = [os.path.basename(str(f)) for f in meta[f"{split}_img_files"]]
        return [by.get(x) for x in names]

    for split, url in (("train", TRAIN_IMAGES_URL), ("test", CONFIG["TEST_IMAGES_ZIP_URL"])):
        if None in resolve(split):
            zp = os.path.join(root, f"{split}.zip")
            fetch(url, zp)
            subprocess.run(["unzip", "-o", "-q", zp, "-d", root], check=True)
            os.remove(zp)
    tr, te = resolve("train"), resolve("test")
    if None in tr or None in te:
        raise FileNotFoundError("images listed in image_metadata.npy are missing")
    return tr, te, meta


def encode(train_paths: list[str], test_paths: list[str], out_dir: str, bs: int = 64) -> dict:
    """CLIP image embeddings (the generator's conditioning space). Resumable."""
    files = {k: os.path.join(out_dir, f"clip_{k}.npy") for k in ("train", "test", "zero")}
    if all(os.path.exists(f) for f in files.values()):
        return {k: np.load(f).astype(np.float32) for k, f in files.items()}
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    enc = CLIPVisionModelWithProjection.from_pretrained(
        ENCODER, subfolder="image_encoder", torch_dtype=torch.float16).cuda().eval()
    proc = CLIPImageProcessor.from_pretrained(ENCODER, subfolder="image_processor")

    @torch.no_grad()
    def run(paths, dest):
        part = dest + ".part.npy"
        done = list(np.load(part)) if os.path.exists(part) else []
        for i in range(len(done), len(paths), bs):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].cuda().half()
            done.extend(enc(pixel_values=px).image_embeds.float().cpu().numpy())
            if (i // bs) % 20 == 0:
                np.save(part, np.stack(done).astype(np.float16))
                print(f"[recon] clip {len(done)}/{len(paths)}", flush=True)
        np.save(dest, np.stack(done).astype(np.float16))
        if os.path.exists(part):
            os.remove(part)

    for k, paths in (("test", test_paths), ("train", train_paths)):
        if not os.path.exists(files[k]):
            run(paths, files[k])
    with torch.no_grad():
        z = enc(pixel_values=torch.zeros(1, 3, 224, 224, device="cuda", dtype=torch.float16))
    np.save(files["zero"], z.image_embeds.float().cpu().numpy())
    enc.to("cpu")
    torch.cuda.empty_cache()
    return {k: np.load(f).astype(np.float32) for k, f in files.items()}


# ---------------------------------------------------------------------------
# Maps (numpy only; tested in tests/test_reconstruct.py)
# ---------------------------------------------------------------------------

def top_axes(a: np.ndarray, k: int) -> np.ndarray:
    w, v = np.linalg.eigh(a.T @ a)
    return v[:, np.argsort(w)[::-1][:k]]


def rotation_map(x: np.ndarray, y: np.ndarray, k: int, vx=None, vy=None) -> np.ndarray:
    """Centred x (n, D), y (n, E). Orthogonal Procrustes + one scale between the
    top-k principal subspaces. Returns W (D, E) with y_hat = x @ W."""
    vx = top_axes(x, k) if vx is None else vx[:, :k]
    vy = top_axes(y, k) if vy is None else vy[:, :k]
    xk, yk = x @ vx, y @ vy
    u, s, vt = np.linalg.svd(xk.T @ yk)
    scale = s.sum() / max((xk ** 2).sum(), 1e-12)
    return vx @ (scale * (u @ vt)) @ vy.T


class Ridge:
    def __init__(self, x: np.ndarray, y: np.ndarray):
        w, self.v = np.linalg.eigh(x.T @ x)
        self.w = np.clip(w, 0, None)
        self.xty = self.v.T @ (x.T @ y)

    def map(self, rel_alpha: float) -> np.ndarray:
        a = rel_alpha * self.w.mean()
        return self.v @ (self.xty / (self.w + a)[:, None])


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def rank_score(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean fraction of candidates less similar than the correct one (chance 0.5)."""
    s = _unit(pred) @ _unit(true).T
    return float(np.mean((s < np.diag(s)[:, None]).sum(1) / (len(s) - 1)))


def identify(pred: np.ndarray, true: np.ndarray) -> dict:
    s = _unit(pred) @ _unit(true).T
    rank = (s > np.diag(s)[:, None]).sum(1)
    return {"top1": float(np.mean(rank == 0)), "top5": float(np.mean(rank < 5)),
            "correct": (rank == 0).astype(int).tolist()}


def fit_window(xtr, ytr, xte, val_mask, k_grid=K_GRID, alpha_grid=ALPHA_GRID) -> dict:
    """Choose k / alpha on held-out training concepts, refit on all training data,
    predict the test set. Returns centred test predictions per method."""
    def prep(x_fit, others):
        mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-6
        return [(o - mu) / sd for o in (x_fit, *others)]

    fit, val = ~val_mask, val_mask
    xf, xv = prep(xtr[fit], [xtr[val]])
    ym = ytr[fit].mean(0)
    yf, yv = ytr[fit] - ym, ytr[val] - ym
    ks = [k for k in k_grid if k <= min(xf.shape[1], yf.shape[1])]
    vx, vy = top_axes(xf, max(ks)), top_axes(yf, max(ks))
    k_cv = {k: rank_score(xv @ rotation_map(xf, yf, k, vx, vy), yv) for k in ks}
    rd = Ridge(xf, yf)
    a_cv = {float(a): rank_score(xv @ rd.map(a), yv) for a in alpha_grid}
    k, a = max(k_cv, key=k_cv.get), max(a_cv, key=a_cv.get)

    xa, xt = prep(xtr, [xte])
    y = ytr - ytr.mean(0)
    return {"k": int(k), "alpha": a, "val_rotation": k_cv[k], "val_ridge": a_cv[a],
            "rotation": xt @ rotation_map(xa, y, k), "ridge": xt @ Ridge(xa, y).map(a),
            "_xa": xa, "_xt": xt, "_y": y}


def window_features(eeg: np.ndarray, times: np.ndarray, a: float, b: float) -> np.ndarray:
    sel = (times >= a) & (times < b)
    return eeg[:, :, sel].reshape(len(eeg), -1).astype(np.float32)


def concept_split(concepts, frac: float = VAL_FRAC, seed: int = 0) -> np.ndarray:
    c = np.asarray(concepts)
    u = np.unique(c)
    rng = np.random.default_rng(seed)
    held = set(rng.choice(u, int(round(frac * len(u))), replace=False))
    return np.array([x in held for x in c])


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def decode_subject(eeg_path: str, emb: dict, val_mask: np.ndarray, out_dir: str) -> str:
    dest = eeg_path.replace("eeg_", "pred_")
    if os.path.exists(dest):
        return dest
    d = np.load(eeg_path)
    tr, te, times = d["train"], d["test"], d["times"]
    ytr = emb["train"]
    out = {"times": times}
    starts = np.arange(T0, T1 - SLIDE_WIDTH + 1, SLIDE_STEP)
    slide = {"rotation": [], "ridge": [], "centre": (starts + SLIDE_WIDTH / 2).tolist()}
    for s in starts:
        r = fit_window(window_features(tr, times, s, s + SLIDE_WIDTH), ytr,
                       window_features(te, times, s, s + SLIDE_WIDTH), val_mask)
        for m in ("rotation", "ridge"):
            slide[m].append(r[m].astype(np.float32))
    for m in ("rotation", "ridge"):
        out[f"slide_{m}"] = np.stack(slide[m])
    out["slide_centre"] = np.array(slide["centre"])
    meta = {}
    rng = np.random.default_rng(1)
    for w, (a, b) in WINDOWS.items():
        r = fit_window(window_features(tr, times, a, b), ytr, window_features(te, times, a, b),
                       val_mask)
        out[f"{w}_rotation"], out[f"{w}_ridge"] = r["rotation"], r["ridge"]
        perm = rng.permutation(len(r["_y"]))
        out[f"{w}_shuffled"] = r["_xt"] @ rotation_map(r["_xa"], r["_y"][perm], r["k"])
        meta[w] = {k: r[k] for k in ("k", "alpha", "val_rotation", "val_ridge")}
    np.savez(dest, **out, meta=json.dumps(meta))
    print(f"[recon] decoded {os.path.basename(eeg_path)}", flush=True)
    return dest


def summarize(pred_paths: list[str], emb: dict, out_dir: str, n_boot: int = 2000) -> dict:
    yt = emb["test"] - emb["train"].mean(0)
    preds = [np.load(p) for p in pred_paths]
    rng = np.random.default_rng(0)

    def ci(correct):
        c = np.asarray(correct)
        b = [c[rng.integers(0, len(c), len(c))].mean() for _ in range(n_boot)]
        return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

    res = {"n_subjects": len(preds), "chance_top1": 1 / len(yt), "windows": {}, "time": {},
           "selected": [json.loads(str(p["meta"])) for p in preds]}
    for w in WINDOWS:
        res["windows"][w] = {}
        for m in ("rotation", "ridge", "shuffled"):
            per = [identify(p[f"{w}_{m}"], yt) for p in preds]
            grp = identify(np.mean([p[f"{w}_{m}"] for p in preds], 0), yt)
            res["windows"][w][m] = {"group_top1": grp["top1"], "group_top5": grp["top5"],
                                    "group_top1_ci95": ci(grp["correct"]),
                                    "subject_top1": [x["top1"] for x in per]}
    res["time"]["centre_ms"] = preds[0]["slide_centre"].tolist()
    for m in ("rotation", "ridge"):
        g = np.mean([p[f"slide_{m}"] for p in preds], 0)
        res["time"][m] = [identify(g[t], yt)["top1"] for t in range(len(g))]
        res["time"][f"{m}_subjects"] = [[identify(p[f"slide_{m}"][t], yt)["top1"]
                                         for t in range(len(g))] for p in preds]
    with open(os.path.join(out_dir, "recon_summary.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def render(pred_paths: list[str], emb: dict, test_paths: list[str], out_dir: str,
           steps: int = 30, guidance: float = 4.0) -> None:
    import torch
    from diffusers import KandinskyV22Pipeline
    figs = os.path.join(out_dir, "images_v2")
    os.makedirs(figs, exist_ok=True)
    mu = emb["train"].mean(0)
    norm = float(np.linalg.norm(emb["train"], axis=1).mean())
    # Noise shrinks the fitted scale, so the decoded deviation from the mean embedding is
    # tiny and every picture becomes the average image. Restore the typical deviation
    # size; the direction (all the information that came from the brain) is unchanged.
    dev = float(np.linalg.norm(emb["train"] - mu, axis=1).mean())
    preds = [np.load(p) for p in pred_paths]
    jobs = [("true", None, i) for i in SHOW]
    jobs += [(m, w, i) for m in ("rotation", "ridge") for w in WINDOWS for i in SHOW]
    todo = [j for j in jobs if not os.path.exists(os.path.join(figs, _name(*j)))]
    if todo:
        pipe = KandinskyV22Pipeline.from_pretrained(DECODER, torch_dtype=torch.float16).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        neg = torch.tensor(emb["zero"]).half().cuda()
        for n, (m, w, i) in enumerate(todo):
            if m == "true":
                e = emb["test"][i]
            else:
                c = np.mean([p[f"{w}_{m}"][i] for p in preds], 0)
                e = mu + c / np.linalg.norm(c) * dev
                e = e / np.linalg.norm(e) * norm
            g = torch.Generator("cuda").manual_seed(int(i))
            img = pipe(image_embeds=torch.tensor(e[None]).half().cuda(), negative_image_embeds=neg,
                       height=512, width=512, num_inference_steps=steps,
                       guidance_scale=guidance, generator=g).images[0]
            img.save(os.path.join(figs, _name(m, w, i)))
            if n % 8 == 0:
                print(f"[recon] image {n + 1}/{len(todo)}", flush=True)
        del pipe
        torch.cuda.empty_cache()
    _grid(figs, test_paths, out_dir)


def _name(m, w, i):
    return f"{m}_{w or 'emb'}_{i:03d}.png"


def _grid(figs: str, test_paths: list[str], out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    for m in ("rotation", "ridge"):
        rows = [("seen", None), ("decoder ceiling", "true")] + \
               [(f"{w}\n{a}–{b} ms", w) for w, (a, b) in WINDOWS.items()]
        fig, ax = plt.subplots(len(rows), len(SHOW), figsize=(1.6 * len(SHOW), 1.7 * len(rows)))
        for r, (label, key) in enumerate(rows):
            for c, i in enumerate(SHOW):
                if key is None:
                    im = Image.open(test_paths[i]).convert("RGB")
                elif key == "true":
                    im = Image.open(os.path.join(figs, _name("true", None, i)))
                else:
                    im = Image.open(os.path.join(figs, _name(m, key, i)))
                ax[r, c].imshow(im)
                ax[r, c].set_xticks([])
                ax[r, c].set_yticks([])
                for s in ax[r, c].spines.values():
                    s.set_visible(False)
            ax[r, 0].set_ylabel(label, fontsize=9, rotation=0, ha="right", va="center")
        fig.subplots_adjust(wspace=0.04, hspace=0.06, left=0.12)
        fig.savefig(os.path.join(out_dir, f"recon_grid_{m}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_time(res: dict, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array(res["time"]["centre_ms"])
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for m, col, lab in (("rotation", "#2a78d6", "rotation + scale"), ("ridge", "#8a8984", "ridge")):
        y = 100 * np.array(res["time"][m])
        ax.plot(t, y, color=col, lw=2)
        ax.text(t[-1] + 8, y[-1], lab, color="#333", fontsize=8, va="center")
    ax.axhline(100 * res["chance_top1"], color="#bbb", lw=1, ls="--")
    ax.text(t[0], 100 * res["chance_top1"] + 0.3, "chance", fontsize=7, color="#888")
    ax.axvline(0, color="#ddd", lw=1)
    ax.set_xlabel("time after onset (ms)")
    ax.set_ylabel("200-way top-1 (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "recon_time.png"), dpi=200)
    plt.close(fig)


def run(out: str, subjects: list[int], render_images: bool = True) -> dict:
    out_dir = os.path.join(out, "recon")
    os.makedirs(out_dir, exist_ok=True)
    tr_paths, te_paths, meta = ensure_images()
    emb = encode(tr_paths, te_paths, out_dir)
    val = concept_split(meta["train_img_concepts"])
    preds = [decode_subject(prep_subject(s, out_dir), emb, val, out_dir) for s in subjects]
    res = summarize(preds, emb, out_dir)
    plot_time(res, out_dir)
    for w, v in res["windows"].items():
        print(f"[recon] {w:5s} top-1  rotation {100 * v['rotation']['group_top1']:.1f}%  "
              f"ridge {100 * v['ridge']['group_top1']:.1f}%  "
              f"shuffled {100 * v['shuffled']['group_top1']:.1f}%  (chance 0.5%)", flush=True)
    if render_images:
        render(preds, emb, te_paths, out_dir)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects", default="1,2")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    run(a.out, [int(s) for s in a.subjects.split(",")], not a.no_render)
