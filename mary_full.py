"""
Mary's Room, full experiment on BLIP-2 / OPT-2.7B (frozen language model).

Question: can a text-only model's knowledge of a colour predict what SEEING that colour does to the
same language model, for colours the mapping was never fitted on?

Pipeline
  A. ~150 named colours. For each: a SEEING run (solid patch + question) and a KNOWING run
     (text only: "The patch is <name>." + the same question). Record the residual stream at the
     last token, every layer.
  B. Leave-one-hue-sector-out: fit a map KNOWING -> SEEING on all other sectors, predict the held-out
     sector. Red is one of the sectors (hue 345-15 degrees).
  C. Transplant: show the model a GRAY patch, overwrite the last-token residual at layer L with
     a candidate state, and compare its colour judgement with the judgement it makes when it really
     sees the colour.

Conditions (prediction and transplant)
  real        the genuine seeing state (ceiling; transplant only)
  translated  KNOWING state pushed through the held-out map            <- the Mary / RoboMary test
  raw         KNOWING state used directly, no map                      <- "textbook red, transplanted raw"
  shuffled    map fitted on shuffled colour pairings                   <- control
  random      random direction with the same norm as 'translated'      <- control
  none        gray patch, nothing transplanted (floor; transplant only)

Hyperparameters below were fixed before any run. Do not tune them on the results.

Every run writes to its own folder mary_out/full_<date>_<time>/ : run_log.txt (everything printed),
all tables as CSV, the raw states, the settings and library versions, and the figure.

Run:        python mary_full.py            (needs torch, transformers, pillow, numpy, matplotlib)
Self-test:  python mary_full.py --selftest (numpy only; checks the analysis code on synthetic data)
"""
import colorsys
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

VLM_ID = "Salesforce/blip2-opt-2.7b"
QUESTION = "Question: What color is this? Answer:"
N_COLORS = 150                      # most common names in the xkcd colour survey
PATCH_LAYERS = [4, 8, 12, 16, 20, 24, 28]
PCA_K = 32                          # map: PCA on KNOWING states, then ridge to SEEING states
RIDGE_LAMBDA = 0.1                  # relative to mean eigenvalue
GRAY = (128, 128, 128)
SEED = 0
BASIC = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "gray", "black", "white"]
SKIP_WORDS = {"puke", "poop", "shit", "vomit", "snot", "baby", "barf", "booger", "piss", "diarrhea"}
CONDITIONS = ["real", "translated", "raw", "shuffled", "random", "none"]


class Tee:
    """Write everything printed (stdout and stderr) to the console and to a log file."""
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh
    def write(self, text):
        self.stream.write(text)
        self.fh.write(text)
        self.fh.flush()
    def flush(self):
        self.stream.flush()
        self.fh.flush()


def start_run(prefix):
    """Create a timestamped output folder and send all console output to run_log.txt inside it."""
    out = Path("mary_out") / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "run_log.txt", "w", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.stdout, fh), Tee(sys.stderr, fh)
    print(f"Output folder: {out.resolve()}")
    return out


# ----------------------------------------------------------------------------- colours
def srgb_to_lab(rgb):
    """rgb in 0..1 -> CIELAB (D65)."""
    c = np.asarray(rgb, dtype=np.float64)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = m @ c / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def sector_of(rgb):
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    if s < 0.25 or v < 0.2:
        return "achromatic"
    return f"hue{int(((h * 360 + 15) % 360) // 30) * 30:03d}"       # hue000 = red (345..15 degrees)


def load_colors():
    from matplotlib.colors import XKCD_COLORS, to_rgb
    items = list(XKCD_COLORS.items())[::-1]                           # most popular names first
    out = []
    for key, hexv in items:
        name = key.replace("xkcd:", "")
        if any(w in SKIP_WORDS for w in name.split()) or "/" in name:
            continue
        rgb = to_rgb(hexv)
        out.append({"name": name, "rgb": rgb, "lab": srgb_to_lab(rgb), "sector": sector_of(rgb)})
        if len(out) == N_COLORS:
            break
    return out


# ----------------------------------------------------------------------------- map and metrics (numpy)
def fit_map(K, S, shuffle_rng=None):
    """K, S: [n, d] train states. Returns a function k -> predicted s."""
    if shuffle_rng is not None:
        S = S[shuffle_rng.permutation(len(S))]
    mu_k, mu_s = K.mean(0), S.mean(0)
    X, Y = K - mu_k, S - mu_s
    _, sv, vt = np.linalg.svd(X, full_matrices=False)
    k = min(PCA_K, len(K) - 2)
    V = vt[:k].T                                                       # [d, k]
    Z = X @ V                                                          # [n, k]
    alpha = RIDGE_LAMBDA * float(np.mean(sv[:k] ** 2))
    W = np.linalg.solve(Z.T @ Z + alpha * np.eye(k), Z.T @ Y)          # [k, d]
    return (lambda q: (q - mu_k) @ V @ W + mu_s), mu_k, mu_s


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def retrieval(pred_centered, S_centered, true_idx, labs):
    """Which genuinely-seen colour is the prediction closest to? Returns top1, top5, deltaE of nearest."""
    sims = S_centered @ pred_centered / (np.linalg.norm(S_centered, axis=1) * np.linalg.norm(pred_centered) + 1e-12)
    order = np.argsort(-sims)
    nearest = int(order[0])
    return int(nearest == true_idx), int(true_idx in order[:5]), float(np.linalg.norm(labs[nearest] - labs[true_idx]))


def js_divergence(p, q):
    p, q = np.asarray(p, np.float64) + 1e-12, np.asarray(q, np.float64) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def candidates(K, S, colors, rng):
    """Leave-one-sector-out. Returns cand[cond][layer_index] = [n, d] candidate SEEING states, plus mu_s per fold."""
    n, n_layers, d = S.shape
    sectors = sorted({c["sector"] for c in colors})
    sec = np.array([c["sector"] for c in colors])
    cand = {c: np.zeros_like(S) for c in ["translated", "raw", "shuffled", "random"]}
    mu_s_all = np.zeros_like(S)
    for held in sectors:
        test, train = np.where(sec == held)[0], np.where(sec != held)[0]
        for l in range(n_layers):
            f, mu_k, mu_s = fit_map(K[train, l], S[train, l])
            f_shuf, _, _ = fit_map(K[train, l], S[train, l], shuffle_rng=rng)
            for i in test:
                t = f(K[i, l])
                cand["translated"][i, l] = t
                cand["raw"][i, l] = mu_s + (K[i, l] - mu_k)
                cand["shuffled"][i, l] = f_shuf(K[i, l])
                r = rng.standard_normal(d)
                cand["random"][i, l] = mu_s + r / np.linalg.norm(r) * np.linalg.norm(t - mu_s)
                mu_s_all[i, l] = mu_s
    return cand, mu_s_all


def prediction_table(cand, mu_s_all, S, colors):
    labs = np.stack([c["lab"] for c in colors])
    rows = []
    n, n_layers, _ = S.shape
    for cond, C in cand.items():
        for l in range(n_layers):
            for i in range(n):
                mu = mu_s_all[i, l]
                top1, top5, de = retrieval(C[i, l] - mu, S[:, l] - mu, i, labs)
                rows.append({"cond": cond, "layer": l, "color": colors[i]["name"], "sector": colors[i]["sector"],
                             "cos": cosine(C[i, l] - mu, S[i, l] - mu), "top1": top1, "top5": top5, "nearest_dE": de})
    return rows


def summarize(rows, keys, value_cols):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in sorted(groups.items(), key=lambda kv: kv[0]):          # layers sort numerically
        row = dict(zip(keys, g))
        row["n"] = len(rs)
        for v in value_cols:
            row[v] = float(np.mean([r[v] for r in rs]))
        out.append(row)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- self-test (no torch needed)
def selftest():
    out = start_run("selftest")
    rng = np.random.default_rng(0)
    colors = load_colors()
    n, d = len(colors), 64
    labs = np.stack([c["lab"] for c in colors]) / 50.0
    A, B = rng.standard_normal((3, d)), rng.standard_normal((3, d))
    K = (labs @ A + 0.05 * rng.standard_normal((n, d)))[:, None, :] + 5.0      # 'knowing' = one linear code of colour
    S = (labs @ B + 0.05 * rng.standard_normal((n, d)))[:, None, :] - 3.0      # 'seeing'  = a different linear code
    cand, mu = candidates(K, S, colors, rng)
    table = summarize(prediction_table(cand, mu, S, colors), ["cond"], ["cos", "top1", "top5", "nearest_dE"])
    for r in table:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    by = {r["cond"]: r for r in table}
    assert by["translated"]["cos"] > 0.8 > by["shuffled"]["cos"], "translated map should beat shuffled on synthetic data"
    assert by["translated"]["cos"] > by["raw"]["cos"] and by["translated"]["cos"] > by["random"]["cos"]
    print("sectors:", {s: sum(c["sector"] == s for c in colors) for s in sorted({c["sector"] for c in colors})})
    write_csv(out / "selftest_summary.csv", table)
    print("self-test passed")


# ----------------------------------------------------------------------------- main experiment
def main():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Blip2ForConditionalGeneration

    out_dir = start_run("full")
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    colors = load_colors()
    print(f"{len(colors)} colours; sectors:",
          {s: sum(c['sector'] == s for c in colors) for s in sorted({c['sector'] for c in colors})})

    device = "cuda"
    vlm = Blip2ForConditionalGeneration.from_pretrained(VLM_ID, dtype=torch.float16).to(device).eval()
    processor = AutoProcessor.from_pretrained(VLM_ID)
    tok = processor.tokenizer
    layers = vlm.language_model.model.decoder.layers
    n_layers = len(layers)
    basic_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in BASIC]

    captured, patch = {}, {"layer": None, "vec": None}

    def make_hook(i):
        def hook(_m, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            if patch["layer"] == i:
                hidden[:, -1, :] = patch["vec"].to(hidden.dtype)
            captured[i] = hidden[0, -1].detach().float().cpu()
            return out
        return hook
    for i, layer in enumerate(layers):
        layer.register_forward_hook(make_hook(i))

    def states():
        return torch.stack([captured[i] for i in range(n_layers)]).numpy()

    def judgement(logits_last):
        """Distribution over basic colour words at the answer position, and the full-vocabulary top token."""
        lg = logits_last.float()
        return torch.softmax(lg[basic_ids], dim=0).cpu().numpy(), int(lg.argmax())

    def vlm_inputs(rgb):
        img = Image.new("RGB", (224, 224), tuple(int(round(255 * x)) for x in rgb))
        return processor(images=img, text=QUESTION, return_tensors="pt").to(device, torch.float16)

    # ---- A. record SEEING and KNOWING states
    n = len(colors)
    S = np.zeros((n, n_layers, vlm.language_model.config.hidden_size), dtype=np.float32)
    K = np.zeros_like(S)
    real_p, real_top = [], []
    with torch.no_grad():
        for i, c in enumerate(colors):
            out = vlm(**vlm_inputs(c["rgb"]))
            S[i] = states()
            p, top = judgement(out.logits[0, -1])
            real_p.append(p); real_top.append(top)
            ids = tok(f"The patch is {c['name']}. {QUESTION}", return_tensors="pt").to(device)
            vlm.language_model(**ids)
            K[i] = states()
            if i % 25 == 0:
                print(f"  recorded {i + 1}/{n}  ({c['name']}: sees '{BASIC[int(p.argmax())]}')  {time.time() - t0:.0f}s")
    np.savez_compressed(out_dir / "mary_states.npz", S=S.astype(np.float16), K=K.astype(np.float16),
                        names=np.array([c["name"] for c in colors]))
    seen_word = [BASIC[int(p.argmax())] for p in real_p]
    print("what the model says when it really sees each colour:", {w: seen_word.count(w) for w in BASIC})
    write_csv(out_dir / "mary_colors.csv", [
        {"name": c["name"], "r": round(c["rgb"][0], 4), "g": round(c["rgb"][1], 4), "b": round(c["rgb"][2], 4),
         "L": round(float(c["lab"][0]), 2), "a": round(float(c["lab"][1]), 2), "b_lab": round(float(c["lab"][2]), 2),
         "sector": c["sector"], "really_sees": seen_word[i],
         **{f"p_{w}": round(float(real_p[i][j]), 5) for j, w in enumerate(BASIC)}}
        for i, c in enumerate(colors)])

    # ---- B. held-out prediction
    cand, mu_s_all = candidates(K, S, colors, rng)
    pred_rows = prediction_table(cand, mu_s_all, S, colors)
    write_csv(out_dir / "mary_prediction_rows.csv", pred_rows)
    pred_summary = summarize(pred_rows, ["cond", "layer"], ["cos", "top1", "top5", "nearest_dE"])
    pred_red = summarize([r for r in pred_rows if r["sector"] == "hue000"], ["cond", "layer"], ["cos", "top1", "top5", "nearest_dE"])
    print(f"prediction done  {time.time() - t0:.0f}s")

    # ---- C. transplant into a gray-patch run
    gray = vlm_inputs(tuple(x / 255 for x in GRAY))
    trans_rows = []
    with torch.no_grad():
        patch["layer"] = None
        base_p, base_top = judgement(vlm(**gray).logits[0, -1])
        print(f"gray patch, nothing transplanted: model says '{BASIC[int(base_p.argmax())]}'")
        for L in PATCH_LAYERS:
            for i, c in enumerate(colors):
                for cond in CONDITIONS:
                    if cond == "none":
                        p, top = base_p, base_top
                    else:
                        vec = S[i, L] if cond == "real" else cand[cond][i, L]
                        patch["layer"], patch["vec"] = L, torch.from_numpy(vec).to(device)
                        p, top = judgement(vlm(**gray).logits[0, -1])
                        patch["layer"] = None
                    trans_rows.append({"cond": cond, "layer": L, "color": c["name"], "sector": c["sector"],
                                       "same_word": int(p.argmax() == real_p[i].argmax()),
                                       "same_token": int(top == real_top[i]),
                                       "js": js_divergence(p, real_p[i]),
                                       "says": BASIC[int(p.argmax())], "really_sees": seen_word[i]})
            print(f"  transplant layer {L} done  {time.time() - t0:.0f}s")
    write_csv(out_dir / "mary_transplant_rows.csv", trans_rows)
    trans_summary = summarize(trans_rows, ["cond", "layer"], ["same_word", "same_token", "js"])
    trans_red = summarize([r for r in trans_rows if r["sector"] == "hue000"], ["cond", "layer"], ["same_word", "same_token", "js"])

    import transformers
    settings = {"model": VLM_ID, "question": QUESTION, "n_colors": n, "pca_k": PCA_K, "ridge_lambda": RIDGE_LAMBDA,
                "patch_layers": PATCH_LAYERS, "gray": GRAY, "seed": SEED, "basic_words": BASIC,
                "gray_baseline_says": BASIC[int(base_p.argmax())],
                "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
                "python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0),
                "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0))}
    with open(out_dir / "mary_summary.json", "w", encoding="utf-8") as fh:
        json.dump({"settings": settings, "prediction_all": pred_summary, "prediction_red": pred_red,
                   "transplant_all": trans_summary, "transplant_red": trans_red}, fh, indent=1)
    write_csv(out_dir / "mary_prediction_summary.csv", pred_summary)
    write_csv(out_dir / "mary_prediction_summary_red.csv", pred_red)
    write_csv(out_dir / "mary_transplant_summary.csv", trans_summary)
    write_csv(out_dir / "mary_transplant_summary_red.csv", trans_red)

    # ---- print the tables that matter
    def show(title, table, cols, layers_only=None):
        print(f"\n== {title}")
        print("cond        layer    n   " + "   ".join(f"{c:>10s}" for c in cols))
        for r in table:
            if layers_only and r["layer"] not in layers_only:
                continue
            print(f"{r['cond']:11s} {r['layer']:5d} {r['n']:4d}   " + "   ".join(f"{r[c]:10.3f}" for c in cols))
    show("PREDICTION, all held-out colours", pred_summary, ["cos", "top1", "top5", "nearest_dE"], PATCH_LAYERS)
    show("PREDICTION, red sector only", pred_red, ["cos", "top1", "top5", "nearest_dE"], PATCH_LAYERS)
    show("TRANSPLANT, all colours (agreement with really seeing it)", trans_summary, ["same_word", "same_token", "js"])
    show("TRANSPLANT, red sector only", trans_red, ["same_word", "same_token", "js"])

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for cond in ["translated", "raw", "shuffled", "random"]:
        rs = [r for r in pred_summary if r["cond"] == cond]
        ax[0].plot([r["layer"] for r in rs], [r["cos"] for r in rs], marker="o", ms=3, label=cond)
    ax[0].set(xlabel="layer", ylabel="cosine with the genuine seeing state (centred)", title="Held-out prediction")
    ax[0].legend()
    for cond in CONDITIONS:
        rs = [r for r in trans_summary if r["cond"] == cond]
        ax[1].plot([r["layer"] for r in rs], [r["same_word"] for r in rs], marker="o", label=cond)
    ax[1].set(xlabel="layer transplanted", ylabel="same colour word as when really seeing", title="Transplant into a gray patch", ylim=(0, 1.02))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "mary_results.png", dpi=160)
    fig.savefig(out_dir / "mary_results.pdf")
    print(f"\nTotal time {time.time() - t0:.0f}s. Everything is in: {out_dir.resolve()}")
    for f in sorted(out_dir.iterdir()):
        print(f"   {f.name}")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
