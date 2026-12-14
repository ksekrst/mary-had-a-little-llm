"""
Mary's Room, strengthening run. Same site, same transplant and same decision rule as mary_v3.py and
mary_llm.py, with three additions that answer the objections the first runs leave open.

Run (no new downloads; needs mary_full.py, mary_v3.py and mary_llm.py in the same folder):
    python mary_plus.py             both model pairs, one after the other (about 2.5 hours on the RTX 4080)
    python mary_plus.py blip        one pair only, about 45 minutes
    python mary_plus.py qwen        one pair only, about 90 minutes
Each pair runs in its own process and writes to its own folder, so a problem in one cannot stop or
damage the other. Results for the primary layer are printed and saved after the first third of each run.

1. A better-read Mary.  In the first runs the text model knew a colour only by its NAME, and the map
   from text to seeing states was linear. Here the text model reads four "books" about each colour:
       name   the colour name                              (as before)
       rgb    the colour's RGB values, written as text
       hex    its hex code, written as text
       hsl    its hue, saturation and lightness, written as text
       all    the four together
   Each book is tried two ways:
       txt_<book>   text states -> seeing states directly (linear or RBF kernel on the text states)
       two_<book>   text states -> position in colour space (CIELAB) -> seeing states
                    (the text model locates the colour; the step from position to seeing state is
                     the same map as phys_rbf, fitted on the kept colours)
   Every one has its own shuffled control (txtsh_<book>, twosh_<book>). Ridge strength, kernel and
   text layer are chosen by leave-one-out on the kept colours only, from a wider grid than before.
   The script also reports how well each book lets the colour be located (decode error in Delta E).

2. How wide can the blind spot be?  One series of rooms, from Hume to Jackson:
       shade     single shades withheld (10 random folds; identical folds to "random" before)
       arc030    one 30-degree hue sector withheld (as "sector" before, chromatic colours)
       arc090    the sector and one neighbour on each side withheld
       arc150    two neighbours on each side
       arc210    three neighbours on each side
       grays     every hue withheld, only the grays kept (as "bw" before)
   In each room the colours of the central sector are tested. The summary curve uses the 140
   chromatic colours in every room, so the points are comparable.

3. What the model then says, in its own words: greedy continuation for the red sector under each
   condition (demo table, a few tokens).

Decision rule, fixed before this run and the same as before
   A map passes in a room only if it beats mean_tokens, nn_tokens, raw_text and its own shuffled
   control on BOTH the colour word and the shade distance (paired bootstrap over colours, 95%
   interval above 0). Primary: room arc030, layer 0. Everything else is secondary.
   Ten text-derived maps are tested, and their options were widened after the first runs to give
   text every chance. So a text map that still fails is strong evidence; one that passes counts
   only if it passes in both models, and must be reported as found in a second, wider search.

Sanity check built in: phys_rbf, nn_tokens and mean_tokens in room arc030 are computed exactly as in
the first runs, so their numbers must match the earlier "sector" results for the chromatic sectors.

Outputs: mary_out/plus_<model>_<date>_<time>/  (tables are rewritten after every room, so a late
crash loses nothing).
"""
import colorsys
import gc
import json
import sys
import time

import numpy as np

from mary_full import BASIC, GRAY, SEED, js_divergence, load_colors, start_run, summarize, write_csv
from mary_v3 import LAMBDAS, SIGMAS, TEMPLATES, TEXT_LAYERS, lin_kernel, nearest_seen, rbf_kernel

INJECT_LAYERS = [0, 4, 12]                          # layer 0 first: it is the primary analysis
PRIMARY_LAYER = 0
PRIMARY_SCHEME = "arc030"
TEXT_LAMBDAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
TEXT_SIGMA_MULT = [0.5, 1.0, 2.0]                   # RBF width on text states, as multiples of the median distance
N_RANDOM_FOLDS = 10
N_BOOT = 5000
DEMO_TOKENS = 6
BOOK_TEMPLATES = {
    "name": TEMPLATES,
    "rgb": ["The color with RGB values ({r}, {g}, {b})", "rgb({r}, {g}, {b}) is a shade of",
            "A wall painted in the color rgb({r}, {g}, {b}) looks", "Red {r}, green {g}, blue {b}. The name of this color is"],
    "hex": ["The color {hex}", "The hex color code {hex} is a shade of",
            "A wall painted in the color {hex} looks", "Color code {hex}. The name of this color is"],
    "hsl": ["The color with hue {h} degrees, saturation {s} percent and lightness {l} percent", "hsl({h}, {s}%, {l}%) is a shade of",
            "A wall painted in the color hsl({h}, {s}%, {l}%) looks",
            "Hue {h} degrees, saturation {s} percent, lightness {l} percent. The name of this color is"],
}
BOOKS = ["name", "rgb", "hex", "hsl", "all"]
SCHEMES = ["shade", "arc030", "arc090", "arc150", "arc210", "grays"]
WIDTH = {"shade": 0, "arc030": 30, "arc090": 90, "arc150": 150, "arc210": 210, "grays": 360}
SCHEME_LABEL = {"shade": "single shades withheld", "arc030": "30 degrees of hue withheld", "arc090": "90 degrees withheld",
                "arc150": "150 degrees withheld", "arc210": "210 degrees withheld", "grays": "every hue withheld (only grays kept)"}
PHYS_MAPS = ["phys_rbf", "phys_lin"]
TEXT_MAPS = [f"{k}_{b}" for b in BOOKS for k in ("txt", "two")]
TESTED_MAPS = PHYS_MAPS + TEXT_MAPS
CONTROL_MAPS = ["shuffled_rbf", "shuffled_phys"] + [f"{k}sh_{b}" for b in BOOKS for k in ("txt", "two")]
BASE_MAPS = ["nn_tokens", "mean_tokens", "raw_text"]
ALL_MAPS = TESTED_MAPS + BASE_MAPS + CONTROL_MAPS
CONDITIONS = ["real_full"] + TESTED_MAPS + BASE_MAPS + CONTROL_MAPS + ["none"]
DEMO_CONDS = ["phys_rbf", "two_name", "txt_name", "two_rgb", "txt_rgb", "nn_tokens", "raw_text"]


def control_of(m):
    if m == "phys_rbf":
        return "shuffled_rbf"
    if m == "phys_lin":
        return "shuffled_phys"
    kind, book = m.split("_", 1)
    return f"{kind}sh_{book}"


# ============================================================================ analysis (numpy only)
def book_fields(c):
    r, g, b = (int(round(255 * x)) for x in c["rgb"])
    h, l, s = colorsys.rgb_to_hls(*c["rgb"])
    return {"name": c["name"], "r": r, "g": g, "b": b, "hex": f"#{r:02x}{g:02x}{b:02x}",
            "h": int(round(360 * h)) % 360, "s": int(round(100 * s)), "l": int(round(100 * l))}


def make_schemes(colors, rng):
    sec = np.array([c["sector"] for c in colors])
    n = len(colors)
    hues = sorted({s for s in sec if s != "achromatic"})               # hue000, hue030, ... in hue order
    H = len(hues)
    perm = rng.permutation(n)                                          # first draw: same folds as "random" in the first runs
    schemes = {"shade": [(np.sort(p), np.sort(np.setdiff1d(perm, p))) for p in np.array_split(perm, N_RANDOM_FOLDS)]}
    for k, label in [(0, "arc030"), (1, "arc090"), (2, "arc150"), (3, "arc210")]:
        folds = []
        for c_idx, h in enumerate(hues):
            blind = [hues[(c_idx + j) % H] for j in range(-k, k + 1)]
            folds.append((np.where(sec == h)[0], np.where(~np.isin(sec, blind))[0]))
        schemes[label] = folds
    schemes["grays"] = [(np.where(sec != "achromatic")[0], np.where(sec == "achromatic")[0])]
    return schemes


def rbf(a, b, sigma):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2))


def prep(options):
    """options: list of (label, G_train [m,m], G_test [t,m]) -> eigendecompositions, reused for several targets."""
    out = []
    for label, G, Gt in options:
        eig, U = np.linalg.eigh(G)
        out.append((label, U, np.clip(eig, 0.0, None), Gt))
    return out


def krr_fit(prepped, Y, lambdas, Gt_list=None):
    """Kernel ridge. Picks the option and ridge strength with the lowest leave-one-out error on the
    training colours, returns predictions for the test colours (optionally with other test kernels)."""
    best = None
    for k, (label, U, eig, Gt) in enumerate(prepped):
        scale = float(eig.mean()) + 1e-12
        UtY = U.T @ Y
        for lam in lambdas:
            alpha = lam * scale
            shrink = eig / (eig + alpha)
            fitted = (U * shrink) @ UtY
            h = np.einsum("ij,j,ij->i", U, shrink, U)
            loo = float(np.mean(((Y - fitted) / np.clip(1.0 - h, 1e-6, None)[:, None]) ** 2))
            if best is None or loo < best["loo"]:
                best = {"loo": loo, "label": label, "lam": lam, "U": U, "inv": 1.0 / (eig + alpha), "UtY": UtY,
                        "Gt": Gt if Gt_list is None else Gt_list[k]}
    pred = (best["Gt"] @ best["U"]) * best["inv"] @ best["UtY"]
    return pred, best["label"], best["lam"]


def text_options(Kb, train, test):
    """Kernels on the text states of one book: linear and RBF, for every candidate text layer."""
    opts = []
    for l in TEXT_LAYERS:
        X = Kb[l].astype(np.float64)
        mu = X[train].mean(0)
        A, B = X[train] - mu, X[test] - mu
        G, Gt = A @ A.T, B @ A.T
        opts.append((f"L{l}_linear", G, Gt))
        da, db = np.diag(G), (B * B).sum(1)
        d2 = np.clip(da[:, None] + da[None, :] - 2 * G, 0.0, None)
        d2t = np.clip(db[:, None] + da[None, :] - 2 * Gt, 0.0, None)
        med = float(np.median(d2[np.triu_indices(len(train), 1)])) if len(train) > 1 else 1.0
        med = max(med, 1e-12)
        for m in TEXT_SIGMA_MULT:
            opts.append((f"L{l}_rbf_x{m:g}", np.exp(-d2 / (2 * med * m * m)), np.exp(-d2t / (2 * med * m * m))))
    return opts


def join_books(K_books):
    """Book 'all': the four books side by side, each scaled to the same average size."""
    out = {}
    for l in TEXT_LAYERS:
        parts = []
        for b in BOOK_TEMPLATES:
            X = K_books[b][l].astype(np.float64)
            X = X - X.mean(0)
            parts.append(X / (np.sqrt((X ** 2).sum(1).mean()) + 1e-12))
        out[l] = np.concatenate(parts, axis=1)
    return out


def build_candidates(S, K_books, K_raw, colors, folds, scheme, layer, rng):
    """S [n, P, d] genuine image-token states at the inject layer. K_books[book][text_layer] = [n, d_text].
    K_raw [n, d]: the vision-language model's own text-only name state at the inject layer (raw_text only).
    Returns candidates for every held-out colour, plus diagnostics."""
    n, P, d = S.shape
    flat = S.reshape(n, -1).astype(np.float64)
    labs = np.stack([c["lab"] for c in colors]).astype(np.float64)
    phys = np.concatenate([labs / 100.0, np.array([c["rgb"] for c in colors], dtype=np.float64)], axis=1)
    phys = (phys - phys.mean(0)) / (phys.std(0) + 1e-9)
    _, sf, Qt = np.linalg.svd(flat, full_matrices=False)               # all targets lie in the row space of `flat`
    Q = Qt[sf > sf[0] * 1e-10]
    C = flat @ Q.T
    cand = {m: np.zeros((n, P, d), dtype=np.float32) for m in ALL_MAPS}
    tested = np.zeros(n, dtype=bool)
    de_kept = np.zeros(n)
    chosen, decode_rows, pred_rows = [], [], []
    for f_id, (test, train) in enumerate(folds):
        mu_c = C[train].mean(0)
        Yc = C[train] - mu_c
        back = lambda coords: ((coords + mu_c) @ Q).reshape(-1, P, d)
        preds = {}

        def fit(name, prepped, Y, lambdas, Gt_list=None, record=True):
            p, label, lam = krr_fit(prepped, Y, lambdas, Gt_list)
            preds[name] = back(p)
            if record:
                chosen.append({"scheme": scheme, "layer": layer, "fold": f_id, "map": name, "option": label, "lambda": lam})

        rbf_p = prep([(f"sigma_{s:g}",) + rbf_kernel(labs, train, test, s) for s in SIGMAS])
        lin_p = prep([("lab+rgb",) + lin_kernel(phys, train, test)])
        perm = rng.permutation(len(train))
        fit("phys_rbf", rbf_p, Yc, LAMBDAS)
        fit("phys_lin", lin_p, Yc, LAMBDAS)
        fit("shuffled_rbf", rbf_p, Yc[perm], LAMBDAS, record=False)
        fit("shuffled_phys", lin_p, Yc[perm], LAMBDAS, record=False)

        lab_mu = labs[train].mean(0)
        Lc = labs[train] - lab_mu
        for b in BOOKS:
            tp = prep(text_options(K_books[b], train, test))
            perm_b = rng.permutation(len(train))
            fit(f"txt_{b}", tp, Yc, TEXT_LAMBDAS)
            fit(f"txtsh_{b}", tp, Yc[perm_b], TEXT_LAMBDAS, record=False)
            lab_hat, label, lam = krr_fit(tp, Lc, TEXT_LAMBDAS)        # the text model locates the colour
            lab_sh, _, _ = krr_fit(tp, Lc[perm_b], TEXT_LAMBDAS)
            lab_hat, lab_sh = lab_hat + lab_mu, lab_sh + lab_mu
            chosen.append({"scheme": scheme, "layer": layer, "fold": f_id, "map": f"locate_{b}", "option": label, "lambda": lam})
            fit(f"two_{b}", rbf_p, Yc, LAMBDAS, [rbf(lab_hat, labs[train], s) for s in SIGMAS], record=False)
            fit(f"twosh_{b}", rbf_p, Yc, LAMBDAS, [rbf(lab_sh, labs[train], s) for s in SIGMAS], record=False)
            for j, i in enumerate(test):
                decode_rows.append({"scheme": scheme, "layer": layer, "book": b, "color": colors[i]["name"], "sector": colors[i]["sector"],
                                    "decode_dE": float(np.linalg.norm(lab_hat[j] - labs[i])),
                                    "shuffled_dE": float(np.linalg.norm(lab_sh[j] - labs[i])),
                                    "mean_dE": float(np.linalg.norm(lab_mu - labs[i]))})

        mean_tok = (mu_c @ Q).reshape(P, d)
        mu_k = K_raw[train].mean(0)
        d_lab = ((labs[test][:, None, :] - labs[train][None, :, :]) ** 2).sum(-1)
        nearest = train[d_lab.argmin(1)]
        preds["nn_tokens"] = S[nearest].astype(np.float64)
        preds["mean_tokens"] = np.repeat(mean_tok[None], len(test), axis=0)
        preds["raw_text"] = mean_tok[None] + (K_raw[test] - mu_k)[:, None, :]
        true_dev = (S[test].astype(np.float64) - mean_tok[None]).reshape(len(test), -1)
        true_norm = np.linalg.norm(true_dev, axis=1) + 1e-12
        for m in ALL_MAPS:
            cand[m][test] = preds[m]
            if m == "mean_tokens":
                continue
            dev = (preds[m] - mean_tok[None]).reshape(len(test), -1)
            cos = (dev * true_dev).sum(1) / (np.linalg.norm(dev, axis=1) * true_norm + 1e-12)
            for j, i in enumerate(test):
                pred_rows.append({"scheme": scheme, "layer": layer, "cond": m, "color": colors[i]["name"],
                                  "sector": colors[i]["sector"], "cos": float(cos[j])})
        tested[test] = True
        de_kept[test] = np.sqrt(d_lab.min(1))
    return cand, tested, de_kept, chosen, decode_rows, pred_rows


def verdicts(trans_rows, layer, rng):
    """Paired bootstrap over colours. The rule: beat mean_tokens, nn_tokens, raw_text and the map's own
    shuffled control on word AND shade. Comparisons with phys_rbf are reported too (not part of the rule)."""
    out, passed = [], {}
    for scheme in SCHEMES:
        by = {}
        for r in trans_rows:
            if r["layer"] == layer and r["scheme"] == scheme:
                by.setdefault(r["cond"], {})[r["color"]] = r
        if "phys_rbf" not in by:
            continue
        names = sorted(by["phys_rbf"].keys())
        idx = rng.integers(0, len(names), size=(N_BOOT, len(names)))
        for m in TESTED_MAPS:
            ok = True
            rule = ["mean_tokens", "nn_tokens", "raw_text", control_of(m)]
            for b in rule + ([] if m == "phys_rbf" else ["phys_rbf"]):
                for metric, sign in [("same_word", 1.0), ("shade_dE", -1.0)]:   # positive difference = map better
                    diff = np.array([sign * (by[m][c][metric] - by[b][c][metric]) for c in names])
                    lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
                    in_rule = int(b in rule)
                    out.append({"scheme": scheme, "layer": layer, "map": m, "baseline": b, "metric": metric, "in_rule": in_rule,
                                "map_mean": float(np.mean([by[m][c][metric] for c in names])),
                                "baseline_mean": float(np.mean([by[b][c][metric] for c in names])),
                                "advantage": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi), "beats": int(lo > 0)})
                    if in_rule:
                        ok = ok and lo > 0
            passed[(scheme, m)] = ok
    return out, passed


def ranks(v):
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    return r


def spearman(a, b):
    ra, rb = ranks(np.asarray(a, dtype=np.float64)), ranks(np.asarray(b, dtype=np.float64))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))


def cos_distance(X):
    X = X.astype(np.float64)
    X = X - X.mean(0)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return 1.0 - X @ X.T


# ============================================================================ models
def record_text(run_text, last, prompts, layers_wanted, width):
    """prompts: per colour, a list of sentences. Returns {layer: [n, width]}: last-token state, averaged over sentences."""
    K = {l: np.zeros((len(prompts), width), dtype=np.float32) for l in layers_wanted}
    for i, sentences in enumerate(prompts):
        for s in sentences:
            run_text(s)
            for l in layers_wanted:
                K[l][i] += last[l].numpy() / len(sentences)
    return K


def setup(model, colors, last, state, img_full):
    """Loads the models and returns everything the experiment needs, in the same form for both model pairs."""
    import torch
    from PIL import Image
    fields = [book_fields(c) for c in colors]
    prompts = {b: [[t.format(**f) for t in ts] for f in fields] for b, ts in BOOK_TEMPLATES.items()}
    name_prompts = prompts["name"]
    be = {"prompts_example": {b: prompts[b][0] for b in prompts}}

    def capture(layers):
        def make(i):
            def hook(_m, _inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                last[i] = hidden[0, -1].detach().float().cpu()
            return hook
        return [layer.register_forward_hook(make(i)) for i, layer in enumerate(layers)]

    K_books = None
    if model == "qwen":
        try:
            import torchvision  # noqa: F401
        except ImportError:
            sys.exit("torchvision is not installed and the Qwen processor needs it. Run:  uv add torchvision   then start again.")
        import mary_llm
        parent, ptok, pdev = mary_llm.load_parent()
        handles = capture(mary_llm.find_layers(parent, "text-only parent"))
        with torch.no_grad():
            run = lambda s: parent(**ptok(s, return_tensors="pt").to(pdev))
            K_books = {b: record_text(run, last, prompts[b], TEXT_LAYERS, parent.config.hidden_size) for b in BOOK_TEMPLATES}
        for h in handles:
            h.remove()
        del parent, handles, run
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("text-only parent: read the four books for every colour and released the model")
        vlm, processor, device, dtype = mary_llm.load_vlm()
        tok = processor.tokenizer
        layers = mary_llm.find_layers(vlm, "vision-language model")
        variants = {w: [w, w.capitalize(), " " + w, " " + w.capitalize()] for w in BASIC}
        variants["gray"] += ["grey", "Grey", " grey", " Grey"]
        word_ids = [sorted({tok.encode(v, add_special_tokens=False)[0] for v in variants[w]}) for w in BASIC]
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": mary_llm.QUESTION}]}]
        chat_text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        def vlm_inputs(rgb):
            img = Image.new("RGB", (mary_llm.IMAGE_SIDE,) * 2, tuple(int(round(255 * x)) for x in rgb))
            return processor(text=[chat_text], images=[img], return_tensors="pt").to(device, dtype)
        img_id = getattr(vlm.config, "image_token_id", None)
        if img_id is None:
            img_id = tok.convert_tokens_to_ids("<|image_pad|>")
        vlm_text = lambda s: vlm(**tok(s, return_tensors="pt").to(device))
        be.update(label="Qwen2.5-VL-3B-Instruct (text model: Qwen2.5-3B-Instruct)", vlm_id=mary_llm.VLM_ID,
                  text_id=mary_llm.PARENT_ID, question=chat_text)
    else:
        import mary_v3
        from mary_full import QUESTION, VLM_ID
        vlm, processor, device, dtype = mary_v3.load_backend()
        tok = processor.tokenizer
        layers = vlm.language_model.model.decoder.layers
        word_ids = [[tok.encode(" " + w, add_special_tokens=False)[0]] for w in BASIC]

        def vlm_inputs(rgb):
            img = Image.new("RGB", (224, 224), tuple(int(round(255 * x)) for x in rgb))
            return processor(images=img, text=QUESTION, return_tensors="pt").to(device, dtype)
        img_id = getattr(vlm.config, "image_token_id", None) or getattr(vlm.config, "image_token_index", None)
        vlm_text = lambda s: vlm.language_model(**tok(s, return_tensors="pt").to(device))
        be.update(label="BLIP-2 with frozen OPT-2.7B (text model: the same OPT-2.7B, no image)", vlm_id=VLM_ID,
                  text_id="facebook/opt-2.7b (identical weights inside BLIP-2)", question=QUESTION)

    gray = vlm_inputs(tuple(x / 255 for x in GRAY))
    if img_id is None:
        raise RuntimeError("Image placeholder token id not found.")
    img_pos = (gray["input_ids"][0] == img_id).nonzero().flatten()
    if int(img_pos.numel()) == 0:
        raise RuntimeError("No image placeholder tokens found in the prompt.")
    n_layers = len(layers)
    keep = set(TEXT_LAYERS) | set(INJECT_LAYERS) | {n_layers - 1}

    def make_hook(i):
        def hook(_m, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            if state["patch_layer"] == i:
                hidden[:, img_pos, :] = state["value"].to(hidden.dtype)
            if i in keep:
                last[i] = hidden[0, -1].detach().float().cpu()
            if state["grab"] and i in INJECT_LAYERS:
                img_full[i] = hidden[0, img_pos].detach().float().cpu()
            return out
        return hook
    for i, layer in enumerate(layers):
        layer.register_forward_hook(make_hook(i))

    def judge(out):
        lg = out.logits[0, -1].float()
        scores = torch.stack([torch.logsumexp(lg[ids], dim=0) for ids in word_ids])
        return torch.softmax(scores, dim=0).cpu().numpy(), int(lg.argmax())

    with torch.no_grad():
        vlm(**gray)
        d = int(last[n_layers - 1].shape[0])
        if K_books is None:
            K_books = {b: record_text(vlm_text, last, prompts[b], TEXT_LAYERS, d) for b in BOOK_TEMPLATES}
            print("text model: read the four books for every colour")
        K_raw = record_text(vlm_text, last, name_prompts, INJECT_LAYERS, d)
    print(f"image tokens: {int(img_pos.numel())} at positions {img_pos[0].item()}..{img_pos[-1].item()} of "
          f"{gray['input_ids'].shape[1]}; {n_layers} layers; hidden size {d}")
    be.update(vlm=vlm, tok=tok, img_id=int(img_id), vlm_inputs=vlm_inputs, gray=gray, img_pos=img_pos, n_layers=n_layers, d=d, judge=judge,
              K_books=K_books, K_raw=K_raw, device=device)
    return be


def keep_awake():
    """Ask Windows not to go to sleep while this process runs (does nothing on other systems)."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def run_all():
    """Run both model pairs one after the other, each in its own process, so a problem in one cannot stop the other."""
    import subprocess
    from pathlib import Path
    keep_awake()
    Path("mary_out").mkdir(exist_ok=True)
    report = Path("mary_out") / f"plus_all_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    lines = []
    for m in ("blip", "qwen"):
        t = time.time()
        code = subprocess.run([sys.executable, str(Path(__file__).resolve()), m]).returncode
        folders = sorted(Path("mary_out").glob(f"plus_{m}_*"))
        lines.append(f"{m}: {'finished' if code == 0 else f'STOPPED WITH AN ERROR (exit code {code})'} after "
                     f"{(time.time() - t) / 60:.0f} minutes; results in {folders[-1].resolve() if folders else '(no folder was created)'}")
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n" + "=" * 100 + "\n" + lines[-1] + "\n" + "=" * 100 + "\n", flush=True)
    print("BOTH RUNS ARE OVER.\n" + "\n".join(lines) + f"\nThis summary is also in {report.resolve()}")


def main():
    model = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
    if model == "all":
        return run_all()
    if model not in ("blip", "qwen"):
        sys.exit("Usage:   python mary_plus.py          (both model pairs, one after the other)\n"
                 "         python mary_plus.py blip     or     python mary_plus.py qwen     (one pair)")
    keep_awake()
    import torch
    import transformers

    out_dir = start_run(f"plus_{model}")
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    colors = load_colors()
    n = len(colors)
    labs = np.stack([c["lab"] for c in colors])
    schemes = make_schemes(colors, rng)
    chromatic = {c["name"] for c in colors if c["sector"] != "achromatic"}
    last, img_full = {}, {}
    state = {"patch_layer": None, "value": None, "grab": False}
    be = setup(model, colors, last, state, img_full)
    vlm, tok, gray, judge, n_layers, d, device = be["vlm"], be["tok"], be["gray"], be["judge"], be["n_layers"], be["d"], be["device"]
    n_img = int(be["img_pos"].numel())
    K_books = dict(be["K_books"])
    K_books["all"] = join_books(K_books)
    pre = f"mary_plus_{model}_"
    print(f"model pair: {be['label']}")
    for b, ex in be["prompts_example"].items():
        print(f"   book '{b}', first colour: {ex}")
    print(f"text states ready  {time.time() - t0:.0f}s")

    # ---------------------------------------------------------------- A. record real seeing
    S = {L: np.zeros((n, n_img, d), dtype=np.float32) for L in INJECT_LAYERS}
    R = np.zeros((n, d), dtype=np.float32)
    real_p, real_top = [], []
    with torch.no_grad():
        state["grab"] = True
        for i, c in enumerate(colors):
            inp = be["vlm_inputs"](c["rgb"])
            if i == 0 and not torch.equal(inp["input_ids"], gray["input_ids"]):
                raise RuntimeError("The prompt tokens differ between images; the transplant assumes they are identical.")
            p, top = judge(vlm(**inp))
            real_p.append(p); real_top.append(top)
            R[i] = last[n_layers - 1].numpy()
            for L in INJECT_LAYERS:
                S[L][i] = img_full[L].numpy()
        state["grab"] = False
        p0, top0 = judge(vlm(**gray))
        base = (p0, top0, last[n_layers - 1].numpy())
    seen_word = [BASIC[int(p.argmax())] for p in real_p]
    R_mean = R.mean(0)
    R_centred = R - R_mean
    print(f"recorded real seeing for {n} colours  {time.time() - t0:.0f}s;  gray patch untouched: model says '{tok.decode([top0]).strip()}'")
    np.savez_compressed(out_dir / f"{pre}states.npz", R=R.astype(np.float16), real_p=np.array(real_p),
                        names=np.array([c["name"] for c in colors]),
                        **{f"S_layer{L}": S[L].astype(np.float16) for L in INJECT_LAYERS},
                        **{f"K_{b}_layer{l}": be["K_books"][b][l].astype(np.float16) for b in BOOK_TEMPLATES for l in TEXT_LAYERS},
                        **{f"Kraw_layer{L}": be["K_raw"][L].astype(np.float16) for L in INJECT_LAYERS})
    write_csv(out_dir / f"{pre}colors.csv", [
        dict(book_fields(c), L=round(float(c["lab"][0]), 2), a=round(float(c["lab"][1]), 2), b_lab=round(float(c["lab"][2]), 2),
             sector=c["sector"], really_sees=seen_word[i], really_says_token=tok.decode([real_top[i]]).strip())
        for i, c in enumerate(colors)])

    # ---------------------------------------------------------------- geometry: do the spaces agree on which colours are close?
    try:
        iu = np.triu_indices(n, k=1)
        d_lab = np.linalg.norm(labs[:, None, :] - labs[None, :, :], axis=2)[iu]
        d_see = {L: cos_distance(S[L].reshape(n, -1))[iu] for L in INJECT_LAYERS}
        geo = [{"space_a": "colour space (CIELAB)", "space_b": f"seeing states, layer {L}", "spearman": spearman(d_lab, d_see[L])} for L in INJECT_LAYERS]
        for b in BOOKS:
            for l in TEXT_LAYERS:
                dk = cos_distance(K_books[b][l])[iu]
                geo.append({"space_a": "colour space (CIELAB)", "space_b": f"text states, book {b}, layer {l}", "spearman": spearman(d_lab, dk)})
                geo.append({"space_a": f"seeing states, layer {PRIMARY_LAYER}", "space_b": f"text states, book {b}, layer {l}",
                            "spearman": spearman(d_see[PRIMARY_LAYER], dk)})
        write_csv(out_dir / f"{pre}geometry.csv", geo)
        print(f"\n== Do the spaces agree on which colours are close? Spearman over all {len(d_lab)} colour pairs (1 = same ordering)")
        for g in geo[:len(INJECT_LAYERS)]:
            print(f"   {g['space_a']:24s} vs {g['space_b']:32s} {g['spearman']:.3f}")
        for b in BOOKS:
            best = max([g for g in geo if g["space_a"].startswith("colour") and f"book {b}," in g["space_b"]], key=lambda g: g["spearman"])
            best2 = max([g for g in geo if g["space_a"].startswith("seeing") and f"book {b}," in g["space_b"]], key=lambda g: g["spearman"])
            print(f"   book {b:5s} best text layer: vs colour space {best['spearman']:.3f} ({best['space_b'].split(', ')[-1]});"
                  f"  vs seeing states {best2['spearman']:.3f} ({best2['space_b'].split(', ')[-1]})")
    except Exception as e:
        print(f"(geometry table skipped: {e!r})")

    # ---------------------------------------------------------------- B. predict and transplant
    cols_t = ["same_word", "same_token", "js", "shade_top1", "shade_top5", "shade_dE"]
    trans_rows, pred_rows, chosen_rows, decode_rows, demo_tokens = [], [], [], [], {}

    def save_tables():
        tables = {}
        if trans_rows:
            write_csv(out_dir / f"{pre}transplant_rows.csv", trans_rows)
            tables["transplant_summary"] = summarize(trans_rows, ["scheme", "layer", "cond"], cols_t)
            tables["transplant_by_sector"] = summarize(trans_rows, ["scheme", "layer", "cond", "sector"], cols_t)
            tables["curve"] = [dict(r, width=WIDTH[r["scheme"]]) for r in
                               summarize([r for r in trans_rows if r["color"] in chromatic], ["scheme", "layer", "cond"], cols_t)]
        if pred_rows:
            tables["prediction_summary"] = summarize(pred_rows, ["scheme", "layer", "cond"], ["cos"])
        if decode_rows:
            write_csv(out_dir / f"{pre}locate_rows.csv", decode_rows)
            tables["locate_summary"] = summarize(decode_rows, ["scheme", "layer", "book"], ["decode_dE", "shuffled_dE", "mean_dE"])
        if chosen_rows:
            write_csv(out_dir / f"{pre}map_settings.csv", chosen_rows)
        for name, table in tables.items():
            write_csv(out_dir / f"{pre}{name}.csv", table)
        return tables

    def transplant(i, cond, L, tokens):
        if tokens is None:
            p, top, fin = base
        else:
            state["patch_layer"], state["value"] = L, torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.float32)).to(device)
            p, top = judge(vlm(**gray))
            fin = last[n_layers - 1].numpy()
            state["patch_layer"] = None
        top1, top5, de = nearest_seen(fin - R_mean, R_centred, labs, i)
        return {"scheme": None, "cond": cond, "layer": L, "color": colors[i]["name"], "sector": colors[i]["sector"],
                "same_word": int(p.argmax() == real_p[i].argmax()), "same_token": int(top == real_top[i]),
                "js": js_divergence(p, real_p[i]), "shade_top1": top1, "shade_top5": top5, "shade_dE": de,
                "says_word": BASIC[int(p.argmax())], "says_token": tok.decode([top]).strip(),
                "really_sees": seen_word[i], "really_says_token": tok.decode([real_top[i]]).strip(), "dE_nearest_kept": None}

    def show(tables, scheme, L):
        cos = {r["cond"]: r["cos"] for r in tables.get("prediction_summary", []) if r["scheme"] == scheme and r["layer"] == L}
        rows = {r["cond"]: r for r in tables["transplant_summary"] if r["scheme"] == scheme and r["layer"] == L}
        print(f"\n== {SCHEME_LABEL[scheme]}  [room={scheme}, layer={L}]")
        print("cond              n   same_word   shade_dE  exact_shade   state_cos")
        for c in CONDITIONS:
            if c in rows:
                r = rows[c]
                print(f"{c:14s} {r['n']:4d}   {r['same_word']:9.3f}  {r['shade_dE']:9.2f}  {r['shade_top1']:11.3f}   "
                      + (f"{cos[c]:9.3f}" if c in cos else "        -"))

    with torch.no_grad():
        for L in INJECT_LAYERS:
            fixed = {i: [transplant(i, "real_full", L, S[L][i]), transplant(i, "none", L, None)] for i in range(n)}
            ceiling = float(np.mean([fixed[i][0]["same_word"] for i in range(n)]))
            print(f"\nlayer {L}: ceiling check, real_full same_word = {ceiling:.3f}  {time.time() - t0:.0f}s")
            if ceiling < 0.9:
                print("  WARNING: the ceiling condition is below 0.9 at this layer; treat this layer as unreliable.")
            for scheme in SCHEMES:
                cand, tested, de_kept, chosen, dec, prd = build_candidates(S[L], K_books, be["K_raw"][L], colors, schemes[scheme], scheme, L, rng)
                chosen_rows += chosen; decode_rows += dec; pred_rows += prd
                for i in np.where(tested)[0]:
                    i = int(i)
                    rows = fixed[i] + [transplant(i, m, L, cand[m][i]) for m in ALL_MAPS]
                    trans_rows += [dict(r, scheme=scheme, dE_nearest_kept=round(float(de_kept[i]), 2)) for r in rows]
                if L == PRIMARY_LAYER and scheme == PRIMARY_SCHEME:
                    for i, c in enumerate(colors):
                        if c["sector"] == "hue000":
                            demo_tokens[i] = {m: cand[m][i].copy() for m in DEMO_CONDS}
                del cand
                gc.collect()
                tables = save_tables()
                print(f"  layer {L}: room '{scheme}' done and saved  {time.time() - t0:.0f}s")
                if L == PRIMARY_LAYER:
                    show(tables, scheme, L)

    tables = save_tables()

    # ---------------------------------------------------------------- C. verdicts
    verdict_rows = []
    print("\n== VERDICTS. A map passes a room only if it beats mean_tokens, nn_tokens, raw_text and its own shuffled control")
    print(f"   on word AND shade (95% interval above 0). Primary: room {PRIMARY_SCHEME}, layer {PRIMARY_LAYER}.")
    for L in INJECT_LAYERS:
        v, passed = verdicts(trans_rows, L, np.random.default_rng(SEED + 1))
        verdict_rows += v
        print(f"\n   layer {L:<2d}      " + "  ".join(f"{s:>7s}" for s in SCHEMES))
        for m in TESTED_MAPS:
            print(f"   {m:10s}    " + "  ".join(f"{'PASS' if passed.get((s, m)) else 'fail':>7s}" for s in SCHEMES))
    write_csv(out_dir / f"{pre}verdicts.csv", verdict_rows)

    # ---------------------------------------------------------------- D. headline tables for the primary layer
    curve = {(r["scheme"], r["cond"]): r for r in tables["curve"] if r["layer"] == PRIMARY_LAYER}
    print(f"\n== BLIND-SPOT CURVE, layer {PRIMARY_LAYER}, the 140 chromatic colours in every room")
    for metric, title in [("shade_dE", "shade error (Delta E; lower is better)"), ("same_word", "same colour word as real seeing")]:
        print(f"\n   {title}")
        print("   cond           " + "  ".join(f"{s:>7s}" for s in SCHEMES))
        for c in ["real_full", "phys_rbf", "phys_lin", "two_name", "txt_name", "two_rgb", "txt_rgb", "two_hex", "txt_hex",
                  "two_hsl", "txt_hsl", "two_all", "txt_all", "nn_tokens", "mean_tokens", "raw_text", "none"]:
            print(f"   {c:12s}   " + "  ".join(f"{curve[(s, c)][metric]:7.2f}" if (s, c) in curve else "      -" for s in SCHEMES))

    print(f"\n== Can the text model locate the colour from each book? Error in Delta E, layer {PRIMARY_LAYER} "
          "(mean_dE = guessing the average kept colour)")
    print("   room     book    located   shuffled   mean_dE")
    for r in tables.get("locate_summary", []):
        if r["layer"] == PRIMARY_LAYER:
            print(f"   {r['scheme']:7s}  {r['book']:5s}  {r['decode_dE']:8.1f}  {r['shuffled_dE']:9.1f}  {r['mean_dE']:8.1f}")

    counts = {}
    for r in chosen_rows:
        if r["layer"] == PRIMARY_LAYER and r["scheme"] == PRIMARY_SCHEME:
            key = (r["map"], r["option"], r["lambda"])
            counts[key] = counts.get(key, 0) + 1
    print(f"\n== Map settings chosen on the kept colours, room {PRIMARY_SCHEME}, layer {PRIMARY_LAYER} (count of folds)")
    for key, cnt in sorted(counts.items()):
        print(f"   {key[0]:12s} {key[1]:16s} lambda={key[2]:g}  x{cnt}")

    # ---------------------------------------------------------------- E. what the model says, in its own words
    demo_rows = []
    try:
        eos = getattr(tok, "eos_token_id", None)

        def greedy(inputs, tokens):
            ids, mask, said = inputs["input_ids"].clone(), inputs["attention_mask"].clone(), []
            per_token = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask") and torch.is_tensor(v)
                         and v.dim() == 2 and v.shape == ids.shape and not v.is_floating_point()}     # e.g. token-type ids
            for _ in range(DEMO_TOKENS):
                kw = dict(inputs)
                kw["input_ids"], kw["attention_mask"] = ids, mask
                for k, v in per_token.items():
                    kw[k] = torch.cat([v, torch.zeros((1, ids.shape[1] - v.shape[1]), dtype=v.dtype, device=v.device)], dim=1)
                if tokens is not None:
                    state["patch_layer"] = PRIMARY_LAYER
                    state["value"] = torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.float32)).to(device)
                nxt = int(vlm(**kw).logits[0, -1].argmax())
                state["patch_layer"] = None
                if (eos is not None and nxt == eos) or nxt == be["img_id"]:
                    break
                said.append(nxt)
                ids = torch.cat([ids, torch.tensor([[nxt]], dtype=ids.dtype, device=ids.device)], dim=1)
                mask = torch.cat([mask, torch.ones((1, 1), dtype=mask.dtype, device=mask.device)], dim=1)
            return " ".join(tok.decode(said).split())
        with torch.no_grad():
            for i, toks in demo_tokens.items():
                row = {"color": colors[i]["name"], "real_image": greedy(be["vlm_inputs"](colors[i]["rgb"]), None),
                       "real_full": greedy(gray, S[PRIMARY_LAYER][i])}
                for m in DEMO_CONDS:
                    row[m] = greedy(gray, toks[m])
                row["none"] = greedy(gray, None)
                demo_rows.append(row)
        write_csv(out_dir / f"{pre}demo_red.csv", demo_rows)
        print(f"\n== What the model says for the red sector (room {PRIMARY_SCHEME}, layer {PRIMARY_LAYER}, first {DEMO_TOKENS} tokens)")
        for r in demo_rows:
            print(f"   {r['color']:14s} " + " | ".join(f"{k}: {v}" for k, v in r.items() if k != "color"))
    except Exception as e:
        state["patch_layer"] = None
        print(f"(demo skipped: {e!r})")

    settings = {"model": be["vlm_id"], "text_model": be["text_id"], "question": be["question"], "books": BOOK_TEMPLATES,
                "n_colors": n, "n_image_tokens": n_img, "inject_layers": INJECT_LAYERS, "primary_layer": PRIMARY_LAYER,
                "primary_scheme": PRIMARY_SCHEME, "text_layers": TEXT_LAYERS, "lambdas_phys": LAMBDAS, "lambdas_text": TEXT_LAMBDAS,
                "sigmas_phys": SIGMAS, "sigma_multiples_text": TEXT_SIGMA_MULT, "schemes": SCHEME_LABEL, "n_random_folds": N_RANDOM_FOLDS,
                "n_boot": N_BOOT, "gray": GRAY, "seed": SEED, "torch": torch.__version__, "transformers": transformers.__version__,
                "numpy": np.__version__, "python": sys.version.split()[0],
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    with open(out_dir / f"{pre}summary.json", "w", encoding="utf-8") as fh:
        json.dump({"settings": settings, "verdicts": verdict_rows, "demo_red": demo_rows, **tables}, fh, indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        lines = [("real_full", "real seeing state (ceiling)", "#444444", "-"), ("phys_rbf", "position in colour space", "#1f77b4", "-"),
                 ("two_name", "text: name, located then mapped", "#d62728", "-"), ("txt_name", "text: name, direct", "#d62728", "--"),
                 ("two_rgb", "text: RGB values, located then mapped", "#9467bd", "-"), ("txt_rgb", "text: RGB values, direct", "#9467bd", "--"),
                 ("nn_tokens", "nearest kept colour", "#ff7f0e", "-"), ("mean_tokens", "average kept colour", "#999999", "--"),
                 ("none", "gray patch untouched (floor)", "#444444", ":")]
        fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
        xs = range(len(SCHEMES))
        for a, (metric, title) in enumerate([("shade_dE", "shade error (CIELAB distance; lower is better)"),
                                             ("same_word", "same colour word as real seeing")]):
            for cond, label, colour, style in lines:
                ax[a].plot(xs, [curve[(s, cond)][metric] for s in SCHEMES], style, color=colour, marker="o", label=label)
            ax[a].set_xticks(list(xs))
            ax[a].set_xticklabels([{0: "one shade", 360: "every hue"}.get(WIDTH[s], str(WIDTH[s]) + "\u00b0") for s in SCHEMES])
            ax[a].set_xlabel("how much of the hue circle was withheld")
            ax[a].set_title(f"{be['label'].split(' (')[0]}, layer {PRIMARY_LAYER}: {title}", fontsize=10)
        fig.tight_layout()
        ax[1].legend(fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.savefig(out_dir / "mary_plus_curve.png", dpi=160, bbox_inches="tight")
        fig.savefig(out_dir / "mary_plus_curve.pdf", bbox_inches="tight")
    except Exception as e:
        print(f"(figure skipped: {e!r})")

    print(f"\nTotal time {time.time() - t0:.0f}s. Everything is in: {out_dir.resolve()}")
    for f in sorted(out_dir.iterdir()):
        print(f"   {f.name}")


if __name__ == "__main__":
    main()
