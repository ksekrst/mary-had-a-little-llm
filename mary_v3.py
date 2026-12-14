"""
Mary's Room v3 (final design): predict the exact visual tokens for colours never used to fit the map.
Model: BLIP-2 with a frozen OPT-2.7B language model.

Why this design (lessons from v1 and v2)
  * v1 measured at the answer position, where late layers simply hold the word about to be said.
  * v2 found the right site: overwriting the 32 image-token states with the genuine ones reproduces
    real seeing down to the shade. It also showed that a mean shift of those tokens does nothing,
    even with the genuine mean, so a predicted mean could not be tested.
  * v3 predicts all 32 token states and overwrites them exactly like the ceiling condition.

One run answers every question we could foresee, so no redesign is needed afterwards:
  Three levels of deprivation (how much seeing does Mary need before her knowledge suffices?)
    bw       black-and-white room: only grays, black and white were ever seen (Jackson's Mary);
             every chromatic colour is predicted
    sector   a whole hue sector is withheld (no red, or anything near red, was ever seen)
    random   10 random folds (Hume's missing shade: neighbouring shades were seen)
  Two kinds of prior knowledge about the withheld colour
    text_map   the text-only language model's state for the colour NAME (plain sentences, no image)
    phys_lin   the colour's physical coordinates (CIELAB + RGB), linear map
    phys_rbf   the same coordinates, smooth nonlinear map (kernel ridge)
  Baselines and controls
    nn_tokens      genuine tokens of the most similar colour that WAS seen (no map at all)
    mean_tokens    average tokens of the seen colours (no colour-specific knowledge)
    raw_text       name state added to the average tokens, no map (the v2 "word" effect)
    shuffled_text / shuffled_phys   maps fitted on shuffled colour pairings
    random         random direction per token, same size as text_map's deviation
    real_full      genuine tokens (ceiling)    real_half  halfway between average and genuine tokens
    none           gray patch untouched (floor)
  All map settings (ridge strength, which text layer, kernel width) are chosen by leave-one-out on
  the training colours only, inside each fold. Nothing is tuned on held-out colours.

Decision rule, fixed before the run (primary: scheme "sector", layer 0)
  A map reconstructs seeing only if it beats mean_tokens, nn_tokens, raw_text and its own shuffled
  control on BOTH the colour word and the shade distance (paired bootstrap, 95% interval above 0).
  The script prints PASS or FAIL for each map. The other schemes and layers are reported the same
  way and are secondary. Note that the maps are fitted on colours that WERE seen, so "sector" is a
  Mary who has seen every hue but one; only "bw" is the literal thought experiment.

Outputs go to mary_out/v3_<date>_<time>/ and are written after every layer, so a late crash loses
nothing. Needs mary_full.py in the same folder.
Run:  python mary_v3.py
"""
import json
import sys
import time

import numpy as np

from mary_full import (BASIC, GRAY, QUESTION, SEED, VLM_ID, js_divergence, load_colors, start_run, summarize, write_csv)

INJECT_LAYERS = [0, 4, 12]
PRIMARY_LAYER = 0
TEXT_LAYERS = [4, 8, 16, 24]                      # candidate layers for the name state (chosen on training colours)
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]     # ridge strength relative to the mean kernel eigenvalue
SIGMAS = [10.0, 20.0, 40.0]                       # RBF kernel widths in CIELAB units
N_RANDOM_FOLDS = 10
N_BOOT = 5000
TEMPLATES = ["The color {name}", "It was painted {name}", "Her favorite color is {name}", "The wall is {name}"]
PARENT_ID = "facebook/opt-2.7b"
MAPS = ["text_map", "phys_lin", "phys_rbf", "nn_tokens", "mean_tokens", "raw_text", "shuffled_text", "shuffled_phys", "random"]
FIXED = ["real_full", "real_half", "none"]
CONDITIONS = ["real_full", "real_half"] + MAPS + ["none"]
SCHEMES = ["bw", "sector", "random"]
SCHEME_LABEL = {"bw": "black-and-white room", "sector": "one hue sector withheld", "random": "single shades withheld"}
BASELINES = {"text_map": ["mean_tokens", "nn_tokens", "raw_text", "shuffled_text"],
             "phys_lin": ["mean_tokens", "nn_tokens", "raw_text", "shuffled_phys"],
             "phys_rbf": ["mean_tokens", "nn_tokens", "raw_text", "shuffled_phys"]}


# ============================================================================ analysis (numpy only)
def make_folds(colors, rng):
    sec = np.array([c["sector"] for c in colors])
    n = len(colors)
    folds = {"sector": [(np.where(sec == s)[0], np.where(sec != s)[0]) for s in sorted(set(sec))]}
    perm = rng.permutation(n)
    parts = np.array_split(perm, N_RANDOM_FOLDS)
    folds["random"] = [(np.sort(p), np.sort(np.setdiff1d(perm, p))) for p in parts]
    folds["bw"] = [(np.where(sec != "achromatic")[0], np.where(sec == "achromatic")[0])]     # train on achromatic only
    return folds


def kernel_ridge_select(options, Yc):
    """options: list of (label, G_train [n,n], G_test [t,n]). Picks option and ridge strength by
    leave-one-out error on the training colours, returns predictions for the test colours."""
    best = None
    for label, G, Gt in options:
        lam_eig, U = np.linalg.eigh(G)
        lam_eig = np.clip(lam_eig, 0.0, None)
        scale = float(lam_eig.mean()) + 1e-12
        UtY = U.T @ Yc
        for lam in LAMBDAS:
            alpha = lam * scale
            shrink = lam_eig / (lam_eig + alpha)                       # hat matrix H = U diag(shrink) U^T
            fitted = (U * shrink) @ UtY
            h = np.einsum("ij,j,ij->i", U, shrink, U)
            loo = float(np.mean(((Yc - fitted) / np.clip(1.0 - h, 1e-6, None)[:, None]) ** 2))
            if best is None or loo < best["loo"]:
                best = {"loo": loo, "label": label, "lam": lam, "U": U, "inv": 1.0 / (lam_eig + alpha), "UtY": UtY, "Gt": Gt}
    pred = (best["Gt"] @ best["U"]) * best["inv"] @ best["UtY"]
    return pred, best["label"], best["lam"]


def lin_kernel(X, train, test):
    mu = X[train].mean(0)
    A, B = X[train] - mu, X[test] - mu
    return A @ A.T, B @ A.T


def rbf_kernel(L, train, test, sigma):
    def k(a, b):
        d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * sigma ** 2))
    return k(L[train], L[train]), k(L[test], L[train])


def build_candidates(S, K_text, K_inject, colors, folds, rng):
    """S [n, P, d] genuine token states at the inject layer; K_text {layer: [n, d]} name states;
    K_inject [n, d] name states at the inject layer (for raw_text only).
    Returns cand[scheme][map] = [n, P, d] float32, mu[scheme] = [n, P*d] fold means, chosen settings,
    and tested[scheme] = which colours were held out (and so have a candidate) under that scheme."""
    n, P, d = S.shape
    flat = S.reshape(n, -1).astype(np.float64)
    labs = np.stack([c["lab"] for c in colors]).astype(np.float64)
    phys = np.concatenate([labs / 100.0, np.array([c["rgb"] for c in colors], dtype=np.float64)], axis=1)
    phys = (phys - phys.mean(0)) / (phys.std(0) + 1e-9)
    # every target lies in the row space of `flat`, so fit in those coordinates (exact, and fast)
    Uf, sf, Qt = np.linalg.svd(flat, full_matrices=False)
    keep = sf > sf[0] * 1e-10
    Q = Qt[keep]                                                       # [r, P*d], orthonormal rows
    C = flat @ Q.T                                                     # [n, r]
    cand = {s: {m: np.zeros((n, P, d), dtype=np.float32) for m in MAPS} for s in folds}
    mu_full = {s: np.zeros((n, P * d), dtype=np.float32) for s in folds}
    tested = {s: np.zeros(n, dtype=bool) for s in folds}
    chosen = []
    for scheme, fold_list in folds.items():
        for f_id, (test, train) in enumerate(fold_list):
            mu_c = C[train].mean(0)
            Yc = C[train] - mu_c
            back = lambda coords: ((coords + mu_c) @ Q).reshape(-1, P, d)
            text_opts = [(f"text_layer_{l}",) + lin_kernel(K_text[l].astype(np.float64), train, test) for l in TEXT_LAYERS]
            lin_opts = [("lab+rgb",) + lin_kernel(phys, train, test)]
            rbf_opts = [(f"sigma_{s:g}",) + rbf_kernel(labs, train, test, s) for s in SIGMAS]
            preds = {}
            for name, opts, Y in [("text_map", text_opts, Yc), ("phys_lin", lin_opts, Yc), ("phys_rbf", rbf_opts, Yc),
                                  ("shuffled_text", text_opts, Yc[rng.permutation(len(train))]),
                                  ("shuffled_phys", lin_opts, Yc[rng.permutation(len(train))])]:
                p, label, lam = kernel_ridge_select(opts, Y)
                preds[name] = back(p)
                chosen.append({"scheme": scheme, "fold": f_id, "map": name, "option": label, "lambda": lam})
            mean_tok = (mu_c @ Q).reshape(P, d)
            mu_k = K_inject[train].mean(0)
            d_lab = ((labs[test][:, None, :] - labs[train][None, :, :]) ** 2).sum(-1)
            nearest = train[d_lab.argmin(1)]
            for j, i in enumerate(test):
                for name in preds:
                    cand[scheme][name][i] = preds[name][j]
                cand[scheme]["mean_tokens"][i] = mean_tok
                cand[scheme]["nn_tokens"][i] = S[nearest[j]]
                cand[scheme]["raw_text"][i] = mean_tok + (K_inject[i] - mu_k)[None, :]
                r = rng.standard_normal((P, d))
                size = np.linalg.norm(preds["text_map"][j] - mean_tok, axis=1, keepdims=True)
                cand[scheme]["random"][i] = mean_tok + r / np.linalg.norm(r, axis=1, keepdims=True) * size
                mu_full[scheme][i] = mean_tok.reshape(-1)
                tested[scheme][i] = True
    return cand, mu_full, chosen, Q.astype(np.float32), tested


def prediction_rows(cand, mu_full, S, Q, colors, layer, tested):
    """How close is each candidate to the genuine tokens? cosine of deviations, and which genuine colour it is nearest to."""
    n = len(colors)
    labs = np.stack([c["lab"] for c in colors])
    flat = S.reshape(n, -1).astype(np.float32)
    C = flat @ Q.T
    rows = []
    for scheme in cand:
        MU = mu_full[scheme] @ Q.T                                     # fold mean of each colour, in coordinates
        for m in MAPS:
            if m == "mean_tokens":
                continue
            P_full = cand[scheme][m].reshape(n, -1) - mu_full[scheme]
            P_c = P_full @ Q.T
            P_norm = np.linalg.norm(P_full, axis=1) + 1e-12
            for i in np.where(tested[scheme])[0]:
                centred = C - MU[i]
                sims = centred @ P_c[i] / (np.linalg.norm(centred, axis=1) * P_norm[i] + 1e-12)
                order = np.argsort(-sims)
                rows.append({"scheme": scheme, "cond": m, "layer": layer, "color": colors[i]["name"], "sector": colors[i]["sector"],
                             "cos": float(sims[i]), "top1": int(order[0] == i), "top5": int(i in order[:5]),
                             "nearest_dE": float(np.linalg.norm(labs[order[0]] - labs[i]))})
    return rows


def nearest_seen(fin, R_centred, labs, i):
    sims = R_centred @ fin / (np.linalg.norm(R_centred, axis=1) * np.linalg.norm(fin) + 1e-12)
    order = np.argsort(-sims)
    return int(order[0] == i), int(i in order[:5]), float(np.linalg.norm(labs[order[0]] - labs[i]))


def verdicts(trans_rows, layer, rng):
    """Paired bootstrap over colours: does each map beat every baseline on word AND shade?"""
    out, lines = [], []
    for scheme in SCHEMES:
        by = {}
        for r in trans_rows:
            if r["layer"] == layer and r["scheme"] == scheme:
                by.setdefault(r["cond"], {})[r["color"]] = r
        names = sorted(by["text_map"].keys())
        idx = rng.integers(0, len(names), size=(N_BOOT, len(names)))
        for m, bases in BASELINES.items():
            ok = True
            for b in bases:
                for metric, sign in [("same_word", 1.0), ("shade_dE", -1.0)]:       # positive difference = map better
                    diff = np.array([sign * (by[m][c][metric] - by[b][c][metric]) for c in names])
                    boot = diff[idx].mean(1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    out.append({"scheme": scheme, "layer": layer, "map": m, "baseline": b, "metric": metric,
                                "map_mean": float(np.mean([by[m][c][metric] for c in names])),
                                "baseline_mean": float(np.mean([by[b][c][metric] for c in names])),
                                "advantage": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi), "beats": int(lo > 0)})
                    ok = ok and lo > 0
            lines.append(f"   scheme={scheme:6s} layer={layer:2d} {m:9s}: {'PASS' if ok else 'FAIL'} (must beat {', '.join(bases)} on word and shade)")
    return out, lines


# ============================================================================ model access
def load_backend():
    import torch
    from transformers import AutoProcessor, Blip2ForConditionalGeneration
    vlm = Blip2ForConditionalGeneration.from_pretrained(VLM_ID, dtype=torch.float16).to("cuda").eval()
    return vlm, AutoProcessor.from_pretrained(VLM_ID), "cuda", torch.float16


def main():
    import torch
    from PIL import Image

    out_dir = start_run("v3")
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    colors = load_colors()
    n = len(colors)
    labs = np.stack([c["lab"] for c in colors])
    folds = make_folds(colors, rng)

    vlm, processor, device, dtype = load_backend()
    tok = processor.tokenizer
    layers = vlm.language_model.model.decoder.layers
    n_layers, d = len(layers), vlm.language_model.config.hidden_size
    basic_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in BASIC]
    text_layers = sorted(set(TEXT_LAYERS) | set(INJECT_LAYERS))

    def vlm_inputs(rgb):
        img = Image.new("RGB", (224, 224), tuple(int(round(255 * x)) for x in rgb))
        return processor(images=img, text=QUESTION, return_tensors="pt").to(device, dtype)

    gray = vlm_inputs(tuple(x / 255 for x in GRAY))
    n_img = vlm.config.num_query_tokens
    img_id = getattr(vlm.config, "image_token_id", None) or getattr(vlm.config, "image_token_index", None)
    if img_id is None or int((gray["input_ids"][0] == img_id).sum()) != n_img:
        raise RuntimeError("Image placeholder tokens not found in input_ids (v2 found them at positions 0..31).")
    img_pos = (gray["input_ids"][0] == img_id).nonzero().flatten()
    print(f"image tokens at positions {img_pos[0].item()}..{img_pos[-1].item()}; {n_layers} layers; hidden size {d}")

    state = {"vlm_run": False, "patch_layer": None, "value": None}
    last, img_full = {}, {}

    def make_hook(i):
        def hook(_m, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            if state["vlm_run"] and state["patch_layer"] == i:
                hidden[:, img_pos, :] = state["value"].to(hidden.dtype)
            last[i] = hidden[0, -1].detach().float().cpu()
            if state["vlm_run"] and i in INJECT_LAYERS:
                img_full[i] = hidden[0, img_pos].detach().float().cpu()
            return out
        return hook
    for i, layer in enumerate(layers):
        layer.register_forward_hook(make_hook(i))

    def judge(out):
        lg = out.logits[0, -1].float()
        return torch.softmax(lg[basic_ids], dim=0).cpu().numpy(), int(lg.argmax())

    # ---------------------------------------------------------------- A. record
    S = {L: np.zeros((n, n_img, d), dtype=np.float32) for L in INJECT_LAYERS}
    K = {l: np.zeros((n, d), dtype=np.float32) for l in text_layers}
    R = np.zeros((n, d), dtype=np.float32)
    real_p, real_top = [], []
    with torch.no_grad():
        state["vlm_run"] = True
        for i, c in enumerate(colors):
            p, top = judge(vlm(**vlm_inputs(c["rgb"])))
            real_p.append(p); real_top.append(top)
            R[i] = last[n_layers - 1].numpy()
            for L in INJECT_LAYERS:
                S[L][i] = img_full[L].numpy()
        state["vlm_run"] = False
        for i, c in enumerate(colors):
            for t in TEMPLATES:
                vlm.language_model(**tok(t.format(name=c["name"]), return_tensors="pt").to(device))
                for l in text_layers:
                    K[l][i] += last[l].numpy() / len(TEMPLATES)
    seen_word = [BASIC[int(p.argmax())] for p in real_p]
    R_centred = R - R.mean(0)
    np.savez_compressed(out_dir / "mary_v3_states.npz", R=R.astype(np.float16), real_p=np.array(real_p),
                        names=np.array([c["name"] for c in colors]),
                        **{f"S_layer{L}": S[L].astype(np.float16) for L in INJECT_LAYERS},
                        **{f"K_layer{l}": K[l].astype(np.float16) for l in text_layers})
    write_csv(out_dir / "mary_v3_colors.csv", [
        {"name": c["name"], "r": round(c["rgb"][0], 4), "g": round(c["rgb"][1], 4), "b": round(c["rgb"][2], 4),
         "L": round(float(c["lab"][0]), 2), "a": round(float(c["lab"][1]), 2), "b_lab": round(float(c["lab"][2]), 2),
         "sector": c["sector"], "really_sees": seen_word[i], "really_says_token": tok.decode([real_top[i]]).strip()}
        for i, c in enumerate(colors)])
    print(f"recorded {n} colours and saved the raw states  {time.time() - t0:.0f}s")

    # ---------------------------------------------------------------- B + C, layer by layer
    cols_p = ["cos", "top1", "top5", "nearest_dE"]
    cols_t = ["same_word", "same_token", "js", "shade_top1", "shade_top5", "shade_dE"]
    pred_rows, trans_rows, chosen_rows = [], [], []

    def save_tables():
        tables = {}
        if pred_rows:
            write_csv(out_dir / "mary_v3_prediction_rows.csv", pred_rows)
            tables["prediction_summary"] = summarize(pred_rows, ["scheme", "layer", "cond"], cols_p)
        if trans_rows:
            write_csv(out_dir / "mary_v3_transplant_rows.csv", trans_rows)
            tables["transplant_summary"] = summarize(trans_rows, ["scheme", "layer", "cond"], cols_t)
            tables["transplant_summary_red"] = summarize([r for r in trans_rows if r["sector"] == "hue000"], ["scheme", "layer", "cond"], cols_t)
            tables["transplant_by_sector"] = summarize(trans_rows, ["scheme", "layer", "cond", "sector"], cols_t)
        if chosen_rows:
            write_csv(out_dir / "mary_v3_map_settings.csv", chosen_rows)
        for name, table in tables.items():
            write_csv(out_dir / f"mary_v3_{name}.csv", table)
        return tables

    def transplant(i, cond, scheme, L, tokens):
        if tokens is None:
            p, top, fin = base
        else:
            state["patch_layer"], state["value"] = L, torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.float32)).to(device)
            p, top = judge(vlm(**gray))
            fin = last[n_layers - 1].numpy()
            state["patch_layer"] = None
        top1, top5, de = nearest_seen(fin - R.mean(0), R_centred, labs, i)
        return {"scheme": scheme, "cond": cond, "layer": L, "color": colors[i]["name"], "sector": colors[i]["sector"],
                "same_word": int(p.argmax() == real_p[i].argmax()), "same_token": int(top == real_top[i]),
                "js": js_divergence(p, real_p[i]), "shade_top1": top1, "shade_top5": top5, "shade_dE": de,
                "says_word": BASIC[int(p.argmax())], "says_token": tok.decode([top]).strip(),
                "really_sees": seen_word[i], "really_says_token": tok.decode([real_top[i]]).strip()}

    with torch.no_grad():
        state["vlm_run"], state["patch_layer"] = True, None
        p0, top0 = judge(vlm(**gray))
        base = (p0, top0, last[n_layers - 1].numpy())
        print(f"gray patch untouched: model says '{tok.decode([top0]).strip()}'")
        for L in INJECT_LAYERS:
            cand, mu_full, chosen, Q, tested = build_candidates(S[L], {l: K[l] for l in TEXT_LAYERS}, K[L], colors, folds, rng)
            for row in chosen:
                row["layer"] = L
            chosen_rows += chosen
            pred_rows += prediction_rows(cand, mu_full, S[L], Q, colors, L, tested)
            print(f"  layer {L}: maps fitted and scored  {time.time() - t0:.0f}s")
            mean_all = S[L].mean(0)
            for i in range(n):
                fixed = [transplant(i, "real_full", None, L, S[L][i]),
                         transplant(i, "real_half", None, L, mean_all + 0.5 * (S[L][i] - mean_all)),
                         transplant(i, "none", None, L, None)]
                for scheme in SCHEMES:
                    if not tested[scheme][i]:
                        continue
                    trans_rows += [dict(r, scheme=scheme) for r in fixed]
                    trans_rows += [transplant(i, m, scheme, L, cand[scheme][m][i]) for m in MAPS]
            del cand, mu_full
            save_tables()
            ceiling = np.mean([r["same_word"] for r in trans_rows if r["layer"] == L and r["cond"] == "real_full"])
            print(f"  layer {L}: transplants done and saved  {time.time() - t0:.0f}s   (ceiling check: real_full same_word = {ceiling:.3f})")
            if ceiling < 0.9:
                print("  WARNING: the ceiling condition is below 0.9 at this layer; treat this layer as unreliable.")

    tables = save_tables()

    # ---------------------------------------------------------------- report
    def show(title, table, cols, scheme, layer):
        print(f"\n== {title}  [scheme={scheme} ({SCHEME_LABEL[scheme]}), layer={layer}]")
        print("cond              n   " + "   ".join(f"{c:>10s}" for c in cols))
        order = {c: k for k, c in enumerate(CONDITIONS)}
        for r in sorted([r for r in table if r["scheme"] == scheme and r["layer"] == layer], key=lambda r: order[r["cond"]]):
            print(f"{r['cond']:14s} {r['n']:4d}   " + "   ".join(f"{r[c]:10.3f}" for c in cols))
    for scheme in SCHEMES:
        for L in INJECT_LAYERS:
            show("TRANSPLANT, all colours", tables["transplant_summary"], cols_t, scheme, L)
        show("TRANSPLANT, red sector only", tables["transplant_summary_red"], cols_t, scheme, PRIMARY_LAYER)
        show("PREDICTION of the 32 tokens", tables["prediction_summary"], cols_p, scheme, PRIMARY_LAYER)

    verdict_rows, lines = [], []
    for L in INJECT_LAYERS:
        v, ln = verdicts(trans_rows, L, np.random.default_rng(SEED + 1))
        verdict_rows += v
        lines += ln
    write_csv(out_dir / "mary_v3_verdicts.csv", verdict_rows)
    print(f"\n== VERDICTS (decision rule; primary is scheme=sector, layer={PRIMARY_LAYER}; bw = black-and-white room, random = single shades)")
    print("\n".join(lines))

    settings_count = {}
    for r in chosen_rows:
        key = (r["layer"], r["scheme"], r["map"], r["option"], r["lambda"])
        settings_count[key] = settings_count.get(key, 0) + 1
    print("\n== Map settings chosen on training colours (count of folds)")
    for key, cnt in sorted(settings_count.items()):
        if key[0] == PRIMARY_LAYER and not key[2].startswith("shuffled"):
            print(f"   layer {key[0]} {key[1]:6s} {key[2]:9s} {key[3]:14s} lambda={key[4]:g}  x{cnt}")

    print(f"\n== What the model says for the red sector, scheme=sector, layer {PRIMARY_LAYER} (first answer token)")
    for c in [c for c in colors if c["sector"] == "hue000"]:
        rs = {r["cond"]: r for r in trans_rows if r["layer"] == PRIMARY_LAYER and r["scheme"] == "sector" and r["color"] == c["name"]}
        print(f"   {c['name']:16s} really: {rs['real_full']['really_says_token']:8s} | " +
              "  ".join(f"{m}: {rs[m]['says_token']}" for m in ["text_map", "phys_lin", "phys_rbf", "nn_tokens", "mean_tokens", "raw_text"]))

    import transformers
    settings = {"model": VLM_ID, "question": QUESTION, "templates": TEMPLATES, "n_colors": n, "inject_layers": INJECT_LAYERS,
                "primary_layer": PRIMARY_LAYER, "text_layers": TEXT_LAYERS, "lambdas": LAMBDAS, "sigmas": SIGMAS,
                "schemes": SCHEME_LABEL, "n_random_folds": N_RANDOM_FOLDS, "n_boot": N_BOOT, "gray": GRAY, "seed": SEED,
                "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
                "python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    with open(out_dir / "mary_v3_summary.json", "w", encoding="utf-8") as fh:
        json.dump({"settings": settings, "verdicts": verdict_rows, **tables}, fh, indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(SCHEMES), 2, figsize=(14, 4 * len(SCHEMES)))
        for a, scheme in enumerate(SCHEMES):
            for b, (col, title) in enumerate([("same_word", "same colour word as real seeing"),
                                              ("shade_dE", "shade error: CIELAB distance to nearest genuinely seen colour")]):
                vals = [next(r[col] for r in tables["transplant_summary"]
                             if r["scheme"] == scheme and r["layer"] == PRIMARY_LAYER and r["cond"] == c) for c in CONDITIONS]
                ax[a, b].bar(range(len(CONDITIONS)), vals, color=["#444444"] * 2 + ["#1f77b4"] * 3 + ["#ff7f0e"] * 6 + ["#444444"])
                ax[a, b].set_xticks(range(len(CONDITIONS)))
                ax[a, b].set_xticklabels(CONDITIONS, rotation=40, ha="right", fontsize=8)
                ax[a, b].set_title(f"{SCHEME_LABEL[scheme]}, layer {PRIMARY_LAYER}: {title}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "mary_v3_results.png", dpi=160)
        fig.savefig(out_dir / "mary_v3_results.pdf")
    except Exception as e:                                             # a plotting problem must not lose the run
        print(f"(figure skipped: {e!r})")

    try:
        from transformers import AutoModelForCausalLM
        print("\n== Embedding rows against the text-only parent (the open point from the pilot)")
        parent = AutoModelForCausalLM.from_pretrained(PARENT_ID, dtype=torch.float16)
        a = parent.get_input_embeddings().weight.float()
        b = vlm.language_model.get_input_embeddings().weight.detach().float().cpu()
        rows = min(a.shape[0], b.shape[0])
        diff = float((a[:rows] - b[:rows]).abs().max())
        print(f"   parent {tuple(a.shape)}  BLIP-2 {tuple(b.shape)}  max |difference| on the {rows} shared rows: {diff:.3e}")
        print("   -> shared rows identical" if diff == 0 else "   -> shared rows DIFFER")
    except Exception as e:
        print(f"(embedding check skipped: {e!r})")

    print(f"\nTotal time {time.time() - t0:.0f}s. Everything is in: {out_dir.resolve()}")
    for f in sorted(out_dir.iterdir()):
        print(f"   {f.name}")


if __name__ == "__main__":
    main()
