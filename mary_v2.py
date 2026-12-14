"""
Mary's Room v2: transplant at the VISUAL INPUT site (BLIP-2 / OPT-2.7B, frozen language model).

Why v2. In v1 everything was measured at the answer position. There, late layers hold the word the
model is about to say, whichever route it came by, so agreement between knowing and seeing was
partly built in, and transplants before layer 28 did nothing even for the genuine seeing state.

What changes
  SEEING state  = mean residual over the 32 image-token positions (what vision writes into the
                  language model), per layer.
  KNOWING state = residual at the last token of the colour NAME in plain sentences with no question
                  ("The color <name>", ...), averaged over templates, per layer. Text-only runs.
  Transplant    = the model looks at a GRAY patch; at layer L the image-token positions are shifted
                  by (candidate - gray). The question and the answer position are untouched, so the
                  model has to read the colour off the transplanted "visual" content by itself.
  Readouts      = (1) same basic colour word as when it really sees the colour,
                  (2) which genuinely-seen colour the final-layer answer state is closest to
                      (top-1, top-5, CIELAB distance of the nearest) -> how fine a shade survives.

Conditions
  real_full   the exact per-position image-token states from the real seeing run (hard ceiling)
  real        the genuine mean seeing state, as a shift (ceiling for the shift method)
  translated  KNOWING pushed through a map fitted on the other hue sectors   <- RoboMary
  raw         KNOWING used directly, no map                                  <- textbook colour, raw
  shuffled    map fitted on shuffled colour pairings (control)
  random      random direction, same norm as 'translated' (control)
  none        gray patch, nothing transplanted (floor)

Settings are fixed before the run. Do not tune them on the results.
Needs mary_full.py in the same folder.   Run:  python mary_v2.py
"""
import json
import sys
import time

import numpy as np

from mary_full import (BASIC, GRAY, PCA_K, QUESTION, RIDGE_LAMBDA, SEED, VLM_ID, candidates, js_divergence,
                       load_colors, prediction_table, retrieval, start_run, summarize, write_csv)

INJECT_LAYERS = [0, 2, 4, 8, 12, 16, 20]
TEMPLATES = ["The color {name}", "It was painted {name}", "Her favorite color is {name}", "The wall is {name}"]
CONDITIONS = ["real_full", "real", "translated", "raw", "shuffled", "random", "none"]


def main():
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Blip2ForConditionalGeneration

    out_dir = start_run("v2")
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    colors = load_colors()
    n = len(colors)
    labs = np.stack([c["lab"] for c in colors])

    device = "cuda"
    vlm = Blip2ForConditionalGeneration.from_pretrained(VLM_ID, dtype=torch.float16).to(device).eval()
    processor = AutoProcessor.from_pretrained(VLM_ID)
    tok = processor.tokenizer
    layers = vlm.language_model.model.decoder.layers
    n_layers, d = len(layers), vlm.language_model.config.hidden_size
    basic_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in BASIC]

    def vlm_inputs(rgb):
        img = Image.new("RGB", (224, 224), tuple(int(round(255 * x)) for x in rgb))
        return processor(images=img, text=QUESTION, return_tensors="pt").to(device, torch.float16)

    gray = vlm_inputs(tuple(x / 255 for x in GRAY))

    # ---- hooks: capture last token + image positions; optionally patch the image positions
    state = {"img_pos": None, "patch_layer": None, "mode": None, "value": None, "keep_full": False}
    last, img_mean, img_full = {}, {}, {}

    def make_hook(i):
        def hook(_m, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            pos = state["img_pos"]
            if pos is not None and state["patch_layer"] == i:
                if state["mode"] == "add":
                    hidden[:, pos, :] += state["value"].to(hidden.dtype)
                else:
                    hidden[:, pos, :] = state["value"].to(hidden.dtype)
            last[i] = hidden[0, -1].detach().float().cpu()
            if pos is not None:
                img_mean[i] = hidden[0, pos].detach().float().mean(0).cpu()
                if state["keep_full"] and i in INJECT_LAYERS:
                    img_full[i] = hidden[0, pos].detach().half().cpu()
            return out
        return hook
    for i, layer in enumerate(layers):
        layer.register_forward_hook(make_hook(i))

    # ---- where are the image tokens in the language model's sequence?
    n_img = vlm.config.num_query_tokens
    img_id = getattr(vlm.config, "image_token_id", None) or getattr(vlm.config, "image_token_index", None)
    seq_in = gray["input_ids"].shape[1]
    with torch.no_grad():
        probe = {}
        h = layers[0].register_forward_hook(lambda m, i, o: probe.update(len=(o[0] if isinstance(o, tuple) else o).shape[1]))
        vlm(**gray)
        h.remove()
    if img_id is not None and int((gray["input_ids"][0] == img_id).sum()) == n_img:
        img_pos = (gray["input_ids"][0] == img_id).nonzero().flatten()
        layout = "image placeholder tokens inside input_ids"
    elif probe["len"] == seq_in + n_img:
        img_pos = torch.arange(n_img, device=device)
        layout = "query embeddings prepended before the text"
    else:
        raise RuntimeError(f"Cannot locate image tokens: input_ids {seq_in}, hidden {probe['len']}, queries {n_img}, image id {img_id}")
    print(f"image tokens: {n_img} at positions {img_pos[0].item()}..{img_pos[-1].item()} of {probe['len']} ({layout})")
    state["img_pos"] = img_pos

    def judgement(logits_last):
        lg = logits_last.float()
        return torch.softmax(lg[basic_ids], dim=0).cpu().numpy()

    # ---- A. record
    V = np.zeros((n, n_layers, d), dtype=np.float32)          # SEEING: mean image-position state
    K = np.zeros_like(V)                                      # KNOWING: colour-name state, text only
    R = np.zeros((n, d), dtype=np.float32)                    # final-layer answer state when really seeing
    full = {L: torch.zeros((n, n_img, d), dtype=torch.float16) for L in INJECT_LAYERS}
    real_p = []
    with torch.no_grad():
        state["keep_full"] = True
        vlm(**gray)
        V_gray = torch.stack([img_mean[i] for i in range(n_layers)]).numpy()
        for i, c in enumerate(colors):
            out = vlm(**vlm_inputs(c["rgb"]))
            V[i] = torch.stack([img_mean[l] for l in range(n_layers)]).numpy()
            R[i] = last[n_layers - 1].numpy()
            for L in INJECT_LAYERS:
                full[L][i] = img_full[L]
            real_p.append(judgement(out.logits[0, -1]))
        state["keep_full"], state["img_pos"] = False, None     # text-only runs: no image positions
        for i, c in enumerate(colors):
            acc = np.zeros((n_layers, d), dtype=np.float32)
            for t in TEMPLATES:
                vlm.language_model(**tok(t.format(name=c["name"]), return_tensors="pt").to(device))
                acc += torch.stack([last[l] for l in range(n_layers)]).numpy()
            K[i] = acc / len(TEMPLATES)
        state["img_pos"] = img_pos
    seen_word = [BASIC[int(p.argmax())] for p in real_p]
    R_mean = R.mean(0)
    np.savez_compressed(out_dir / "mary_v2_states.npz", V=V.astype(np.float16), K=K.astype(np.float16),
                        R=R.astype(np.float16), V_gray=V_gray.astype(np.float16),
                        names=np.array([c["name"] for c in colors]))
    print(f"recorded {n} colours  {time.time() - t0:.0f}s")

    # ---- B. held-out prediction of the visual-site state
    cand, mu_all = candidates(K, V, colors, rng)
    pred_rows = prediction_table(cand, mu_all, V, colors)
    write_csv(out_dir / "mary_v2_prediction_rows.csv", pred_rows)
    cols_p = ["cos", "top1", "top5", "nearest_dE"]
    pred_summary = summarize(pred_rows, ["cond", "layer"], cols_p)
    pred_red = summarize([r for r in pred_rows if r["sector"] == "hue000"], ["cond", "layer"], cols_p)
    print(f"prediction done  {time.time() - t0:.0f}s")

    # ---- C. transplant at the image-token positions of a gray-patch run
    def run_gray():
        out = vlm(**gray)
        p = judgement(out.logits[0, -1])
        top1, top5, de = retrieval(last[n_layers - 1].numpy() - R_mean, R - R_mean, cur["i"], labs)
        return p, top1, top5, de

    cur, trans_rows = {"i": 0}, []
    with torch.no_grad():
        base = {}
        for i in range(n):
            cur["i"] = i
            state["patch_layer"] = None
            base[i] = run_gray()
        print(f"gray patch, nothing transplanted: model says '{BASIC[int(base[0][0].argmax())]}'")
        for L in INJECT_LAYERS:
            for i, c in enumerate(colors):
                cur["i"] = i
                for cond in CONDITIONS:
                    if cond == "none":
                        p, top1, top5, de = base[i]
                    else:
                        if cond == "real_full":
                            state["mode"], state["value"] = "set", full[L][i].to(device)
                        else:
                            vec = V[i, L] if cond == "real" else cand[cond][i, L]
                            state["mode"], state["value"] = "add", torch.from_numpy(vec - V_gray[L]).to(device)
                        state["patch_layer"] = L
                        p, top1, top5, de = run_gray()
                        state["patch_layer"] = None
                    trans_rows.append({"cond": cond, "layer": L, "color": c["name"], "sector": c["sector"],
                                       "same_word": int(p.argmax() == real_p[i].argmax()), "js": js_divergence(p, real_p[i]),
                                       "shade_top1": top1, "shade_top5": top5, "shade_dE": de,
                                       "says": BASIC[int(p.argmax())], "really_sees": seen_word[i]})
            print(f"  transplant layer {L} done  {time.time() - t0:.0f}s")
    write_csv(out_dir / "mary_v2_transplant_rows.csv", trans_rows)
    cols_t = ["same_word", "js", "shade_top1", "shade_top5", "shade_dE"]
    trans_summary = summarize(trans_rows, ["cond", "layer"], cols_t)
    trans_red = summarize([r for r in trans_rows if r["sector"] == "hue000"], ["cond", "layer"], cols_t)

    settings = {"model": VLM_ID, "question": QUESTION, "templates": TEMPLATES, "n_colors": n, "pca_k": PCA_K,
                "ridge_lambda": RIDGE_LAMBDA, "inject_layers": INJECT_LAYERS, "gray": GRAY, "seed": SEED,
                "image_token_layout": layout, "torch": torch.__version__, "transformers": transformers.__version__,
                "numpy": np.__version__, "python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0)}
    with open(out_dir / "mary_v2_summary.json", "w", encoding="utf-8") as fh:
        json.dump({"settings": settings, "prediction_all": pred_summary, "prediction_red": pred_red,
                   "transplant_all": trans_summary, "transplant_red": trans_red}, fh, indent=1)
    for name, table in [("prediction_summary", pred_summary), ("prediction_summary_red", pred_red),
                        ("transplant_summary", trans_summary), ("transplant_summary_red", trans_red)]:
        write_csv(out_dir / f"mary_v2_{name}.csv", table)

    def show(title, table, cols, only=None):
        print(f"\n== {title}")
        print("cond        layer    n   " + "   ".join(f"{c:>10s}" for c in cols))
        for r in table:
            if only is None or r["layer"] in only:
                print(f"{r['cond']:11s} {r['layer']:5d} {r['n']:4d}   " + "   ".join(f"{r[c]:10.3f}" for c in cols))
    show("PREDICTION of the visual-site state, all held-out colours", pred_summary, cols_p, INJECT_LAYERS)
    show("PREDICTION, red sector only", pred_red, cols_p, INJECT_LAYERS)
    show("TRANSPLANT at image tokens, all colours", trans_summary, cols_t)
    show("TRANSPLANT at image tokens, red sector only", trans_red, cols_t)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for cond in ["translated", "raw", "shuffled", "random"]:
        rs = [r for r in pred_summary if r["cond"] == cond]
        ax[0].plot([r["layer"] for r in rs], [r["cos"] for r in rs], marker="o", ms=3, label=cond)
    ax[0].set(xlabel="layer", ylabel="cosine with the genuine visual-site state (centred)", title="Held-out prediction")
    for cond in CONDITIONS:
        rs = [r for r in trans_summary if r["cond"] == cond]
        ax[1].plot([r["layer"] for r in rs], [r["same_word"] for r in rs], marker="o", label=cond)
        ax[2].plot([r["layer"] for r in rs], [r["shade_dE"] for r in rs], marker="o", label=cond)
    ax[1].set(xlabel="layer transplanted", ylabel="same colour word as when really seeing", title="Transplant: colour word", ylim=(0, 1.02))
    ax[2].set(xlabel="layer transplanted", ylabel="CIELAB distance to nearest genuinely-seen colour", title="Transplant: shade (lower is finer)")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "mary_v2_results.png", dpi=160)
    fig.savefig(out_dir / "mary_v2_results.pdf")
    print(f"\nTotal time {time.time() - t0:.0f}s. Everything is in: {out_dir.resolve()}")
    for f in sorted(out_dir.iterdir()):
        print(f"   {f.name}")


if __name__ == "__main__":
    main()
