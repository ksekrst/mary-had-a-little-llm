"""
Mary's Room on a current open-weight LLM: Qwen2.5-VL-3B-Instruct, with the text-only
Qwen2.5-3B-Instruct as Mary before release.

Same experiment, same analysis code and same decision rule as mary_v3.py (which ran on BLIP-2/OPT):
predict the exact visual tokens for colours never used to fit the map, overwrite them in a
gray-patch run, and compare the model's judgement with what it does when it really sees the colour.

What differs from the BLIP-2 run
  * Mary's text knowledge (text_map) comes from the separate text-only parent model, which has never
    received an image. The vision-language model was initialised from it and then trained further,
    so its language backbone is no longer identical. The script reports how far it moved.
  * The image is shown through the model's chat template with the question
    "What color is this? Answer with one word."
  * Colour words are scored over their spelling variants ("Red", "red", " red", ...).
  * raw_text uses the vision-language model's own text-only name state (same residual space).

Everything else (three deprivation schemes, maps, controls, bootstrap verdicts, saved outputs) is
identical to v3. Outputs go to mary_out/qwen_<date>_<time>/ and are written after every layer.

Needs mary_full.py and mary_v3.py in the same folder, and torchvision installed (the Qwen processor
requires it):   uv add torchvision     (or: pip install torchvision from the same CUDA index as torch)
First run downloads about 14 GB (two models).
Run:  python mary_llm.py
"""
import gc
import json
import sys
import time

import numpy as np

from mary_full import BASIC, GRAY, SEED, js_divergence, load_colors, start_run, summarize, write_csv
from mary_v3 import (BASELINES, CONDITIONS, INJECT_LAYERS, MAPS, N_BOOT, N_RANDOM_FOLDS, PRIMARY_LAYER, SCHEME_LABEL, SCHEMES,
                     SIGMAS, LAMBDAS, TEMPLATES, TEXT_LAYERS, build_candidates, make_folds, nearest_seen, prediction_rows, verdicts)

VLM_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
PARENT_ID = "Qwen/Qwen2.5-3B-Instruct"
QUESTION = "What color is this? Answer with one word."
IMAGE_SIDE = 224


def find_layers(model, label):
    """Locate the language model's stack of decoder layers without relying on attribute names."""
    import torch.nn as nn
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and name.split(".")[-1] == "layers" and "visual" not in name and "vision" not in name:
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is None:
        raise RuntimeError(f"Could not find the decoder layers of the {label} model.")
    print(f"{label}: decoder layers at '{best[0]}' ({len(best[1])} layers)")
    return best[1]


def load_parent():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(PARENT_ID, dtype=torch.bfloat16).to("cuda").eval()
    return model, AutoTokenizer.from_pretrained(PARENT_ID), "cuda"


def load_vlm():
    import torch
    from transformers import AutoProcessor
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VLM
    except ImportError:
        from transformers import AutoModelForImageTextToText as VLM
    model = VLM.from_pretrained(VLM_ID, dtype=torch.bfloat16).to("cuda").eval()
    return model, AutoProcessor.from_pretrained(VLM_ID), "cuda", torch.bfloat16


def linear_cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))


def main():
    try:
        import torchvision  # noqa: F401
    except ImportError:
        sys.exit("torchvision is not installed and the Qwen processor needs it. Run:  uv add torchvision   then start again.")
    import torch
    import transformers
    from PIL import Image

    out_dir = start_run("qwen")
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    colors = load_colors()
    n = len(colors)
    labs = np.stack([c["lab"] for c in colors])
    folds = make_folds(colors, rng)
    text_layers = sorted(set(TEXT_LAYERS) | set(INJECT_LAYERS))
    last = {}

    def capture_last(layers):
        def make(i):
            def hook(_m, _inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                last[i] = hidden[0, -1].detach().float().cpu()
            return hook
        return [layer.register_forward_hook(make(i)) for i, layer in enumerate(layers)]

    # ---------------------------------------------------------------- 1. Mary before release: text-only parent
    parent, ptok, pdev = load_parent()
    p_layers = find_layers(parent, "text-only parent")
    handles = capture_last(p_layers)
    K_parent = {l: np.zeros((n, parent.config.hidden_size), dtype=np.float32) for l in TEXT_LAYERS}
    with torch.no_grad():
        for i, c in enumerate(colors):
            for t in TEMPLATES:
                parent(**ptok(t.format(name=c["name"]), return_tensors="pt").to(pdev))
                for l in TEXT_LAYERS:
                    K_parent[l][i] += last[l].numpy() / len(TEMPLATES)
    for h in handles:
        h.remove()
    del parent, p_layers, handles
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"parent: recorded name states for {n} colours and released the model  {time.time() - t0:.0f}s")

    # ---------------------------------------------------------------- 2. Mary after release: vision-language model
    vlm, processor, device, dtype = load_vlm()
    tok = processor.tokenizer
    layers = find_layers(vlm, "vision-language model")
    n_layers = len(layers)
    variants = {w: [w, w.capitalize(), " " + w, " " + w.capitalize()] for w in BASIC}
    variants["gray"] += ["grey", "Grey", " grey", " Grey"]
    word_ids = [sorted({tok.encode(v, add_special_tokens=False)[0] for v in variants[w]}) for w in BASIC]

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}]
    chat_text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def vlm_inputs(rgb):
        img = Image.new("RGB", (IMAGE_SIDE, IMAGE_SIDE), tuple(int(round(255 * x)) for x in rgb))
        return processor(text=[chat_text], images=[img], return_tensors="pt").to(device, dtype)

    gray = vlm_inputs(tuple(x / 255 for x in GRAY))
    img_id = getattr(vlm.config, "image_token_id", None)
    if img_id is None:
        img_id = tok.convert_tokens_to_ids("<|image_pad|>")
    img_pos = (gray["input_ids"][0] == img_id).nonzero().flatten()
    n_img = int(img_pos.numel())
    if n_img == 0:
        raise RuntimeError("No image placeholder tokens found in the prompt.")
    print(f"image tokens: {n_img} at positions {img_pos[0].item()}..{img_pos[-1].item()} of {gray['input_ids'].shape[1]}")

    state = {"vlm_run": False, "patch_layer": None, "value": None}
    img_full = {}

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
        scores = torch.stack([torch.logsumexp(lg[ids], dim=0) for ids in word_ids])
        return torch.softmax(scores, dim=0).cpu().numpy(), int(lg.argmax())

    with torch.no_grad():
        state["vlm_run"] = True
        first = vlm(**gray)
        d = int(last[0].shape[0])
        S = {L: np.zeros((n, n_img, d), dtype=np.float32) for L in INJECT_LAYERS}
        K_vl = {l: np.zeros((n, d), dtype=np.float32) for l in text_layers}
        R = np.zeros((n, d), dtype=np.float32)
        real_p, real_top = [], []
        for i, c in enumerate(colors):
            inp = vlm_inputs(c["rgb"])
            if i == 0 and not torch.equal(inp["input_ids"], gray["input_ids"]):
                raise RuntimeError("The prompt tokens differ between images; the transplant assumes they are identical.")
            p, top = judge(vlm(**inp))
            real_p.append(p); real_top.append(top)
            R[i] = last[n_layers - 1].numpy()
            for L in INJECT_LAYERS:
                S[L][i] = img_full[L].numpy()
        state["vlm_run"] = False
        for i, c in enumerate(colors):
            for t in TEMPLATES:
                vlm(**tok(t.format(name=c["name"]), return_tensors="pt").to(device))
                for l in text_layers:
                    K_vl[l][i] += last[l].numpy() / len(TEMPLATES)
    seen_word = [BASIC[int(p.argmax())] for p in real_p]
    R_mean = R.mean(0)
    R_centred = R - R_mean
    print(f"vision-language model: recorded {n} colours  {time.time() - t0:.0f}s")
    print("what the model says when it really sees each colour:", {w: seen_word.count(w) for w in BASIC})
    says = {}
    for t in real_top:
        says[tok.decode([t]).strip()] = says.get(tok.decode([t]).strip(), 0) + 1
    print("its first answer tokens:", dict(sorted(says.items(), key=lambda kv: -kv[1])[:12]))

    drift_rows = [{"layer": l, "cka_parent_vs_vlm_text_states": linear_cka(K_parent[l], K_vl[l])} for l in TEXT_LAYERS]
    write_csv(out_dir / "mary_qwen_text_state_drift.csv", drift_rows)
    print("similarity of colour-name states, parent vs vision-language model (linear CKA, 1 = same geometry):",
          {r["layer"]: round(r["cka_parent_vs_vlm_text_states"], 3) for r in drift_rows})

    np.savez_compressed(out_dir / "mary_qwen_states.npz", R=R.astype(np.float16), real_p=np.array(real_p),
                        names=np.array([c["name"] for c in colors]),
                        **{f"S_layer{L}": S[L].astype(np.float16) for L in INJECT_LAYERS},
                        **{f"Kparent_layer{l}": K_parent[l].astype(np.float16) for l in TEXT_LAYERS},
                        **{f"Kvlm_layer{l}": K_vl[l].astype(np.float16) for l in text_layers})
    write_csv(out_dir / "mary_qwen_colors.csv", [
        {"name": c["name"], "r": round(c["rgb"][0], 4), "g": round(c["rgb"][1], 4), "b": round(c["rgb"][2], 4),
         "L": round(float(c["lab"][0]), 2), "a": round(float(c["lab"][1]), 2), "b_lab": round(float(c["lab"][2]), 2),
         "sector": c["sector"], "really_sees": seen_word[i], "really_says_token": tok.decode([real_top[i]]).strip()}
        for i, c in enumerate(colors)])
    print(f"raw states saved  {time.time() - t0:.0f}s")

    # ---------------------------------------------------------------- 3. predict and transplant, layer by layer
    cols_p = ["cos", "top1", "top5", "nearest_dE"]
    cols_t = ["same_word", "same_token", "js", "shade_top1", "shade_top5", "shade_dE"]
    pred_rows, trans_rows, chosen_rows = [], [], []

    def save_tables():
        tables = {}
        if pred_rows:
            write_csv(out_dir / "mary_qwen_prediction_rows.csv", pred_rows)
            tables["prediction_summary"] = summarize(pred_rows, ["scheme", "layer", "cond"], cols_p)
        if trans_rows:
            write_csv(out_dir / "mary_qwen_transplant_rows.csv", trans_rows)
            tables["transplant_summary"] = summarize(trans_rows, ["scheme", "layer", "cond"], cols_t)
            tables["transplant_summary_red"] = summarize([r for r in trans_rows if r["sector"] == "hue000"], ["scheme", "layer", "cond"], cols_t)
            tables["transplant_by_sector"] = summarize(trans_rows, ["scheme", "layer", "cond", "sector"], cols_t)
        if chosen_rows:
            write_csv(out_dir / "mary_qwen_map_settings.csv", chosen_rows)
        for name, table in tables.items():
            write_csv(out_dir / f"mary_qwen_{name}.csv", table)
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
                "really_sees": seen_word[i], "really_says_token": tok.decode([real_top[i]]).strip()}

    with torch.no_grad():
        state["vlm_run"], state["patch_layer"] = True, None
        p0, top0 = judge(first)
        vlm(**gray)
        base = (p0, top0, last[n_layers - 1].numpy())
        print(f"gray patch untouched: model says '{tok.decode([top0]).strip()}'")
        for L in INJECT_LAYERS:
            mean_all = S[L].mean(0)
            fixed = {i: [transplant(i, "real_full", L, S[L][i]),
                         transplant(i, "real_half", L, mean_all + 0.5 * (S[L][i] - mean_all)),
                         transplant(i, "none", L, None)] for i in range(n)}
            ceiling = float(np.mean([fixed[i][0]["same_word"] for i in range(n)]))
            print(f"  layer {L}: ceiling check, real_full same_word = {ceiling:.3f}  {time.time() - t0:.0f}s")
            if ceiling < 0.9:
                print("  WARNING: the ceiling condition is below 0.9 at this layer; treat this layer as unreliable.")
            for scheme in SCHEMES:                                      # one scheme at a time keeps memory small
                cand, mu_full, chosen, Q, tested = build_candidates(S[L], K_parent, K_vl[L], colors, {scheme: folds[scheme]}, rng)
                for row in chosen:
                    row["layer"] = L
                chosen_rows += chosen
                pred_rows += prediction_rows(cand, mu_full, S[L], Q, colors, L, tested)
                for i in np.where(tested[scheme])[0]:
                    trans_rows += [dict(r, scheme=scheme) for r in fixed[int(i)]]
                    trans_rows += [dict(transplant(int(i), m, L, cand[scheme][m][i]), scheme=scheme) for m in MAPS]
                del cand, mu_full, Q
                gc.collect()
                save_tables()
                print(f"  layer {L}: scheme '{scheme}' done and saved  {time.time() - t0:.0f}s")

    tables = save_tables()

    # ---------------------------------------------------------------- 4. report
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
        show("PREDICTION of the visual tokens", tables["prediction_summary"], cols_p, scheme, PRIMARY_LAYER)

    verdict_rows, lines = [], []
    for L in INJECT_LAYERS:
        v, ln = verdicts(trans_rows, L, np.random.default_rng(SEED + 1))
        verdict_rows += v
        lines += ln
    write_csv(out_dir / "mary_qwen_verdicts.csv", verdict_rows)
    print(f"\n== VERDICTS (same decision rule as v3; primary is scheme=sector, layer={PRIMARY_LAYER})")
    print("\n".join(lines))

    counts = {}
    for r in chosen_rows:
        key = (r["layer"], r["scheme"], r["map"], r["option"], r["lambda"])
        counts[key] = counts.get(key, 0) + 1
    print("\n== Map settings chosen on training colours (count of folds)")
    for key, cnt in sorted(counts.items()):
        if key[0] == PRIMARY_LAYER and not key[2].startswith("shuffled"):
            print(f"   layer {key[0]} {key[1]:6s} {key[2]:9s} {key[3]:14s} lambda={key[4]:g}  x{cnt}")

    print(f"\n== What the model says for the red sector, scheme=sector, layer {PRIMARY_LAYER} (first answer token)")
    for c in [c for c in colors if c["sector"] == "hue000"]:
        rs = {r["cond"]: r for r in trans_rows if r["layer"] == PRIMARY_LAYER and r["scheme"] == "sector" and r["color"] == c["name"]}
        print(f"   {c['name']:16s} really: {rs['real_full']['really_says_token']:8s} | " +
              "  ".join(f"{m}: {rs[m]['says_token']}" for m in ["text_map", "phys_lin", "phys_rbf", "nn_tokens", "mean_tokens", "raw_text"]))

    settings = {"model": VLM_ID, "parent": PARENT_ID, "question": QUESTION, "chat_prompt": chat_text, "image_side": IMAGE_SIDE,
                "n_image_tokens": n_img, "templates": TEMPLATES, "n_colors": n, "inject_layers": INJECT_LAYERS,
                "primary_layer": PRIMARY_LAYER, "text_layers": TEXT_LAYERS, "lambdas": LAMBDAS, "sigmas": SIGMAS, "schemes": SCHEME_LABEL,
                "n_random_folds": N_RANDOM_FOLDS, "n_boot": N_BOOT, "gray": GRAY, "seed": SEED, "word_variants": variants,
                "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
                "python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    with open(out_dir / "mary_qwen_summary.json", "w", encoding="utf-8") as fh:
        json.dump({"settings": settings, "text_state_drift": drift_rows, "verdicts": verdict_rows, **tables}, fh, indent=1)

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
                ax[a, b].set_title(f"Qwen2.5-VL-3B, {SCHEME_LABEL[scheme]}, layer {PRIMARY_LAYER}: {title}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "mary_qwen_results.png", dpi=160)
        fig.savefig(out_dir / "mary_qwen_results.pdf")
    except Exception as e:
        print(f"(figure skipped: {e!r})")

    try:                                                              # how far did vision training move the language backbone?
        from transformers import AutoModelForCausalLM
        print("\n== Language-backbone weights, text-only parent vs vision-language model (CPU)")
        parent = AutoModelForCausalLM.from_pretrained(PARENT_ID, dtype=torch.bfloat16)
        key = lambda k: "layers." + k.split(".layers.", 1)[1]
        psd = {key(k): v for k, v in parent.state_dict().items() if ".layers." in k}
        vsd = {key(k): v for k, v in vlm.state_dict().items() if ".layers." in k and "visual" not in k and "vision" not in k}
        rel = []
        for k in psd:
            if k in vsd and psd[k].shape == vsd[k].shape:
                a, b = psd[k].float(), vsd[k].detach().float().cpu()
                rel.append(float((a - b).norm() / (a.norm() + 1e-12)))
        rel = np.array(rel)
        print(f"   compared {len(rel)} tensors: identical {int((rel == 0).sum())}, median relative change {np.median(rel):.4f}, max {rel.max():.4f}")
        with open(out_dir / "mary_qwen_weight_drift.json", "w", encoding="utf-8") as fh:
            json.dump({"n_tensors": int(len(rel)), "n_identical": int((rel == 0).sum()), "median_relative_change": float(np.median(rel)),
                       "mean_relative_change": float(rel.mean()), "max_relative_change": float(rel.max())}, fh, indent=1)
    except Exception as e:
        print(f"(weight comparison skipped: {e!r})")

    print(f"\nTotal time {time.time() - t0:.0f}s. Everything is in: {out_dir.resolve()}")
    for f in sorted(out_dir.iterdir()):
        print(f"   {f.name}")


if __name__ == "__main__":
    main()
