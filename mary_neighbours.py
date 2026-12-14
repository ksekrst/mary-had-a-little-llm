"""Which colours are close to which, in the saved states? No model is loaded; this only reads
the files a finished run left behind.

Usage (from the project folder):
    python mary_neighbours.py mary_out\\v3_20261206_230050
    python mary_neighbours.py mary_out\\qwen_20261207_003824 orange

Second argument: the colour to list neighbours for (default: red).

Reads   <prefix>_states.npz and <prefix>_colors.csv from the folder.
Writes  into the same folder:
    <prefix>_neighbours_<colour>.csv   every other colour, with its similarity to <colour> in each space
    <prefix>_geometry.csv              how well the three spaces agree over all pairs of colours
    <prefix>_neighbours_log.txt        everything printed below

Three spaces are compared:
    colour space   CIELAB coordinates of the colour (distance = Delta E)
    seeing state   VLM, states at the image positions for the real image of the colour
    name state     text model, state at the end of the colour name, averaged over four sentences
Similarity in the two state spaces is the cosine after subtracting the mean over all colours.
"""
import csv
import sys
from pathlib import Path

import numpy as np


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def centred_cosine(X):
    """X: [n, d]. Cosine similarity between rows after removing the mean row."""
    X = X.astype(np.float32)
    X = X - X.mean(0, keepdims=True)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X @ X.T


def ranks(v):
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), dtype=np.float64)
    r[order] = np.arange(len(v))
    # average ties
    vs = v[order]
    i = 0
    while i < len(vs):
        j = i
        while j + 1 < len(vs) and vs[j + 1] == vs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(np.asarray(a, dtype=np.float64)), ranks(np.asarray(b, dtype=np.float64))
    ra -= ra.mean()
    rb -= rb.mean()
    return float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    folder = Path(sys.argv[1])
    target = sys.argv[2].lower() if len(sys.argv) > 2 else "red"
    found = sorted(folder.glob("*_states.npz"))
    if not found:
        sys.exit(f"No *_states.npz in {folder}. Give the folder of a finished run, e.g. mary_out\\v3_...")
    npz_path = found[0]
    prefix = npz_path.name[:-len("_states.npz")]
    log = open(folder / f"{prefix}_neighbours_log.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log)

    data = np.load(npz_path)
    names = [str(x) for x in data["names"]]
    n = len(names)
    with open(folder / f"{prefix}_colors.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["name"] for r in rows] == names, "colour order differs between the csv and the npz"
    lab = np.array([[float(r["L"]), float(r["a"]), float(r["b_lab"])] for r in rows])
    word = [r["really_sees"] for r in rows]
    sector = [r["sector"] for r in rows]
    if target not in names:
        sys.exit(f"'{target}' is not one of the {n} colours. Examples: {', '.join(names[:12])}")
    t = names.index(target)

    seeing_keys = sorted([k for k in data.files if k.startswith("S_layer")], key=lambda k: int(k.split("layer")[1]))
    # text model: BLIP-2 run saves K_layer*, Qwen run saves Kparent_layer* (text parent) and Kvlm_layer*
    name_prefix = "Kparent_layer" if any(k.startswith("Kparent_layer") for k in data.files) else "K_layer"
    name_keys = sorted([k for k in data.files if k.startswith(name_prefix)], key=lambda k: int(k.split("layer")[1]))
    print(f"Folder: {folder}")
    print(f"{n} colours. Seeing states (VLM): {', '.join(seeing_keys)}. Name states (text model): {', '.join(name_keys)}")

    dE = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=2)                    # [n, n]
    sim_see = {k: centred_cosine(data[k].reshape(n, -1)) for k in seeing_keys}
    sim_name = {k: centred_cosine(data[k]) for k in name_keys}
    see0 = seeing_keys[0]

    # ------------------------------------------------------------------ neighbours of the target colour
    others = [i for i in range(n) if i != t]

    def rank_of(sim_row):
        order = sorted(others, key=lambda i: -sim_row[i])
        return {i: r + 1 for r, i in enumerate(order)}, order

    rk_lab, order_lab = rank_of(-dE[t])
    rk_see = {k: rank_of(sim_see[k][t]) for k in seeing_keys}
    rk_name = {k: rank_of(sim_name[k][t]) for k in name_keys}

    out_rows = []
    for i in others:
        row = {"colour": names[i], "sector": sector[i], "vlm_word_for_real_image": word[i],
               "deltaE_to_target": round(float(dE[t, i]), 2), "rank_colour_space": rk_lab[i]}
        for k in seeing_keys:
            row[f"cos_seeing_{k}"] = round(float(sim_see[k][t, i]), 4)
            row[f"rank_seeing_{k}"] = rk_see[k][0][i]
        for k in name_keys:
            row[f"cos_name_{k}"] = round(float(sim_name[k][t, i]), 4)
            row[f"rank_name_{k}"] = rk_name[k][0][i]
        out_rows.append(row)
    out_rows.sort(key=lambda r: r[f"rank_seeing_{see0}"])
    p = folder / f"{prefix}_neighbours_{target.replace(' ', '_')}.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    print(f"\nTarget colour: {target}  (sector {sector[t]}, the VLM's word for its real image: {word[t]})")

    def show(title, order, value, fmt):
        print(f"\n{title}")
        print(f"  {'rank':>4}  {'colour':<18} {'value':>8}  {'Delta E':>8}  VLM word")
        for r, i in enumerate(order[:10], 1):
            print(f"  {r:>4}  {names[i]:<18} {fmt(value(i)):>8}  {dE[t, i]:>8.1f}  {word[i]}")

    show("10 nearest in colour space (CIELAB)", order_lab, lambda i: dE[t, i], lambda v: f"{v:.1f}")
    for k in seeing_keys:
        show(f"10 nearest by seeing state, VLM, {k}  (value = cosine)", rk_see[k][1],
             lambda i, k=k: sim_see[k][t, i], lambda v: f"{v:.3f}")
    for k in name_keys:
        show(f"10 nearest by name state, text model, {k}  (value = cosine)", rk_name[k][1],
             lambda i, k=k: sim_name[k][t, i], lambda v: f"{v:.3f}")

    ask = [c for c in ["orange", "pink", "blue", "green"] if c in names and c != target]
    if ask:
        print(f"\nWhere some familiar colours stand relative to {target} (rank 1 = most similar, out of {n - 1}):")
        print(f"  {'colour':<10} {'Delta E':>8}  {'colour space':>12}  " +
              "  ".join(f"{'see ' + k.split('_')[1]:>11}" for k in seeing_keys) + "  " +
              "  ".join(f"{'name ' + k.split('_')[1]:>12}" for k in name_keys))
        for c in ask:
            i = names.index(c)
            print(f"  {c:<10} {dE[t, i]:>8.1f}  {rk_lab[i]:>12}  " +
                  "  ".join(f"{rk_see[k][0][i]:>11}" for k in seeing_keys) + "  " +
                  "  ".join(f"{rk_name[k][0][i]:>12}" for k in name_keys))

    # ------------------------------------------------------------------ agreement of the spaces over all pairs
    iu = np.triu_indices(n, k=1)
    d_lab = dE[iu]
    near, far = d_lab < np.median(d_lab), d_lab >= np.median(d_lab)
    geo = []
    for k in seeing_keys:
        d = 1.0 - sim_see[k][iu]
        geo.append({"space_a": "colour space", "space_b": f"seeing state {k}", "spearman_all_pairs": spearman(d_lab, d),
                    "spearman_near_pairs": spearman(d_lab[near], d[near]), "spearman_far_pairs": spearman(d_lab[far], d[far])})
    for k in name_keys:
        d = 1.0 - sim_name[k][iu]
        geo.append({"space_a": "colour space", "space_b": f"name state {k}", "spearman_all_pairs": spearman(d_lab, d),
                    "spearman_near_pairs": spearman(d_lab[near], d[near]), "spearman_far_pairs": spearman(d_lab[far], d[far])})
    d_see = 1.0 - sim_see[see0][iu]
    for k in name_keys:
        d = 1.0 - sim_name[k][iu]
        geo.append({"space_a": f"seeing state {see0}", "space_b": f"name state {k}", "spearman_all_pairs": spearman(d_see, d),
                    "spearman_near_pairs": spearman(d_see[near], d[near]), "spearman_far_pairs": spearman(d_see[far], d[far])})
    for g in geo:
        for c in ("spearman_all_pairs", "spearman_near_pairs", "spearman_far_pairs"):
            g[c] = round(g[c], 3)
    with open(folder / f"{prefix}_geometry.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(geo[0].keys()))
        w.writeheader()
        w.writerows(geo)

    print(f"\nDo the spaces agree on which colours are close? Spearman correlation over all {len(d_lab)} pairs of colours")
    print("(1 = same ordering of distances, 0 = unrelated). 'near' = pairs closer than the median Delta E.")
    print(f"  {'space A':<22} {'space B':<26} {'all':>6} {'near':>6} {'far':>6}")
    for g in geo:
        print(f"  {g['space_a']:<22} {g['space_b']:<26} {g['spearman_all_pairs']:>6.3f} "
              f"{g['spearman_near_pairs']:>6.3f} {g['spearman_far_pairs']:>6.3f}")
    print(f"\nSaved: {p.name}, {prefix}_geometry.csv, {prefix}_neighbours_log.txt")


if __name__ == "__main__":
    main()
