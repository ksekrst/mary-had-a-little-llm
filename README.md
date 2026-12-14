# Mary's Room in model activations

Code and outputs for a small experiment presented in the talk "Mary Had a Little LLM" (AI Consciousness Engineering Workshop, University of Bamberg, 15 December 2026).

The experiment asks one question about two vision-language models. Can the internal state that an image of a color produces be reached without giving that image, either from the states of other colors or from text about the color?

It is a prototype: two small models, solid color patches, one run per model. It makes no claim about experience.

## Models

| Pair | Vision-language model (VLM) | Text model |
|---|---|---|
| BLIP-2 | `Salesforce/blip2-opt-2.7b` | `facebook/opt-2.7b` |
| Qwen | `Qwen/Qwen2.5-VL-3B-Instruct` | `Qwen/Qwen2.5-3B-Instruct` |

A VLM here has three parts: a vision encoder, a connector, and a language model. In BLIP-2 the language model is frozen and its weights are identical to OPT-2.7B (checked by `mary_pilot.py`). In Qwen2.5-VL the language model was trained further with images, so its weights differ from the text model.

## Terms

- **Position**: the place of one token in the input sequence. The VLM's sequence has image positions (32 in BLIP-2, 64 in Qwen2.5-VL for these images) followed by text positions.
- **State**: the vector at one position after one layer.
- **Seeing state**: the states at the image positions when the VLM gets an image of a color. They are recorded and overwritten at the output of a layer of the language model. "Layer 0" is the output of its first layer, one step after the connector's output. Layers 4 and 12 were also run.
- **Description**: a vector that describes a color without an image. Two kinds are used: the color's CIELAB coordinates, and the text model's state for sentences about the color (its name, RGB values, hex code, or HSL values).

## Procedure

1. **Record.** The VLM gets 150 solid color patches (224 x 224 pixels), one at a time, with a question about the color. The seeing state of each color is saved. The colors are the 150 most common names in the xkcd color survey (Munroe 2010), as shipped in `matplotlib`.
2. **Withhold.** Some colors are removed from the saved set. Two schemes are used: 10 random groups of 15 colors, one group at a time; and bands of hue centered on one 30° sector, with widths of 30°, 90°, 150° and 210°. A sixth condition withholds every hue and keeps only the grays. In the band conditions the tested colors are always the central 30° sector.
3. **Predict.** A kernel ridge regression is fitted on the kept colors only. It maps a description to a seeing state. Its settings are chosen by leave-one-out error on the kept colors. It is then given the description of each withheld color and outputs a predicted seeing state.
4. **Test.** The VLM gets a gray image. During the run, the states at the image positions are overwritten with the predicted seeing state. The VLM's answer is compared with its answer for the real image on two scores: the basic color word, and the shade (a CIELAB distance, see `RESULTS.md`).

## Conditions

Names as they appear in the logs and CSV files.

| Name | What is written into the VLM |
|---|---|
| `real_full` | the real seeing state (ceiling) |
| `phys_rbf`, `phys_lin` | prediction from CIELAB coordinates, with an RBF or a linear kernel |
| `txt_<book>` | prediction from the text model's state, where `<book>` is `name`, `rgb`, `hex`, `hsl` or `all` |
| `two_<book>` | two steps: text model's state to CIELAB coordinates, then `phys_rbf` |
| `nn_tokens` | the real seeing state of the nearest kept color, unchanged |
| `mean_tokens` | the average seeing state of the kept colors |
| `raw_text` | no fitted rule: the average seeing state of the kept colors plus the offset of the color's name state, the same vector at every image position |
| `shuffled_*`, `txtsh_*`, `twosh_*` | the same rules fitted with descriptions shuffled across colors |
| `none` | nothing (floor) |

## Pass rule

Fixed before the runs. A rule passes a condition only if it beats `mean_tokens`, `nn_tokens`, `raw_text` and its own shuffled control on both the color word and the shade (paired bootstrap over colors, 5000 resamples, lower bound of the 95% interval above 0). The primary condition is the 30° band at layer 0.

## Results in brief

Full tables are in `RESULTS.md`, generated from the logs by `tools/make_results.py`. Layer 0, 140 chromatic colors, shown as right color word and shade error.

| Withheld | BLIP-2 `phys_rbf` | BLIP-2 `nn_tokens` | Qwen `phys_rbf` | Qwen `nn_tokens` |
|---|---|---|---|---|
| random groups of 15 | 94%, 3.15 | 84%, 10.60 | 94%, 2.15 | 81%, 10.61 |
| 30° band | 81%, 13.13 | 64%, 18.80 | 85%, 7.50 | 63%, 18.81 |
| 90° band | 34%, 55.43 | 41%, 34.91 | 39%, 38.70 | 33%, 34.91 |
| 150° band | 12%, 89.83 | 29%, 47.19 | 16%, 76.44 | 25%, 47.19 |
| 210° band | 4%, 98.17 | 18%, 51.90 | 24%, 79.13 | 18%, 51.90 |
| every hue | 32%, 75.97 | 19%, 52.48 | 8%, 74.71 | 18%, 52.48 |

- `phys_rbf` passes for the random groups and for the 30° band at layers 0 and 4 in both models, and for the random groups only at layer 12. It fails for every wider band and for the every-hue condition.
- `phys_lin` fails in every condition.
- None of the ten text rules passes in any condition, layer or model (0 of 360 tests).
- `raw_text` in Qwen2.5-VL gives the right color word in 63% of cases for the 30° band, the same as `nn_tokens`, with a shade error of 47.69 against 18.81.

## Limits

- Two small models, solid color patches, one run per model.
- Both VLMs saw every color during their own training. Colors are withheld only from the fitted rule.
- The rules are simple regressions fitted on fewer than 150 colors. A failure of a text rule here does not show that no mapping from text could work.
- The text descriptions were extended (RGB, hex, HSL, two-step rules) after the first runs. A pass by one of them would have been post hoc.
- Colors are placed in CIELAB, a space built from human judgments. The agreement between CIELAB distances and distances between seeing states is partial (Spearman 0.46 in BLIP-2 and 0.72 in Qwen2.5-VL at layer 0).
- Nothing here bears on whether any system has experiences.

## Running it

Requirements are in `requirements.txt`. Install a CUDA build of PyTorch that matches your driver. `setup_mary.ps1` does this on Windows.

```
python mary_pilot.py          # checks weights, a color answer, and the hooks
python mary_plus.py           # both model pairs, one after the other
python mary_plus.py blip      # BLIP-2 pair only
python mary_plus.py qwen      # Qwen pair only
```

Each run writes to its own folder, `mary_out/plus_<model>_<date>_<time>/`: the console log, all tables as CSV, the settings, the recorded states and the figure. The runs reported here took 2970 s (BLIP-2) and 5389 s (Qwen) on one RTX 4080 with 16 GB.

## Files

| Path | Content |
|---|---|
| `mary_plus.py` | the experiment reported here |
| `mary_pilot.py` | feasibility checks |
| `mary_full.py`, `mary_v2.py`, `mary_v3.py`, `mary_llm.py` | earlier versions. `mary_plus.py` imports helpers from `mary_full.py` and `mary_v3.py` |
| `mary_neighbours.py` | offline look at nearest neighbors in the saved states |
| `results/runs/` | the full output folder of every run: console log, tables (CSV), settings (JSON) and figure. `plus_blip_*` and `plus_qwen_*` are the runs reported here; `full_*`, `v2_*`, `v3_*` and `qwen_*` are earlier versions. The recorded states (`.npz`) are not included because of their size |
| `RESULTS.md` | tables from the two `mary_plus` logs |
| `figures/` | figures and the scripts that draw them |
| `tools/make_results.py` | builds `RESULTS.md` from the logs |

The logs are the console output of each run with two edits: local folder prefixes were removed from paths. All other files are unchanged. The run figures label the random-groups condition "one shade".

## Contact

Kristina Šekrst, cogsci.online
