"""
Mary's Room feasibility pilot.

Checks, in order:
  1. Is the language model inside BLIP-2 really identical to its text-only parent (facebook/opt-2.7b)?
     -> "Mary before release" and "Mary after release" share the same weights only if max diff is 0.
  2. Can we load the vision-language model on the GPU and get a colour answer for a solid patch?
  3. Do residual-stream hooks work for (a) a seeing run and (b) a text-only run on the same weights?

Everything printed is also saved to mary_out/pilot_<date>_<time>/run_log.txt, with the captured states.

Run:  python mary_pilot.py
"""
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, Blip2ForConditionalGeneration

class Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh
    def write(self, text):
        self.stream.write(text); self.fh.write(text); self.fh.flush()
    def flush(self):
        self.stream.flush(); self.fh.flush()

OUT = Path("mary_out") / f"pilot_{time.strftime('%Y%m%d_%H%M%S')}"
OUT.mkdir(parents=True, exist_ok=True)
_log = open(OUT / "run_log.txt", "w", encoding="utf-8")
sys.stdout, sys.stderr = Tee(sys.stdout, _log), Tee(sys.stderr, _log)
print(f"Output folder: {OUT.resolve()}")

VLM_ID = "Salesforce/blip2-opt-2.7b"
PARENT_ID = "facebook/opt-2.7b"
PROMPT = "Question: What color is this? Answer:"
COLORS = {"red": (220, 20, 30), "blue": (30, 60, 220)}

# ---------------------------------------------------------------- 1. frozen-weights check (CPU)
print("== 1. Comparing BLIP-2's language model with its text-only parent (CPU, takes a few minutes)")
vlm = Blip2ForConditionalGeneration.from_pretrained(VLM_ID, dtype=torch.float16)
parent = AutoModelForCausalLM.from_pretrained(PARENT_ID, dtype=torch.float16)
child_sd, parent_sd = vlm.language_model.state_dict(), parent.state_dict()
shared = [k for k in parent_sd if k in child_sd and parent_sd[k].shape == child_sd[k].shape]
missing = [k for k in parent_sd if k not in shared]
max_diff = max((parent_sd[k].float() - child_sd[k].float()).abs().max().item() for k in shared)
print(f"   shared tensors: {len(shared)}   not comparable: {len(missing)}   max |difference|: {max_diff:.3e}")
print("   -> identical weights" if max_diff == 0 else "   -> weights DIFFER: stop")
if missing:
    print("   not comparable (first 5):", missing[:5])
del parent, parent_sd, child_sd

# ---------------------------------------------------------------- 2. load on GPU, hooks
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"== 2. Moving the vision-language model to {device}")
vlm = vlm.to(device).eval()
processor = AutoProcessor.from_pretrained(VLM_ID)
layers = vlm.language_model.model.decoder.layers
print(f"   language model has {len(layers)} layers")

captured = {}
def make_hook(i):
    def hook(_module, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        captured[i] = hidden[0, -1].detach().float().cpu()   # last token position
    return hook
handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]

def last_token_states():
    return torch.stack([captured[i] for i in range(len(layers))])   # [layers, d_model]

# ---------------------------------------------------------------- 3a. seeing runs
seen = {}
print("== 3a. Seeing runs (solid colour patch + question)")
for name, rgb in COLORS.items():
    image = Image.new("RGB", (224, 224), rgb)
    inputs = processor(images=image, text=PROMPT, return_tensors="pt").to(device, torch.float16)
    with torch.no_grad():
        vlm(**inputs)
        seen[name] = last_token_states()
        answer_ids = vlm.generate(**inputs, max_new_tokens=5)
    answer = processor.batch_decode(answer_ids, skip_special_tokens=True)[0].strip()
    print(f"   patch={name:5s} model answers: {answer!r}")

# ---------------------------------------------------------------- 3b. text-only runs on the same weights
known = {}
print("== 3b. Text-only runs (no image; the frozen language model alone)")
tok = processor.tokenizer
for name in COLORS:
    text = f"The patch is {name}. {PROMPT}"
    ids = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        vlm.language_model(**ids)
        known[name] = last_token_states()
    print(f"   text={name:5s} captured {tuple(known[name].shape)}")

for h in handles:
    h.remove()

# ---------------------------------------------------------------- quick look: is 'seen red' closer to 'known red' than to 'known blue'?
print("== Cosine(seen X, known X) minus cosine(seen X, known other), per layer (positive = colour-specific match)")
cos = torch.nn.functional.cosine_similarity
for i in range(0, len(layers), 4):
    r = cos(seen["red"][i], known["red"][i], dim=0) - cos(seen["red"][i], known["blue"][i], dim=0)
    b = cos(seen["blue"][i], known["blue"][i], dim=0) - cos(seen["blue"][i], known["red"][i], dim=0)
    print(f"   layer {i:2d}:  red {r.item():+.4f}   blue {b.item():+.4f}")

if device == "cuda":
    print(f"== Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
torch.save({"seen": seen, "known": known}, OUT / "pilot_states.pt")
print(f"Done. Saved run_log.txt and pilot_states.pt in {OUT.resolve()}")
