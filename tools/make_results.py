"""Builds RESULTS.md from the two mary_plus run logs in results/runs/. Run: python tools/make_results.py"""
import re
import os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','')
LOGS={'BLIP-2 (Salesforce/blip2-opt-2.7b) with OPT-2.7B':'results/runs/plus_blip_20261214_022710/run_log.txt',
      'Qwen2.5-VL-3B-Instruct with Qwen2.5-3B-Instruct':'results/runs/plus_qwen_20261214_031644/run_log.txt'}
ROOMS=['random shades (15 at a time)','30° band','90° band','150° band','210° band','every hue (grays kept)']
ROWS=[('real_full','Real seeing state written in (ceiling)'),('phys_rbf','Predicted from color coordinates (structure rule)'),
      ('nn_tokens','Copy of the nearest kept color'),('txt_name','Text rule: color name'),('txt_rgb','Text rule: RGB'),
      ('txt_hex','Text rule: hex'),('txt_hsl','Text rule: HSL'),('txt_all','Text rule: all four'),
      ('two_name','Two-step text rule: name'),('two_rgb','Two-step text rule: RGB'),('two_hex','Two-step text rule: hex'),
      ('two_hsl','Two-step text rule: HSL'),('two_all','Two-step text rule: all four'),
      ('raw_text','Color name in place of the image (no rule)'),('mean_tokens','Average seeing state of kept colors'),
      ('none','Gray image, nothing written in (floor)')]
def sections(lines):
    idx=[i for i,l in enumerate(lines) if l.startswith('== ')]+[len(lines)]
    return {lines[a][3:].strip():lines[a:b] for a,b in zip(idx,idx[1:])}
def find(secs,key):
    for k,v in secs.items():
        if k.startswith(key): return v
    raise KeyError(key)
def curve(sec):
    shade,word={},{}; cur=None
    for l in sec:
        if 'shade error' in l: cur=shade
        elif 'same colour word' in l or 'same color word' in l or 'same word' in l: cur=word
        m=re.match(r'\s+(\w+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*$',l)
        if m and cur is not None: cur[m.group(1)]=[float(x) for x in m.groups()[1:]]
    return shade,word
out=[]
out.append('# Results\n')
out.append('All numbers on this page are taken from the run logs in `results/runs/` by a script. Nothing is retyped.\n')
out.append('Setting for every table here: states written at layer 0 (the output of the first layer of the language model inside the VLM), scored on the 140 chromatic colors.\n')
out.append('Each cell shows **right color word, shade error**. The word score is the share of tested colors for which the VLM gives the same basic color word as for the real image (higher is better). The shade error is a CIELAB distance between the true color and the color whose real answer state is closest to the VLM\'s answer state (lower is better).\n')
out.append('The first column is labeled "single shades withheld" in the logs and "one shade" in the run figures. In the script it is 10 random groups of 15 colors, one group withheld at a time.\n')
for title,path in LOGS.items():
    lines=open(R+path,encoding='utf-8').read().splitlines()
    secs=sections(lines)
    shade,word=curve(find(secs,'BLIND-SPOT CURVE'))
    assert shade and word, (title, list(secs))
    out.append(f'\n## {title}\n')
    out.append('| Written into the VLM | '+' | '.join(ROOMS)+' |')
    out.append('|---|'+'---|'*len(ROOMS))
    for key,label in ROWS:
        if key not in shade: continue
        cells=[f'{round(100*w):d}%, {s:.2f}' for w,s in zip(word[key],shade[key])]
        out.append(f'| {label} (`{key}`) | '+' | '.join(cells)+' |')
    for key,head in [('VERDICTS','Pass or fail under the rule fixed before the run'),
                     ('Do the spaces agree','Agreement between color space, seeing states and text states'),
                     ('Can the text model locate','How precisely the text locates a color'),
                     ('Map settings chosen','Settings chosen on the kept colors'),
                     ('What the model says','What the VLM says for the red band')]:
        sec=find(secs,key)
        body=[l.rstrip() for l in sec]
        while body and not body[-1].strip(): body.pop()
        # the last section is followed by the list of saved files: cut it there
        cut=[i for i,l in enumerate(body) if l.lower().startswith('saved') or l.lower().startswith('files') or l.lower().startswith('done') or l.lower().startswith('total time')]
        if cut: body=body[:cut[0]]
        out.append(f'\n### {head}\n\n```text\n'+'\n'.join(body)+'\n```')
open(R+'RESULTS.md','w',encoding='utf-8').write('\n'.join(out)+'\n')
print('ok',len('\n'.join(out)))
