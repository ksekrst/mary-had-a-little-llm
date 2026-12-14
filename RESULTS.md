# Results

All numbers on this page are taken from the run logs in `results/runs/` by a script. Nothing is retyped.

Setting for every table here: states written at layer 0 (the output of the first layer of the language model inside the VLM), scored on the 140 chromatic colors.

Each cell shows **right color word, shade error**. The word score is the share of tested colors for which the VLM gives the same basic color word as for the real image (higher is better). The shade error is a CIELAB distance between the true color and the color whose real answer state is closest to the VLM's answer state (lower is better).

The first column is labeled "single shades withheld" in the logs and "one shade" in the run figures. In the script it is 10 random groups of 15 colors, one group withheld at a time.


## BLIP-2 (Salesforce/blip2-opt-2.7b) with OPT-2.7B

| Written into the VLM | random shades (15 at a time) | 30° band | 90° band | 150° band | 210° band | every hue (grays kept) |
|---|---|---|---|---|---|---|
| Real seeing state written in (ceiling) (`real_full`) | 100%, 0.00 | 100%, 0.00 | 100%, 0.00 | 100%, 0.00 | 100%, 0.00 | 100%, 0.00 |
| Predicted from color coordinates (structure rule) (`phys_rbf`) | 94%, 3.15 | 81%, 13.13 | 34%, 55.43 | 12%, 89.83 | 4%, 98.17 | 32%, 75.97 |
| Copy of the nearest kept color (`nn_tokens`) | 84%, 10.60 | 64%, 18.80 | 41%, 34.91 | 29%, 47.19 | 18%, 51.90 | 19%, 52.48 |
| Text rule: color name (`txt_name`) | 81%, 32.99 | 68%, 45.68 | 41%, 71.35 | 31%, 85.37 | 23%, 90.78 | 24%, 70.41 |
| Text rule: RGB (`txt_rgb`) | 64%, 30.94 | 47%, 41.45 | 19%, 67.56 | 9%, 83.83 | 6%, 89.13 | 6%, 65.95 |
| Text rule: hex (`txt_hex`) | 42%, 54.35 | 28%, 62.56 | 7%, 86.73 | 3%, 96.95 | 0%, 103.91 | 6%, 66.49 |
| Text rule: HSL (`txt_hsl`) | 70%, 24.34 | 40%, 49.60 | 6%, 76.65 | 5%, 88.52 | 3%, 95.58 | 5%, 65.09 |
| Text rule: all four (`txt_all`) | 84%, 14.81 | 64%, 27.66 | 31%, 60.28 | 10%, 84.16 | 4%, 96.51 | 4%, 60.95 |
| Two-step text rule: name (`two_name`) | 69%, 39.02 | 54%, 50.13 | 25%, 65.34 | 11%, 77.53 | 4%, 83.05 | 10%, 67.90 |
| Two-step text rule: RGB (`two_rgb`) | 60%, 25.70 | 61%, 29.20 | 17%, 65.10 | 5%, 77.43 | 3%, 84.23 | 0%, 63.53 |
| Two-step text rule: hex (`two_hex`) | 43%, 47.56 | 34%, 53.97 | 7%, 70.91 | 1%, 84.29 | 0%, 97.78 | 1%, 68.07 |
| Two-step text rule: HSL (`two_hsl`) | 57%, 35.28 | 33%, 50.02 | 6%, 71.22 | 2%, 78.69 | 1%, 91.44 | 1%, 65.53 |
| Two-step text rule: all four (`two_all`) | 72%, 25.02 | 59%, 32.82 | 18%, 56.56 | 4%, 70.60 | 0%, 85.57 | 0%, 63.07 |
| Color name in place of the image (no rule) (`raw_text`) | 47%, 63.11 | 28%, 88.53 | 2%, 106.73 | 0%, 111.38 | 0%, 112.74 | 56%, 76.74 |
| Average seeing state of kept colors (`mean_tokens`) | 31%, 82.85 | 10%, 91.74 | 0%, 113.59 | 0%, 110.33 | 0%, 111.84 | 31%, 76.74 |
| Gray image, nothing written in (floor) (`none`) | 0%, 72.37 | 0%, 72.37 | 0%, 72.37 | 0%, 72.37 | 0%, 72.37 | 0%, 72.37 |

### Pass or fail under the rule fixed before the run

```text
== VERDICTS. A map passes a room only if it beats mean_tokens, nn_tokens, raw_text and its own shuffled control
   on word AND shade (95% interval above 0). Primary: room arc030, layer 0.

   layer 0         shade   arc030   arc090   arc150   arc210    grays
   phys_rbf         PASS     PASS     fail     fail     fail     fail
   phys_lin         fail     fail     fail     fail     fail     fail
   txt_name         fail     fail     fail     fail     fail     fail
   two_name         fail     fail     fail     fail     fail     fail
   txt_rgb          fail     fail     fail     fail     fail     fail
   two_rgb          fail     fail     fail     fail     fail     fail
   txt_hex          fail     fail     fail     fail     fail     fail
   two_hex          fail     fail     fail     fail     fail     fail
   txt_hsl          fail     fail     fail     fail     fail     fail
   two_hsl          fail     fail     fail     fail     fail     fail
   txt_all          fail     fail     fail     fail     fail     fail
   two_all          fail     fail     fail     fail     fail     fail

   layer 4         shade   arc030   arc090   arc150   arc210    grays
   phys_rbf         PASS     PASS     fail     fail     fail     fail
   phys_lin         fail     fail     fail     fail     fail     fail
   txt_name         fail     fail     fail     fail     fail     fail
   two_name         fail     fail     fail     fail     fail     fail
   txt_rgb          fail     fail     fail     fail     fail     fail
   two_rgb          fail     fail     fail     fail     fail     fail
   txt_hex          fail     fail     fail     fail     fail     fail
   two_hex          fail     fail     fail     fail     fail     fail
   txt_hsl          fail     fail     fail     fail     fail     fail
   two_hsl          fail     fail     fail     fail     fail     fail
   txt_all          fail     fail     fail     fail     fail     fail
   two_all          fail     fail     fail     fail     fail     fail

   layer 12        shade   arc030   arc090   arc150   arc210    grays
   phys_rbf         PASS     fail     fail     fail     fail     fail
   phys_lin         fail     fail     fail     fail     fail     fail
   txt_name         fail     fail     fail     fail     fail     fail
   two_name         fail     fail     fail     fail     fail     fail
   txt_rgb          fail     fail     fail     fail     fail     fail
   two_rgb          fail     fail     fail     fail     fail     fail
   txt_hex          fail     fail     fail     fail     fail     fail
   two_hex          fail     fail     fail     fail     fail     fail
   txt_hsl          fail     fail     fail     fail     fail     fail
   two_hsl          fail     fail     fail     fail     fail     fail
   txt_all          fail     fail     fail     fail     fail     fail
   two_all          fail     fail     fail     fail     fail     fail
```

### Agreement between color space, seeing states and text states

```text
== Do the spaces agree on which colours are close? Spearman over all 11175 colour pairs (1 = same ordering)
   colour space (CIELAB)    vs seeing states, layer 0           0.460
   colour space (CIELAB)    vs seeing states, layer 4           0.464
   colour space (CIELAB)    vs seeing states, layer 12          0.467
   book name  best text layer: vs colour space 0.316 (layer 24);  vs seeing states 0.320 (layer 24)
   book rgb   best text layer: vs colour space 0.308 (layer 16);  vs seeing states 0.248 (layer 8)
   book hex   best text layer: vs colour space 0.103 (layer 24);  vs seeing states 0.108 (layer 24)
   book hsl   best text layer: vs colour space 0.190 (layer 8);  vs seeing states 0.226 (layer 16)
   book all   best text layer: vs colour space 0.321 (layer 16);  vs seeing states 0.312 (layer 16)

layer 0: ceiling check, real_full same_word = 1.000  81s
  layer 0: room 'shade' done and saved  243s
```

### How precisely the text locates a color

```text
== Can the text model locate the colour from each book? Error in Delta E, layer 0 (mean_dE = guessing the average kept colour)
   room     book    located   shuffled   mean_dE
   arc030   all        28.6       81.2      68.6
   arc030   hex        51.7       83.3      68.6
   arc030   hsl        46.8       93.7      68.6
   arc030   name       47.5       90.7      68.6
   arc030   rgb        25.2       92.0      68.6
   arc090   all        44.4       90.2      78.6
   arc090   hex        61.9       89.3      78.6
   arc090   hsl        65.0       94.2      78.6
   arc090   name       59.4      100.0      78.6
   arc090   rgb        34.5       94.6      78.6
   arc150   all        66.6       91.6      89.4
   arc150   hex        79.1       98.3      89.4
   arc150   hsl        76.6       96.3      89.4
   arc150   name       71.3      110.4      89.4
   arc150   rgb        53.4      109.8      89.4
   arc210   all        82.3      103.8      97.8
   arc210   hex        93.6      107.2      97.8
   arc210   hsl        87.9      106.9      97.8
   arc210   name       78.3      114.0      97.8
   arc210   rgb        77.5      108.4      97.8
   grays    all        60.0       68.0      66.7
   grays    hex        65.7       68.1      66.7
   grays    hsl        63.1       71.2      66.7
   grays    name       64.2       83.3      66.7
   grays    rgb        60.6       67.3      66.7
   shade    all        23.6       77.0      62.4
   shade    hex        47.7       84.6      62.4
   shade    hsl        36.4       86.8      62.4
   shade    name       37.9       77.8      62.4
   shade    rgb        24.8       83.9      62.4
```

### Settings chosen on the kept colors

```text
== Map settings chosen on the kept colours, room arc030, layer 0 (count of folds)
   locate_all   L16_linear       lambda=1e-06  x12
   locate_hex   L16_linear       lambda=1e-06  x10
   locate_hex   L24_linear       lambda=1e-06  x2
   locate_hsl   L4_linear        lambda=1e-06  x12
   locate_name  L16_linear       lambda=1e-06  x12
   locate_rgb   L16_linear       lambda=1e-06  x6
   locate_rgb   L24_linear       lambda=1e-06  x5
   locate_rgb   L4_linear        lambda=1e-06  x1
   phys_lin     lab+rgb          lambda=0.01  x12
   phys_rbf     sigma_20         lambda=0.01  x1
   phys_rbf     sigma_20         lambda=0.1  x11
   txt_all      L16_linear       lambda=1e-06  x12
   txt_hex      L16_linear       lambda=1e-06  x12
   txt_hsl      L4_linear        lambda=1e-06  x12
   txt_name     L16_linear       lambda=1e-06  x12
   txt_rgb      L24_linear       lambda=1e-06  x11
   txt_rgb      L4_linear        lambda=1e-06  x1
```

### What the VLM says for the red band

```text
== What the model says for the red sector (room arc030, layer 0, first 6 tokens)
   red            real_image: red Question: What color | real_full: red Question: What color | phys_rbf: This is a dark, rich | two_name: It's a deep red | txt_name: It's a bright, vibrant | two_rgb: It's red Question: | txt_rgb: This is a dark brown | nn_tokens: Orange Question: What color | raw_text: It's a dark green | none: Grey Question: What
   salmon         real_image: It's a bright, bright | real_full: It's a bright, vibrant | phys_rbf: It's a bright, bright | two_name: brown This is a | txt_name: This is a dark green color | two_rgb: It's a deep, rich | txt_rgb: It's a bright, bright | nn_tokens: Orange Question: What color | raw_text: It's a light blue | none: Grey Question: What
   rose           real_image: It's a pink color | real_full: It's a pink color | phys_rbf: It's a deep, rich | two_name: It's purple Question: | txt_name: It's a deep red | two_rgb: It's pink Question: | txt_rgb: This is a deep, rich | nn_tokens: It's a deep red | raw_text: It's a dark green | none: Grey Question: What
   dark red       real_image: red Question: What color | real_full: red Question: What color | phys_rbf: red Question: What color | two_name: It's a deep red | txt_name: This is a dark red | two_rgb: brown Question: What | txt_rgb: Dark green Question: What | nn_tokens: brown This is a | raw_text: It's a dark green | none: Grey Question: What
   brick red      real_image: red Question: What color | real_full: red Question: What color | phys_rbf: red Question: What color | two_name: It's a deep, rich | txt_name: This is a light blue color | two_rgb: It's a dark red | txt_rgb: It's a dark red | nn_tokens: red Question: What color | raw_text: It's a dark green | none: Grey Question: What
   light red      real_image: red Question: What color | real_full: red Question: What color | phys_rbf: It's a bright, rich | two_name: pink Question: What color | txt_name: It's a bright, bright | two_rgb: It's a deep red | txt_rgb: It's a pink color | nn_tokens: Orange Question: What color | raw_text: It's a light blue | none: Grey Question: What
   crimson        real_image: red Question: What color | real_full: red Question: What color | phys_rbf: red Question: What color | two_name: It's a deep red | txt_name: This is a very dark red | two_rgb: maroon The color | txt_rgb: Dark red Question: What | nn_tokens: brown This is a | raw_text: It's a dark green | none: Grey Question: What
   brick          real_image: red The color red | real_full: red The color red | phys_rbf: red Question: What color | two_name: purple Question: What color | txt_name: Dark Blue Question: What | two_rgb: brown brown color | txt_rgb: It's a dark brown | nn_tokens: brown This is a | raw_text: It's a dark green | none: Grey Question: What
   coral          real_image: It's red Question: | real_full: red Question: What color | phys_rbf: This is a dark red | two_name: It's a deep red | txt_name: This is a dark red color | two_rgb: It's a deep red | txt_rgb: It's a dark orange | nn_tokens: Orange Question: What color | raw_text: This is a light blue color | none: Grey Question: What
   red orange     real_image: Orange Question: What color | real_full: Orange Question: What color | phys_rbf: Orange Question: What color | two_name: Orange Question: What color | txt_name: Orange Question: What color | two_rgb: Orange Question: What color | txt_rgb: Orange Question: What color | nn_tokens: Orange Question: What color | raw_text: This is a light blue color | none: Grey Question: What
   dusty rose     real_image: It's a pink color | real_full: It's a pink color | phys_rbf: It's a deep, rich | two_name: This is a color that is | txt_name: It's a deep, dark | two_rgb: It's a light pink | txt_rgb: It's a deep, rich | nn_tokens: It's a deep, rich | raw_text: It's a dark green | none: Grey Question: What
   pinkish red    real_image: red Question: What color | real_full: red Question: What color | phys_rbf: It's a bright, rich | two_name: It's a bright pink | txt_name: It's a bright red | two_rgb: It's a deep, rich | txt_rgb: It's purple Question: | nn_tokens: It's a deep red | raw_text: It's a dark green | none: Grey Question: What
   bright red     real_image: red Question: What color | real_full: red Question: What color | phys_rbf: This is a light blue color | two_name: It's pink Question: | txt_name: red Question: What color | two_rgb: Orange Question: What color | txt_rgb: It's a bright red | nn_tokens: Orange Question: What color | raw_text: It's a light blue | none: Grey Question: What

```

## Qwen2.5-VL-3B-Instruct with Qwen2.5-3B-Instruct

| Written into the VLM | random shades (15 at a time) | 30° band | 90° band | 150° band | 210° band | every hue (grays kept) |
|---|---|---|---|---|---|---|
| Real seeing state written in (ceiling) (`real_full`) | 99%, 0.02 | 99%, 0.02 | 99%, 0.02 | 99%, 0.02 | 99%, 0.02 | 99%, 0.02 |
| Predicted from color coordinates (structure rule) (`phys_rbf`) | 94%, 2.15 | 85%, 7.50 | 39%, 38.70 | 16%, 76.44 | 24%, 79.13 | 8%, 74.71 |
| Copy of the nearest kept color (`nn_tokens`) | 81%, 10.61 | 63%, 18.81 | 33%, 34.91 | 25%, 47.19 | 18%, 51.90 | 18%, 52.48 |
| Text rule: color name (`txt_name`) | 73%, 25.85 | 70%, 30.12 | 41%, 59.99 | 25%, 71.92 | 12%, 89.06 | 8%, 74.85 |
| Text rule: RGB (`txt_rgb`) | 79%, 9.76 | 69%, 18.06 | 32%, 44.11 | 6%, 68.14 | 3%, 81.78 | 11%, 65.27 |
| Text rule: hex (`txt_hex`) | 79%, 12.83 | 66%, 19.55 | 33%, 37.62 | 11%, 58.76 | 1%, 77.68 | 3%, 68.13 |
| Text rule: HSL (`txt_hsl`) | 74%, 15.79 | 44%, 27.77 | 9%, 65.50 | 4%, 85.73 | 1%, 104.66 | 4%, 67.75 |
| Text rule: all four (`txt_all`) | 75%, 14.71 | 61%, 21.94 | 31%, 50.75 | 6%, 75.15 | 1%, 89.70 | 8%, 68.41 |
| Two-step text rule: name (`two_name`) | 67%, 34.02 | 63%, 39.38 | 28%, 55.25 | 11%, 75.27 | 7%, 80.30 | 6%, 67.18 |
| Two-step text rule: RGB (`two_rgb`) | 77%, 16.73 | 73%, 20.41 | 38%, 44.28 | 11%, 69.09 | 1%, 78.43 | 3%, 63.13 |
| Two-step text rule: hex (`two_hex`) | 81%, 14.35 | 70%, 21.15 | 38%, 38.76 | 21%, 57.67 | 3%, 69.02 | 1%, 64.07 |
| Two-step text rule: HSL (`two_hsl`) | 64%, 28.91 | 49%, 39.16 | 18%, 62.80 | 2%, 76.01 | 1%, 95.21 | 4%, 66.29 |
| Two-step text rule: all four (`two_all`) | 86%, 12.00 | 81%, 18.19 | 47%, 37.26 | 13%, 60.87 | 1%, 79.45 | 2%, 63.53 |
| Color name in place of the image (no rule) (`raw_text`) | 65%, 44.07 | 63%, 47.69 | 54%, 68.29 | 49%, 86.02 | 37%, 101.94 | 64%, 77.55 |
| Average seeing state of kept colors (`mean_tokens`) | 17%, 117.62 | 17%, 111.09 | 4%, 118.13 | 0%, 114.49 | 0%, 114.58 | 0%, 78.93 |
| Gray image, nothing written in (floor) (`none`) | 1%, 64.83 | 1%, 64.83 | 1%, 64.83 | 1%, 64.83 | 1%, 64.83 | 1%, 64.83 |

### Pass or fail under the rule fixed before the run

```text
== VERDICTS. A map passes a room only if it beats mean_tokens, nn_tokens, raw_text and its own shuffled control
   on word AND shade (95% interval above 0). Primary: room arc030, layer 0.

   layer 0         shade   arc030   arc090   arc150   arc210    grays
   phys_rbf         PASS     PASS     fail     fail     fail     fail
   phys_lin         fail     fail     fail     fail     fail     fail
   txt_name         fail     fail     fail     fail     fail     fail
   two_name         fail     fail     fail     fail     fail     fail
   txt_rgb          fail     fail     fail     fail     fail     fail
   two_rgb          fail     fail     fail     fail     fail     fail
   txt_hex          fail     fail     fail     fail     fail     fail
   two_hex          fail     fail     fail     fail     fail     fail
   txt_hsl          fail     fail     fail     fail     fail     fail
   two_hsl          fail     fail     fail     fail     fail     fail
   txt_all          fail     fail     fail     fail     fail     fail
   two_all          fail     fail     fail     fail     fail     fail

   layer 4         shade   arc030   arc090   arc150   arc210    grays
   phys_rbf         PASS     PASS     fail     fail     fail     fail
   phys_lin         fail     fail     fail     fail     fail     fail
   txt_name         fail     fail     fail     fail     fail     fail
   two_name         fail     fail     fail     fail     fail     fail
   txt_rgb          fail     fail     fail     fail     fail     fail
   two_rgb          fail     fail     fail     fail     fail     fail
   txt_hex          fail     fail     fail     fail     fail     fail
   two_hex          fail     fail     fail     fail     fail     fail
   txt_hsl          fail     fail     fail     fail     fail     fail
   two_hsl          fail     fail     fail     fail     fail     fail
   txt_all          fail     fail     fail     fail     fail     fail
   two_all          fail     fail     fail     fail     fail     fail

   layer 12        shade   arc030   arc090   arc150   arc210    grays
   phys_rbf         PASS     fail     fail     fail     fail     fail
   phys_lin         fail     fail     fail     fail     fail     fail
   txt_name         fail     fail     fail     fail     fail     fail
   two_name         fail     fail     fail     fail     fail     fail
   txt_rgb          fail     fail     fail     fail     fail     fail
   two_rgb          fail     fail     fail     fail     fail     fail
   txt_hex          fail     fail     fail     fail     fail     fail
   two_hex          fail     fail     fail     fail     fail     fail
   txt_hsl          fail     fail     fail     fail     fail     fail
   two_hsl          fail     fail     fail     fail     fail     fail
   txt_all          fail     fail     fail     fail     fail     fail
   two_all          fail     fail     fail     fail     fail     fail
```

### Agreement between color space, seeing states and text states

```text
== Do the spaces agree on which colours are close? Spearman over all 11175 colour pairs (1 = same ordering)
   colour space (CIELAB)    vs seeing states, layer 0           0.719
   colour space (CIELAB)    vs seeing states, layer 4           0.720
   colour space (CIELAB)    vs seeing states, layer 12          0.728
   book name  best text layer: vs colour space 0.418 (layer 16);  vs seeing states 0.502 (layer 16)
   book rgb   best text layer: vs colour space 0.354 (layer 8);  vs seeing states 0.389 (layer 8)
   book hex   best text layer: vs colour space 0.525 (layer 24);  vs seeing states 0.549 (layer 24)
   book hsl   best text layer: vs colour space 0.164 (layer 24);  vs seeing states 0.220 (layer 24)
   book all   best text layer: vs colour space 0.460 (layer 24);  vs seeing states 0.536 (layer 24)

layer 0: ceiling check, real_full same_word = 0.993  162s
  layer 0: room 'shade' done and saved  468s
```

### How precisely the text locates a color

```text
== Can the text model locate the colour from each book? Error in Delta E, layer 0 (mean_dE = guessing the average kept colour)
   room     book    located   shuffled   mean_dE
   arc030   all        17.3       80.4      68.6
   arc030   hex        18.7       87.1      68.6
   arc030   hsl        37.9       94.5      68.6
   arc030   name       36.8       96.7      68.6
   arc030   rgb        20.5       88.0      68.6
   arc090   all        28.1       84.1      78.6
   arc090   hex        25.2       91.7      78.6
   arc090   hsl        58.6       96.6      78.6
   arc090   name       51.7      103.8      78.6
   arc090   rgb        34.2       92.3      78.6
   arc150   all        53.3       89.6      89.4
   arc150   hex        40.6       95.0      89.4
   arc150   hsl        71.4       99.8      89.4
   arc150   name       69.0      109.0      89.4
   arc150   rgb        53.0      115.2      89.4
   arc210   all        75.5      101.1      97.8
   arc210   hex        59.4      106.7      97.8
   arc210   hsl        90.2      120.8      97.8
   arc210   name       77.5      108.2      97.8
   arc210   rgb        72.2      122.6      97.8
   grays    all        61.3       67.5      66.7
   grays    hex        63.1       69.5      66.7
   grays    hsl        61.9       77.7      66.7
   grays    name       65.7       82.6      66.7
   grays    rgb        60.5       76.2      66.7
   shade    all        15.2       76.1      62.4
   shade    hex        16.6       83.3      62.4
   shade    hsl        31.4       90.0      62.4
   shade    name       32.3       83.1      62.4
   shade    rgb        16.9       82.6      62.4
```

### Settings chosen on the kept colors

```text
== Map settings chosen on the kept colours, room arc030, layer 0 (count of folds)
   locate_all   L24_linear       lambda=1e-06  x12
   locate_hex   L24_linear       lambda=1e-06  x12
   locate_hsl   L24_linear       lambda=1e-06  x11
   locate_hsl   L8_linear        lambda=1e-06  x1
   locate_name  L16_linear       lambda=1e-06  x12
   locate_rgb   L24_linear       lambda=1e-06  x12
   phys_lin     lab+rgb          lambda=0.01  x12
   phys_rbf     sigma_20         lambda=0.001  x9
   phys_rbf     sigma_20         lambda=0.01  x1
   phys_rbf     sigma_40         lambda=0.001  x2
   txt_all      L8_linear        lambda=1e-06  x12
   txt_hex      L24_linear       lambda=1e-06  x12
   txt_hsl      L24_linear       lambda=1e-06  x6
   txt_hsl      L8_linear        lambda=1e-06  x6
   txt_name     L16_linear       lambda=1e-06  x11
   txt_name     L8_linear        lambda=1e-06  x1
   txt_rgb      L24_linear       lambda=1e-06  x12
```

### What the VLM says for the red band

```text
== What the model says for the red sector (room arc030, layer 0, first 6 tokens)
   red            real_image: Red | real_full: Red | phys_rbf: Orange | two_name: Red | txt_name: Red | two_rgb: Purple | txt_rgb: Red | nn_tokens: Orange | raw_text: Red | none: Gray
   salmon         real_image: Red | real_full: Red | phys_rbf: Red | two_name: Red | txt_name: Yellow | two_rgb: Orange | txt_rgb: Red | nn_tokens: Orange | raw_text: Purple | none: Gray
   rose           real_image: Red | real_full: Red | phys_rbf: Pink | two_name: Pink | txt_name: Pink | two_rgb: Red | txt_rgb: Red | nn_tokens: Pink | raw_text: Purple | none: Gray
   dark red       real_image: Red | real_full: Red | phys_rbf: Red | two_name: Red | txt_name: Red | two_rgb: Purple | txt_rgb: Red | nn_tokens: Red | raw_text: Red | none: Gray
   brick red      real_image: Red | real_full: Red | phys_rbf: Orange | two_name: Red | txt_name: Red | two_rgb: Orange | txt_rgb: Red | nn_tokens: Orange | raw_text: Red | none: Gray
   light red      real_image: Red | real_full: Red | phys_rbf: Red | two_name: Red | txt_name: Red | two_rgb: Red | txt_rgb: Pink | nn_tokens: Orange | raw_text: Red | none: Gray
   crimson        real_image: Red | real_full: Red | phys_rbf: Red | two_name: Purple | txt_name: Red | two_rgb: Orange | txt_rgb: Red | nn_tokens: Red | raw_text: Red | none: Gray
   brick          real_image: Red | real_full: Red | phys_rbf: Red | two_name: Brown | txt_name: Blue | two_rgb: Red | txt_rgb: Red | nn_tokens: Red | raw_text: Red | none: Gray
   coral          real_image: Red | real_full: Red | phys_rbf: Red | two_name: Yellow | txt_name: Yellow | two_rgb: Red | txt_rgb: Orange | nn_tokens: Orange | raw_text: Purple | none: Gray
   red orange     real_image: Orange | real_full: Orange | phys_rbf: Orange | two_name: Purple | txt_name: Orange | two_rgb: Orange | txt_rgb: Orange | nn_tokens: Orange | raw_text: Orange | none: Gray
   dusty rose     real_image: Red | real_full: Red | phys_rbf: Red | two_name: Pink | txt_name: Purple | two_rgb: Brown | txt_rgb: Purple | nn_tokens: Pink | raw_text: Purple | none: Gray
   pinkish red    real_image: Red | real_full: Red | phys_rbf: Purple | two_name: Red | txt_name: Red | two_rgb: Purple | txt_rgb: Purple | nn_tokens: Pink | raw_text: Red | none: Gray
   bright red     real_image: Red | real_full: Red | phys_rbf: Purple | two_name: Purple | txt_name: Red | two_rgb: Orange | txt_rgb: Red | nn_tokens: Orange | raw_text: Red | none: Gray

```
