# 5.1 Experimental setup

`sage -python make_setup_table.py` writes `figures/gv_weight_table.tex` (d_GV and w = round(1.1 d_GV) for n in {16, 32, 64, 124, 252, 256} and q in {5, 11, 31, 127}) and `figures/environment.txt` (processor, memory, OS, Python and Sage versions). Run it on the machine that runs the experiments.

Note: d_GV is computed as in the code (largest d with sum_{i=0}^{d-2} C(n-1, i)(q-1)^i < q^(n-k)), which gives 94 at LESS-I. Check that Definition (GV bound) in the thesis uses the same form; the other common form (smallest d with Vol_q(n, d) >= q^(n-k)) gives 93.

Remaining text TODOs: final grids and N_inst (see the presets in the run scripts), time limits (60/120/300/600/600 s for n = 16/32/64/124/252 in 5.6, 1800 s in 5.7), dispersion measure (the analysis tables report medians and IQR).
