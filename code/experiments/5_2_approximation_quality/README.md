# 5.2 Quality of the monomial approximation

- 5.2.1 asymmetric: DONE. `strategies/07_list_based_prediction_and_repair/representation_noise_comparison.ipynb`, data `runs/representation_noise_comparison.csv` (current convention).
- 5.2.2 symmetric: DONE. `representation_noise_comparison_symmetric.ipynb`, data `runs/representation_noise_comparison_symmetric.csv`.
- 5.2.3 Z-channels: READY.
  - `sage -python run_z_channel_sweep.py --smoke` (8 instances at n = 16, both directions, every q; fails loudly on NaN).
  - `sage -python run_z_channel_sweep.py [--shard i/N]`: n in {16, 32, 64, 124, 256}, q in {5, 11, 31, 127}, alpha = 0 with beta in BETAS = {0.01, 0.05, 0.1, 0.15, 0.2} and beta = 0 with alpha in ALPHAS = {0.001, 0.005, 0.01, 0.015, 0.02} (the two edges of the 5.2 asymmetric grid; alpha stays the small probability), 5 seeds, both representations. Same `run_one_instance` as the 5.2 notebook, so the rows are comparable with the asymmetric CSV.
  - `python3 plot_z_channel.py`: figures `z_row_accuracy_vs_p` (each direction against the 5.2 asymmetric curve with the same dominant probability: alpha = 0.001 for the alpha = 0 direction, beta = 0.01 for the beta = 0 direction), `z_row_accuracy_n_q`, `z_list_components` and table `z_summary`.
