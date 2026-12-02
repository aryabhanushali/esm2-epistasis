# What does a protein language model learn about epistasis?

Arya Bhanushali and Aryan Thakkar. See [proposal.md](proposal.md).

Epistasis means that mutations interact: the effect of two together is not just the sum of each alone. We test how easily these interactions can be read from ESM-2's internal representations, using the GB1 dataset and the method from ORBIT (Rahimimovassagh et al., 2026).

Our questions:

1. Does pretrained ESM-2 150M do better than a randomly initialized copy?
2. Do larger models (8M, 35M, 150M) do better on higher-order interactions?
3. In which layers does this information show up?

## How it works

- **Data:** 149,361 GB1 variants with mutations at positions 39, 40, 41 and 54 (Wu et al., 2016). The original sequence has VDGV at these positions.
- **Cubes:** pick one new amino acid for each position. Using either the original or the new one at each position gives 16 variants, called a cube. There are 109,235 complete cubes.
- **Walsh-Hadamard transform:** splits the 16 values of a cube into an average, single effects (order 1) and interactions between 2, 3 and 4 positions (orders 2 to 4).
- **Accessibility:** we apply the same transform to the model's hidden vectors, then fit a ridge regression to predict the measured values from them. The score is R² on cubes it has not seen. Below zero means worse than guessing the average.
- **Models:** pretrained ESM-2 8M, 35M and 150M, and random versions of 8M and 150M. Each is fine-tuned with LoRA on the FLIP two_vs_rest split, with seeds 42, 43 and 44.

For example, in one cube the original has fitness 1.00, the G41C mutation alone gives 0.06, V54A alone gives 1.37, and both together give 3.69. That is far from what the single mutations would suggest.

## Results

Last layer, after fine-tuning, average of three seeds:

| Model | Order 1 | Order 2 | Order 3 | Order 4 | Fitness Spearman |
|---|---:|---:|---:|---:|---:|
| 8M pretrained | 0.685 | 0.492 | 0.002 | -0.633 | 0.697 |
| 8M random | -0.494 | 0.034 | -0.012 | -0.589 | 0.592 |
| 35M pretrained | 0.631 | 0.513 | 0.020 | -0.340 | 0.693 |
| 150M pretrained | 0.567 | 0.492 | -0.016 | -0.951 | 0.705 |
| 150M random | -0.072 | 0.046 | -0.647 | -5.489 | 0.531 |

- Pretrained models did much better than random ones on orders 1 and 2. They also predicted fitness better, so we can't say how much of the gap comes from pretraining itself.
- Making the model bigger did not clearly help.
- We could not recover orders 3 and 4.
- In pretrained 150M, order 2 rose from 0.045 before fine-tuning to 0.492 after.
- In random 150M, the best layer for order 2 was layer 15 (0.168), not the last one. We picked this after seeing test scores.

We also tried splitting cubes at random (8M pretrained, 8M random and 35M pretrained only). Order 2 jumped to 0.90 to 0.95 and order 4 to 0.78 to 0.86. About 81% of the test variants were also in training, so these high scores don't mean much.

Figures are in [results/figures](results/figures) and numbers in [results/metrics](results/metrics).

## Limitations

- LoRA keeps most weights frozen. This is a disadvantage for the random models.
- The ridge strength was searched from 1e-6 to 1e3, and after fine-tuning the largest value was almost always picked. We did not try larger values, so be careful reading the scores, especially negative ones.
- One protein, three seeds, one probe split and no significance tests.
- Training settings were not tuned. FLIP gives only 381 training and 43 validation variants.
- There is no random 35M model.
- ESM-2 may have seen proteins related to GB1 during pretraining.

## Checking against ORBIT

We compared a simple additive model with the numbers in the ORBIT paper.

| Quantity | Ours | Paper |
|---|---|---|
| Order 2, 3, 4 recovery | -0.0012, -0.0147, -0.0218 | -0.0012, -0.0147, -0.0218 |
| Order 1 recovery | 0.309 | 0.4126 |
| FLIP test Spearman, R², RMSE | 0.594, -0.130, 1.308 | 0.5617, 0.1084, 1.1619 |

Orders 2 to 4 match. Order 1 and the test scores don't. The paper doesn't give its ridge strength or training set, which may be why. The paper's numbers were copied from the web version, so check them against the PDF.

## Setup

You need Python 3.11 (the 150M runs used 3.12). On Apple Silicon use an arm64 Python.

```bash
git clone https://github.com/aryabhanushali/esm2-epistasis.git && cd esm2-epistasis
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On a GPU server you may need to install torch from pytorch.org first. Run all commands from the main folder.

## Running

Prepare the data and run the checks:

```bash
python -m data.prepare_data
python -m data.build_cubes
python -m pytest methods/test_methods.py -q
python -m methods.additive_baseline
```

Run all the experiments:

```bash
for cfg in "8M pretrained" "8M random" "35M pretrained" "150M pretrained" "150M random"; do
  set -- $cfg
  for seed in 42 43 44; do
    python -m models.train --size $1 --init $2 --seed $seed
    for stage in pre post; do
      if [ "$2/$stage" = pretrained/pre ] && [ "$seed" != 42 ]; then continue; fi
      python -m models.extract_activations --size $1 --init $2 --stage $stage --seed $seed
      python -m analysis.accessibility     --size $1 --init $2 --stage $stage --seed $seed
    done
  done
done
python -m analysis.visualize
```

`pre` means before fine-tuning and `post` means after. Training can be continued with `--resume`. Add `--protocol random` to `analysis.accessibility` for the random split.

All our runs were on a Mac. One of them (150M pretrained, seed 42) was resumed partway through, so it may not repeat exactly.

## Files

| File | What it does |
|---|---|
| `data/prepare_data.py` | Downloads and checks the data |
| `data/build_cubes.py` | Builds the cubes and the probe split |
| `methods/gb1.py` | Shared settings for GB1 |
| `methods/wht.py` | Walsh-Hadamard transform |
| `methods/additive_baseline.py` | The additive model check |
| `methods/test_methods.py` | Tests |
| `models/train.py` | Fine-tunes ESM-2 |
| `models/extract_activations.py` | Saves the hidden vectors |
| `analysis/accessibility.py` | Computes accessibility |
| `analysis/visualize.py` | Makes figures and the summary table |

The probe split follows ORBIT: at each position the 19 possible new amino acids are divided into 10 for training, 4 for validation and 5 for testing. This gives 7,352, 245 and 613 cubes. The three groups share no mutated variants.

Model weights and saved hidden vectors are large and are not stored in git.

## References

1. Lin et al. (2023). Science 379(6637):1123-1130.
2. Rahimimovassagh, Garibay, Yousefi (2026). Beyond tokens. arXiv:2608.24953. Code: github.com/maryam-rahimi/ORBIT-GB1
3. Simon, Zou (2025). InterPLM. Nature Methods 22:2107-2117.
4. Ahlmann-Eltze, Huber, Anders (2025). Nature Methods 22(8):1657-1661.
5. Wu et al. (2016). eLife 5:e16965.
6. Dallago et al. (2021). FLIP. NeurIPS Datasets and Benchmarks.
7. Hu et al. (2022). LoRA. ICLR.
