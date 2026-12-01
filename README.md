# What does a protein language model learn about epistasis?

We study how pretraining and model size affect what ESM-2 represents about epistasis (interactions between mutations), following ORBIT (Rahimimovassagh et al., 2026, arXiv:2608.24953) on the GB1 four-site fitness landscape. Authors: Arya Bhanushali and Aryan Thakkar. See [proposal.md](proposal.md).

Research questions:

1. Is pretrained ESM-2 150M more interaction-accessible than a randomly initialized one with the same architecture?
2. Does accessibility of higher-order epistasis grow with size (8M, 35M, 150M)?
3. At which layers does accessibility appear for each interaction order (1 to 4)?

## Method

- Data: 149,361 measured GB1 variants at positions 39, 40, 41, 54 (wild type VDGV; Wu et al., 2016).
- Cube: choose one alternative amino acid per position. The 16 variants using the wild-type or the chosen residue at each position form a cube. 109,235 cubes are complete.
- WHT: turns a cube's 16 values into 16 coefficients, one per subset of positions. Order 0 is the constant, order 1 single effects, orders 2 to 4 are epistasis. The same transform applied to a model's 16 hidden vectors gives representation coefficients.
- Accessibility: for each layer and order, a ridge probe predicts the measured fitness coefficients from the representation coefficients. Accessibility is its R squared on held-out cubes (negative means worse than the mean).
- Models: `facebook/esm2_t6_8M_UR50D`, `t12_35M_UR50D`, `t30_150M_UR50D` (pretrained) plus randomly initialized 8M and 150M models of the same respective architectures. All are adapted with LoRA and a linear head on the official FLIP split, and hidden states are cached before and after adaptation.

Worked example (real cube, alternatives I, Y, C, A). Bit i of the vertex number says whether position i (39, 40, 41, 54) is mutated.

| v | variant | fitness | v | variant | fitness |
|---|---|---|---|---|---|
| 0 | VDGV (wild type) | 1.000 | 8 | VDGA | 1.373 |
| 1 | IDGV | 1.446 | 9 | IDGA | 1.512 |
| 2 | VYGV | 3.891 | 10 | VYGA | 2.406 |
| 3 | IYGV | 4.388 | 11 | IYGA | 2.435 |
| 4 | VDCV | 0.061 | 12 | VDCA | 3.687 |
| 5 | IDCV | 0.111 | 13 | IDCA | 4.130 |
| 6 | VYCV | 0.143 | 14 | VYCA | 5.360 |
| 7 | IYCV | 0.189 | 15 | IYCA | 5.073 |

The coefficient for a subset S is (1/16) times the sum over vertices of f(v) times the product of x_i for i in S, with x_i = -1 for wild type and +1 for mutant. Here the constant is 2.325, order 1 is 0.085 / 0.660 / 0.019 / 0.922 (positions 39 / 40 / 41 / 54), the largest order 2 term is positions 41+54 at 1.297 (G41C alone gives 0.061, V54A alone 1.373, together 3.687), the largest order 3 term is 40+41+54 at 0.396, and order 4 is -0.035.

## Pipeline and files

```
data/prepare_data.py -> data/build_cubes.py -> methods/additive_baseline.py (check against ORBIT)
                                  |            methods/test_methods.py (run before model work)
                                  v
models/train.py -> models/extract_activations.py (pre / post) -> analysis/accessibility.py -> analysis/visualize.py
```

| Path | Purpose |
|---|---|
| `methods/gb1.py` | Constants, paths, indexing helpers |
| `methods/wht.py` | WHT, grouping by order, Walsh energy, pooled R squared |
| `methods/additive_baseline.py` | Additive ridge baseline and ORBIT verification |
| `methods/test_methods.py` | 24 pytest tests |
| `data/prepare_data.py` | Download and validate FLIP GB1 data and split |
| `data/build_cubes.py` | All complete cubes, probe split, shared-variant counts |
| `models/train.py` | LoRA (or `--full-finetune`) plus regression head, resumable |
| `models/extract_activations.py` | Cache per-layer representations of each unique variant, resumable |
| `analysis/accessibility.py` | Ridge probes and accessibility CSVs |
| `analysis/visualize.py` | Figures and summary table |

Weights go in `checkpoints/` and activations in `data/processed/activations/` (neither is tracked by git). Small CSV/JSON results and figures go in `results/`.

## Setup

The pipeline was tested with native Python 3.11 and the completed 150M Mac run used native Python 3.12. On Apple Silicon use a native arm64 Python (`uv python install 3.11`); an x86_64 Python under Rosetta cannot install the pinned torch.

```bash
git clone https://github.com/aryabhanushali/esm2-epistasis.git && cd esm2-epistasis
python3.11 -m venv .venv && source .venv/bin/activate    # or: uv venv --python 3.11 .venv
pip install -r requirements.txt
```

On a CUDA server, if the default torch wheel does not match the driver, install torch first from pytorch.org (for example `--index-url https://download.pytorch.org/whl/cu121`), then the rest. The device is chosen automatically (CUDA, MPS, CPU) and bfloat16 is used on CUDA only. Run everything from the repository root.

## Running

Data and checks (CPU, minutes). Do this first.

```bash
python -m data.prepare_data
python -m data.build_cubes
python -m pytest methods/test_methods.py -q
python -m methods.additive_baseline
```

One condition (sizes `8M|35M|150M`, init `pretrained|random`):

```bash
python -m models.train --size 150M --init random --seed 42          # --resume continues a run
python -m models.extract_activations --size 150M --init random --stage pre  --seed 42
python -m models.extract_activations --size 150M --init random --stage post --seed 42
python -m analysis.accessibility --size 150M --init random --stage pre  --seed 42
python -m analysis.accessibility --size 150M --init random --stage post --seed 42
```

For pretrained models, `pre` is the unmodified Hugging Face model. For the random model, `pre` uses the initial weights saved before training.

Full benchmark: five model conditions at seeds 42, 43, and 44. The pretrained before-LoRA representation is shared across seeds; random initializations are seed-specific. Run the loop in Bash.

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
python -m analysis.visualize          # add --stage pre for representations before adaptation
```

Optional: `--pooling mean` (extract, accessibility, visualize), `--protocol random` (accessibility, leaky sensitivity check), `--full-finetune --tag _fullft` (train and extract). Smoke test: `python -m models.train --size 8M --init pretrained --max-samples 64 --epochs 2 --tag _smoke`. Runs tagged `_smoke` are ignored by `visualize` unless `--include-smoke` is given.

## Data and protocol

- All 149,361 variants validated: no missing values or duplicates, wild type fitness 1.0, fitness 0 to 8.76 used without transformation.
- FLIP's `sequence` column is a 265-residue construct. We give ESM-2 only its first 56 residues (the GB1 domain), which is about 5 times cheaper; positions 39/40/41/54 are 1-indexed and the ESM token index of residue p is p (CLS is index 0). Both are tested.
- The official `two_vs_rest` split covers only 8,733 filtered variants: 381 train, 43 validation (FLIP's own flag, kept), 8,309 test. The validation set is used only to pick the best epoch.
- Probe split (ORBIT's amino-acid-identity-strict split, from the official code `maryam-rahimi/ORBIT-GB1`): per position, the 19 alternatives are shuffled with `default_rng(42)` and split 10/4/5. A cube is train, validation or test only if all four alternatives fall in the same group. Our counts match ORBIT: 7,352 / 245 / 613 cubes, 101,025 dropped. The splits share only the wild-type variant. About 11% of probe-test variants are FLIP test variants and 4% are FLIP train or validation variants.
- Probe: one ridge per (layer, order), pooled over cubes and over the subsets of that order; alpha grid 1e-6 to 1e3 chosen on probe-validation cubes; standardization and feature filtering use training data only; refit on train plus validation; pooled R squared on test cubes. Solved in closed form (a test checks it against sklearn).
- Representation: hidden states at the four mutated positions, concatenated (the head's input, as in ORBIT-FMIB). Mean pooling is optional. Layer 0 is the embeddings; ESM-2's final LayerNorm is applied to the last layer only. Models are compared by relative depth and absolute layer.
- The random-cube split (same 8,210 cubes, random assignment) shares many variants between probe train and test (81% in our 8M smoke run, where it gave accessibility of 0.7 to 0.95 against mostly negative values for the strict split). It is only a sensitivity check.

## Verification against ORBIT's additive baseline

Ridge on one-hot residues, alpha chosen on the 43 validation variants (alpha = 1). Paper values were copied from the arXiv HTML (Tables 1 and 3); please check them against the PDF.

| Quantity | Ours | Paper |
|---|---|---|
| Order 2, 3, 4 recovery (613 probe-test cubes) | -0.0012, -0.0147, -0.0218 | -0.0012, -0.0147, -0.0218 |
| Order 1 recovery | 0.309 | 0.4126 |
| FLIP test Spearman, R squared, RMSE | 0.594, -0.130, 1.308 | 0.5617, 0.1084, 1.1619 |
| Largest order 2 to 4 coefficient of the predictions | 3e-16 | should be 0 |

The match for orders 2 to 4 supports our cube, split and WHT conventions. The paper does not give its alpha or training set. As a diagnostic after the fact (it uses test metrics, so we do not use it), alpha near 3 fit on all 424 training variants gives R squared 0.100, Spearman 0.564 and order 1 recovery 0.409.

## Limitations

- LoRA on a frozen random backbone is not training a random network end to end: only rank-8 updates on attention query/key/value and the head change. A weak result for the random model may reflect this. `--full-finetune` is an optional control. Initial random weights are saved so before/after comparisons share the same start, and matched runs share LoRA/head initialization, data order and hyperparameters.
- Hyperparameters are untuned (lr 1e-3, 30 epochs, batch 16, LoRA r=8, alpha=16) because 43 validation variants are too few. The test set is evaluated once at the end.
- The official split trains only on the 424 FLIP-filtered variants with at most 2 mutations, not all of them.
- ORBIT studied small MLPs, so there are no published ESM-2 ORBIT numbers to compare with. ORBIT-FMIB (arXiv:2610.00672) reports its ESM-2 conclusions were unstable under replication, so effects may be small; we plan to report all seeds and keep unfavorable results.
- ESM-2 may have seen GB1 homologs in pretraining.

## Compute

Measured on a Mac (MPS): 8M extraction of 13,150 variants 25 s; 8M accessibility for 7 layers 58 s; 150M has 149,309,402 parameters with 924,161 trainable (same for pretrained and random). Estimated: fp16 activations about 0.23 / 0.66 / 2.1 GB per condition for 8M / 35M / 150M, about 20 GB for the full plan; accessibility for 150M needs roughly 6 to 8 GB of RAM and tens of minutes per condition.

## Results

The strict, site-pooled experiment is complete for all five conditions. The table shows **mean final-layer probe R² after LoRA** across seeds 42, 43, and 44. Fitness Spearman measures a separate task: ranking fitness on the FLIP test set. Neither metric is computed from the optional random-cube split.

| Condition | Single-site | Pairwise | Three-way | Four-way | FLIP test Spearman |
|---|---:|---:|---:|---:|---:|
| 8M pretrained | 0.685 | 0.492 | 0.002 | -0.633 | 0.697 |
| 8M random | -0.494 | 0.034 | -0.012 | -0.589 | 0.592 |
| 35M pretrained | 0.631 | 0.513 | 0.020 | -0.340 | 0.693 |
| 150M pretrained | 0.567 | 0.492 | -0.016 | -0.951 | 0.705 |
| 150M random | -0.072 | 0.046 | -0.647 | -5.489 | 0.531 |

- **Matched 150M comparison.** At the same final layer, pairwise probe R² was 0.492 pretrained versus 0.046 random. The best layer by three-seed mean on the held-out set was layer 30 (0.492) for pretrained and layer 15 (0.1675) for random. Those maxima are descriptive, not independently validated layer selections. The pretrained model also predicted fitness better (mean FLIP test R² 0.219 vs. -0.122); the probe gap is not isolated from differences in task fit or the effects of using LoRA on frozen random weights.
- **Capacity.** Final-layer pairwise signal was similar across pretrained sizes (0.492 / 0.513 / 0.492 for 8M / 35M / 150M). There is no monotonic improvement for three- or four-way interactions. A negative probe R² means these linear probes did worse than predicting the mean, not that the representation contains no information.
- **Before versus after.** Pretrained 150M pairwise R² at the final layer rose from 0.045 before LoRA to 0.492 after LoRA. The pretrained pre curve is a shared measurement, not three independent replicates. Post curves show means and one standard deviation across the three seeds.
- **Split sensitivity.** The random-cube check uses only matching post-LoRA runs for 8M pretrained, 8M random, and 35M pretrained (no 150M random-cube experiment). About 81% of test-cube variants also appeared in probe-training cubes under the random split. Its much higher scores are not evidence of generalization.
- **Run provenance.** Both 150M models were adapted on Apple Silicon (MPS). Pretrained seed 42 resumed from the saved epoch-7 checkpoint; model, optimizer, and data order were preserved, but exact replay of runtime random-number state was not established. No 35M random model was run.

### Figure guide

1. [Additive baseline check](results/figures/fig1_additive_verification.pdf)
2. [Matched 150M pretrained vs. random](results/figures/fig2_pretrained_vs_random.pdf)
3. [Pretrained capacity comparison](results/figures/fig3_capacity.pdf)
4. [Layerwise accessibility by interaction order](results/figures/fig4_layerwise_by_order.pdf)
5. [Accessibility heatmaps](results/figures/fig5_heatmaps.pdf)
6. [Fitness prediction vs. accessibility](results/figures/fig6_prediction_vs_accessibility.pdf)
7. [Before vs. after LoRA](results/figures/fig7_before_after.pdf)
8. [Matched probe-split sensitivity](results/figures/fig8_protocol_sensitivity.pdf)

See the [summary CSV](results/metrics/summary_table.csv) and [per-seed metrics](results/metrics/). Figures with separate panels use different y-axis ranges where needed; read the ticks when comparing panels. Run `python -m analysis.visualize` to regenerate the figures and summary from the checked-in metrics without rerunning training.

## References

1. Rahimimovassagh, Garibay, Yousefi (2026). Beyond tokens. arXiv:2608.24953. Code: github.com/maryam-rahimi/ORBIT-GB1.
2. Wu et al. (2016). eLife 5:e16965.
3. Dallago et al. (2021). FLIP. NeurIPS Datasets and Benchmarks. github.com/J-SNACKKB/FLIP.
4. Simon, Zou (2024). InterPLM. arXiv:2412.12101.
5. Ahlmann-Eltze, Huber, Anders (2025). Nature Methods 22(8):1657-1661.
6. Wittmann, Yue, Arnold (2021). Cell Systems 12(11):1026-1045.
7. ORBIT-FMIB, arXiv:2610.00672.
