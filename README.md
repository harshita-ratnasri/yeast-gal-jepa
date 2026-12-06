# Can a JEPA Predict Genetic Rescue in Yeast?

I wanted to see whether a JEPA could predict the outcome of an experiment that distinguishes two explanations for how a yeast pathway works. I used Codex to build and run a benchmark on public data. The trainable JEPA predicted the held-out rescue and improved on the frozen encoder. A direct model also predicted the rescue and scored slightly better on the primary test.

## The biological question

Budding yeast turns on a set of genes when it needs to use the sugar galactose. Gal4 turns those genes on, Gal80 holds Gal4 back, and Gal3 senses galactose. The experiment asks what role Gal3 plays in turning on the switch. [New and Lehner, 2019](https://doi.org/10.1038/s41467-019-11523-z)

- **Gal3 works by relieving Gal80 repression.** If this explains the response, removing Gal80 should restore activity even when Gal3 is missing.
- **Gal3 supplies a separate, essential activation step.** If this explains the response, removing Gal80 should leave the switch mostly off when Gal3 is missing.

The two explanations give different predictions for the same double deletion, `GAL3Δ + GAL80Δ`. The Δ symbol means a gene was deleted. **Genetic rescue** here means that deleting a second gene restores activity lost after deleting the first. Two other double deletions each remove Gal4 and serve as controls. The switch should remain mostly off without its activator.

## What the model gets to see

The published experiment measured a fluorescent reporter for GAL pathway activity in cells grown in glucose and after 12 hours in galactose. Each profile contains 12 numbers across the two conditions. For each condition, one number is the percentage of cells with the reporter on, and five numbers summarize the distribution of fluorescence across cells. [Published source tables](https://github.com/lehner-lab/HarmoniousCombinations/tree/master/SupplementaryDataTables)

The model sees the **measured profiles of the corresponding single mutants** and which genes are changed. For the rescue prediction, it sees the `GAL3Δ` and `GAL80Δ` profiles, plus the wild-type reference for the unchanged `GAL4` slot. It predicts the profile of the double mutant. The measured double-mutant profile is used for scoring.

Measurements from replicate samples are averaged by genotype before splitting. Every double mutant carrying the exact `GAL3Δ` or `GAL80Δ` deletion is excluded from fitting. The remaining eligible pairs give 3,989 training genotypes and 998 ordinary test genotypes. The three mechanism genotypes are scored separately. A deletion panel from the same paper provides a second measurement of each mechanism outcome.

## From frozen PCA to a trainable JEPA

A **joint-embedding predictive architecture (JEPA)** learns to predict a compact representation, or *embedding*, of a target. Here the target is the measured profile of a yeast double mutant. Both JEPA versions predict a four-number embedding that can be decoded into a profile.

```mermaid
flowchart LR
    S["Single-mutant profiles"] --> E["Encode the profiles"]
    E --> P["Predict the double-mutant embedding"]
    A["Which genes changed"] --> P
    P --> D["Decode the predicted reporter profile"]
    Y["Measured double-mutant profile"] --> T["Encode the training target"]
    T -.->|Training signal| P
```

| Model | How the embedding is made | What the predictor learns to match |
| --- | --- | --- |
| **Frozen PCA JEPA** | Principal component analysis (PCA) finds four directions that capture most of the variation in the training profiles. Those directions are fixed before the predictor trains. | The PCA embedding of the measured double mutant. |
| **Trainable JEPA** | A small neural encoder learns a four-number representation during training. A target encoder follows a moving average of its weights. | The target encoder's embedding of the measured double mutant. |

The trainable JEPA also learns to reconstruct measured training profiles from their embeddings. A variance penalty encourages the encoder to keep different profiles distinct. At prediction time, the decoder converts the predicted embedding into measurements, including the fraction of cells with the reporter on.

The **matched direct model** uses the same encoder, predictor and decoder as the trainable JEPA. Its loss measures error directly on the predicted profile. The two models share initial weights, batches, and validation splits for each of three seeds. The benchmark also includes the **original direct MLP**, a small neural network that predicts measurements from frozen PCA inputs, and an **additive baseline** that sums the two single-mutant changes from wild type.

## What happened

**The trainable JEPA recovered the rescue.** On galactose, 18.3% of cells had the reporter on after deleting `GAL3` alone. Deleting `GAL80` as well raised this to 96.9%, close to the 98.5% observed after deleting `GAL80` alone. Both JEPA versions and both direct models predicted the high-activity outcome and kept the two Gal4 controls mostly off.

| Held-out genotype | Measured ON in galactose | Frozen PCA JEPA | Trainable JEPA | Matched direct |
| --- | ---: | ---: | ---: | ---: |
| `GAL3Δ + GAL80Δ` | 96.9% | 100.0% | 99.4% | 98.7% |
| `GAL3Δ + GAL4Δ` | 11.6% | 8.6% | 6.2% | 5.9% |
| `GAL80Δ + GAL4Δ` | 6.5% | 14.3% | 11.9% | 12.2% |

The primary score is **mean absolute error (MAE)** for the three mechanism genotypes in galactose. For example, predicting that 99.4% of cells are on when 96.9% are measured gives an error of 2.5 percentage points. The combined score averages absolute errors for all three genotypes across both conditions.

| Model | Mechanism galactose MAE | Mechanism glucose MAE | Mechanism combined MAE | Ordinary galactose MAE |
| --- | ---: | ---: | ---: | ---: |
| Frozen PCA JEPA | 4.59 | 5.46 | 5.02 | 3.56 |
| Trainable JEPA | 4.39 | **3.88** | **4.14** | 2.51 |
| Matched direct | 4.34 | 4.43 | 4.38 | **2.39** |
| Original direct MLP | **4.28** | 4.53 | 4.41 | 2.46 |
| Additive | 30.59 | 28.46 | 29.52 | 11.49 |

All errors are in percentage points. Learning the encoder reduced the combined mechanism error from **5.02 to 4.14**, with the largest improvement in glucose. On the primary galactose test, the original direct model led the trainable JEPA by 0.11 points. The trainable JEPA's galactose error ranged from 3.21 to 5.38 points across three training seeds. With three held-out mechanism genotypes, the closeness of these scores leaves the relative advantage of the training objectives unresolved.

This is a retrospective test of whether a model can recover an outcome that distinguishes two explanations for a known yeast switch. Measurements of intermediate proteins and their timing would be needed to map the molecular events directly.

## Run it

Use Python 3.11 or newer. From the project directory on macOS or Linux, run the following commands. Training runs on CPU and took about 12–18 seconds on the Apple Silicon machine used for these results.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python gal_poc.py
```

On Windows, use `py -3 -m venv .venv` to create the environment and `.venv\Scripts\python.exe` for the two Python commands. The first benchmark run downloads and verifies two published tables. Later runs reuse the copies in `data/`. To use copies you already have, run `gal_poc.py` with `--data-dir` pointing to their directory.

- [gal_poc.py](gal_poc.py) loads the data, builds the split, and reports the benchmark results.
- [trainable_gal.py](trainable_gal.py) implements the trainable JEPA and the matched direct model.

## Data credit

Aaron M. New and Ben Lehner, *Harmonious genetic combinations rewire regulatory networks and flip gene essentiality*, Nature Communications 10, 3657 (2019). The benchmark trains on Experiment 2 and uses the matched deletion panel from Experiment 1 as a reference. [Paper](https://doi.org/10.1038/s41467-019-11523-z) · [Authors' repository](https://github.com/lehner-lab/HarmoniousCombinations)
