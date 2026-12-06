"""Predict held-out GAL switch phenotypes from published single-mutant profiles."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from trainable_gal import fit_neural_models


SOURCE = (
    "https://raw.githubusercontent.com/lehner-lab/HarmoniousCombinations/"
    "master/SupplementaryDataTables/"
)
TABLES = {
    1: "43e7306114499d47fccfc8b2d610dba5f7db80604d13bcfccd9d3052cf7d1082",
    2: "19906c0afb3f844116248b27b77a997f67aa06fc95a344e27930aee158981ec2",
}
GENES = ("GAL3", "GAL80", "GAL4")
WT = tuple(f"{gene}.WT" for gene in GENES)
DELETION = tuple(f"{gene}.delta" for gene in GENES)
TEST_CASES = {
    "GAL3Δ + GAL80Δ": (DELETION[0], DELETION[1], WT[2]),
    "GAL3Δ + GAL4Δ": (DELETION[0], WT[1], DELETION[2]),
    "GAL80Δ + GAL4Δ": (WT[0], DELETION[1], DELETION[2]),
}
CONDITIONS = ("glu", "gal")
FRACTIONS = [f"fracon.{condition}" for condition in CONDITIONS]
QUANTILES = [
    f"yfp.{quantile}.{condition}"
    for condition in CONDITIONS
    for quantile in ("5th", "25th", "median", "75th", "95th")
]
MEASUREMENTS = FRACTIONS + QUANTILES
SEEDS = (7, 21, 42)


def load_table(data_dir, experiment):
    name = f"SupplementalTable{experiment}-Experiment{experiment}.txt"
    path = data_dir / name
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(SOURCE + name, timeout=60) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != TABLES[experiment]:
        raise ValueError(f"Checksum mismatch for {path}. Expected the published source table.")
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=data_dir) as temporary_dir:
            download = Path(temporary_dir) / name
            download.write_bytes(content)
            download.replace(path)
    return pd.read_csv(path, sep="\t", low_memory=False)


def aggregate_profiles(table):
    # Clone names merge aliases for the same allele before any split.
    genotype_columns = [f"{gene}.clone.named" for gene in GENES]
    profiles = table[genotype_columns + MEASUREMENTS].dropna().copy()
    profiles[QUANTILES] = np.arcsinh(profiles[QUANTILES] / 150.0)
    return profiles.groupby(genotype_columns, sort=True)[MEASUREMENTS].mean()


def single_mutants(genotype):
    return [WT[:i] + (allele,) + WT[i + 1 :] for i, allele in enumerate(genotype)]


def model_inputs(genotypes, profiles, scaler):
    single_profiles = [single for genotype in genotypes for single in single_mutants(genotype)]
    states = scaler.transform(profiles.loc[single_profiles].to_numpy())
    interventions = np.asarray(genotypes) != np.asarray(WT)
    return states.reshape(len(genotypes), len(GENES), len(MEASUREMENTS)), interventions


def pca_inputs(inputs, encoder):
    states, interventions = inputs
    states = encoder.transform(states.reshape(-1, states.shape[-1]))
    states = states.reshape(len(interventions), -1)
    return np.column_stack((states, interventions))


def fit_predictor(inputs, targets, seed):
    return MLPRegressor(
        hidden_layer_sizes=(32, 32),
        max_iter=500,
        early_stopping=True,
        n_iter_no_change=20,
        random_state=seed,
    ).fit(inputs, targets)


def run_benchmark(table):
    profiles = aggregate_profiles(table)
    pairs = [g for g in profiles.index if sum(a != w for a, w in zip(g, WT)) == 2]
    # Hold both focal deletions out of all training combinations. Their measured
    # single-mutant states are available as inputs, just like the other singles.
    eligible = [g for g in pairs if g[0] != DELETION[0] and g[1] != DELETION[1]]
    usable = [g for g in eligible if all(single in profiles.index for single in single_mutants(g))]
    train, test = train_test_split(usable, test_size=0.20, random_state=17)
    queries = test + list(TEST_CASES.values())
    measurements = profiles.loc[train].to_numpy()
    scaler = StandardScaler().fit(measurements)
    train_states = scaler.transform(measurements)
    encoder = PCA(n_components=4).fit(train_states)
    train_inputs = model_inputs(train, profiles, scaler)
    query_inputs = model_inputs(queries, profiles, scaler)
    pca_train = pca_inputs(train_inputs, encoder)
    pca_queries = pca_inputs(query_inputs, encoder)
    latent_targets = encoder.transform(train_states)

    predictions = {"Trainable JEPA": [], "Matched direct": [], "Frozen JEPA": [], "Direct MLP": []}
    for seed in SEEDS:
        fitted = fit_neural_models(train_inputs, train_states, query_inputs, scaler.scale_[:2], seed)
        latent = fit_predictor(pca_train, latent_targets, seed).predict(pca_queries)
        fitted["Frozen JEPA"] = encoder.inverse_transform(latent)
        fitted["Direct MLP"] = fit_predictor(pca_train, train_states, seed).predict(pca_queries)
        for name, estimate in fitted.items():
            if not np.isfinite(estimate).all():
                raise ValueError(f"{name} returned a nonfinite prediction for seed {seed}.")
            predictions[name].append(scaler.inverse_transform(estimate)[:, :2])

    predicted = {name: np.clip(np.mean(runs, axis=0), 0, 1) for name, runs in predictions.items()}
    reference = profiles.loc[WT, FRACTIONS].to_numpy()
    additive = np.stack([
        profiles.loc[single_mutants(genotype), FRACTIONS].to_numpy().sum(axis=0) - 2 * reference
        for genotype in queries
    ])
    predicted["Additive"] = np.clip(additive, 0, 1)
    measured = profiles.loc[queries, FRACTIONS].to_numpy()
    print(
        f"Training pairs {len(train):,} | ordinary held-out pairs {len(test):,}"
        f" | mechanism tests {len(TEST_CASES)}"
    )
    print(f"Shared PCA retained {encoder.explained_variance_ratio_.sum():.1%} of training variance.")
    print("\nFraction ON mean absolute error in percentage points")
    print(
        f"{'Model':<15} {'Ordinary glucose':>16} {'Ordinary galactose':>19}"
        f" {'Mechanism glucose':>18} {'Mechanism galactose':>20} {'Mechanism both':>15}"
    )
    for name, estimate in predicted.items():
        errors = 100 * np.abs(estimate - measured)
        ordinary, mechanism = errors[: len(test)].mean(axis=0), errors[len(test) :].mean(axis=0)
        print(
            f"{name:<15} {ordinary[0]:16.2f} {ordinary[1]:19.2f} {mechanism[0]:18.2f}"
            f" {mechanism[1]:20.2f} {mechanism.mean():15.2f}"
        )
    print("\nMechanism galactose MAE by training seed (percentage points)")
    print(f"{'Model':<15}" + "".join(f"{seed:>10}" for seed in SEEDS))
    for name, runs in predictions.items():
        galactose = np.clip(np.asarray(runs)[:, len(test) :, 1], 0, 1)
        errors = 100 * np.abs(galactose - measured[len(test) :, 1]).mean(axis=1)
        print(f"{name:<15}" + "".join(f"{error:10.2f}" for error in errors))
    return profiles, {name: estimate[len(test) :] for name, estimate in predicted.items()}


def report_mechanisms(profiles, predictions, confirmation):
    # Experiment 1 includes matched constructs on the 0/0/0 genomic background.
    matched = confirmation.loc[confirmation["genomecopies"] == "0 0 0"]
    endpoint = matched.groupby("plasmidcopies")[FRACTIONS].mean()
    print("\nFraction ON in glucose / galactose")
    headings = ["Measured", *predictions, "Separate panel"]
    print(f"{'Held-out genotype':<20}" + "".join(f"{heading:>16}" for heading in headings))
    for i, (name, genotype) in enumerate(TEST_CASES.items()):
        copies = " ".join(str(int(allele == wt)) for allele, wt in zip(genotype, WT))
        observed = profiles.loc[genotype, FRACTIONS].to_numpy()
        separate = endpoint.loc[copies].to_numpy()
        values = [observed, *(estimate[i] for estimate in predictions.values()), separate]
        formatted = [f"{glucose:5.1%} / {galactose:5.1%}" for glucose, galactose in values]
        print(f"{name:<20}" + "".join(f"{value:>16}" for value in formatted))

    # Rescue should resemble GAL80Δ under the mediated hypothesis. An essential
    # independent GAL3 activation step predicts a phenotype resembling GAL3Δ.
    gal3_single, gal80_single, _ = single_mutants(next(iter(TEST_CASES.values())))
    low, high = (profiles.loc[g, "fracon.gal"] for g in (gal3_single, gal80_single))
    print(f"\nGalactose references from single deletions, GAL3Δ {low:.1%} and GAL80Δ {high:.1%}.")
    for name, estimate in predictions.items():
        rescue = estimate[0, 1]
        favored = "GAL80-mediated" if abs(rescue - high) < abs(rescue - low) else "GAL3 independently required"
        controls_off = (estimate[1:] < 0.5).all()
        print(
            f"{name}: {favored}, rescue {100 * (rescue - low):+.1f} points,"
            f" both GAL4Δ controls OFF {controls_off}."
        )
    measured_rescue = profiles.loc[TEST_CASES["GAL3Δ + GAL80Δ"], "fracon.gal"]
    print(f"Measured rescue relative to GAL3Δ {100 * (measured_rescue - low):+.1f} points.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    confirmation = load_table(args.data_dir, 1)
    table = load_table(args.data_dir, 2)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        profiles, predictions = run_benchmark(table)
    report_mechanisms(profiles, predictions, confirmation)


if __name__ == "__main__":
    main()
