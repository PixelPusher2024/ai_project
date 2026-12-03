import argparse

from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer


def sample_synthetic(training, num_rows):
    tables = {"telco_churn": training}
    metadata = Metadata.detect_from_dataframes(tables)
    metadata.update_column(column_name="SeniorCitizen", sdtype="categorical")
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(tables)
    return synthesizer.sample(num_rows=num_rows)["telco_churn"]


def main():
    from train_nn import ROOT, split_real_data

    parser = argparse.ArgumentParser(description="Generate churn data from the real training split.")
    parser.add_argument("--rows", type=int, default=270000)
    args = parser.parse_args()
    if args.rows <= 0:
        parser.error("--rows must be positive")

    training, _, _ = split_real_data()
    synthetic = sample_synthetic(training, args.rows)
    output = ROOT / "data/Synthetic-Telco-Churn.csv"
    synthetic.to_csv(output, index=False)
    print(f"Saved {len(synthetic)} synthetic rows derived from {len(training)} real training rows to {output}")


if __name__ == "__main__":
    main()
