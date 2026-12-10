
from src.dataset import EvaluationDataset


def main():

    dataset = EvaluationDataset(
        "evaluation/test_dataset.jsonl"
    )

    test_cases = dataset.load()

    summary = dataset.get_summary(test_cases)

    print("\n========== DATASET SUMMARY ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nDataset loaded successfully!")


if __name__ == "__main__":
    main()
