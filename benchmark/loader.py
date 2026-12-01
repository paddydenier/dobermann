import json
from pathlib import Path

from .data import Dataset, Sample


def load_samples(dataset: Dataset) -> list[Sample]:
    """Load and parse a built-in dataset.

    Args:
        dataset: Dataset identifier used to locate JSON file.

    Returns:
        list[Sample]: List of parsed samples from dataset.
    """
    base_path = Path(__file__).parent / "datasets"
    file_path = base_path / dataset.value

    with open(file_path, "r", encoding="utf-8") as f:
        raw_samples = json.load(f)

    return [
        Sample(sentences=s["text"], segment_lengths=s["segment_length"])
        for s in raw_samples
    ]
