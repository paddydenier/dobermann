from abc import ABC, abstractmethod


class LabelPostProcessor(ABC):
    """Abstract interface for postprocessing segmentation results."""

    @abstractmethod
    def process(self, labels: list[int]) -> list[int]: ...


class LabelsToSegmentsPostProcessor(LabelPostProcessor):
    """Convert contiguous labels into segment lengths."""

    def process(self, labels: list[int]) -> list[int]:
        if not labels:
            return []

        lengths = []

        current = labels[0]
        run = 1

        for label in labels[1:]:
            if label == current:
                run += 1
            else:
                lengths.append(run)
                run = 1
                current = label

        lengths.append(run)

        return lengths
