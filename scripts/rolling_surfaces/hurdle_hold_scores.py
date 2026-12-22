"""Apply the preceding hurdle scorer without changing market groups or bootstrap rules."""

from unittest.mock import patch
from . import hurdle_three_scores as previous
from .hurdle_hold import OUT, METHODS


def evaluate():
    with patch.multiple(previous, OUT=OUT, METHODS=METHODS):
        previous.evaluate()


if __name__ == "__main__":
    evaluate()
