"""Compares one encoder's deck AUC against baselines, deck by deck.

Reads DeckRetrievalAuc's per_deck.csv files from one evaluation run (the
same decks for every encoder) and prints the paired difference, with its
95% bootstrap interval, overall and per game (see
src/evaluation/intrinsic/deck_retrieval/paired_deck_comparison.py). Pass
several --baseline files (e.g. untrained controls under different seeds)
to compare against their per-deck mean.

Usage (from the project root):

    PYTHONPATH=. python scripts/compare_deck_auc.py \\
        --candidate data/evaluations/run_a/intrinsic/trained/deck_auc/per_deck.csv \\
        --baseline data/evaluations/run_a/intrinsic/control_s0/deck_auc/per_deck.csv \\
        --baseline data/evaluations/run_a/intrinsic/control_s1/deck_auc/per_deck.csv \\
        --output data/evaluations/run_a/compare/trained_vs_controls.json
"""

import argparse
import json
from pathlib import Path

from src.evaluation.intrinsic.deck_retrieval.paired_deck_comparison import (
    compare_deck_aucs,
)


def main() -> None:
    """Parse arguments, compare, print the scalars as JSON (and write them
    to --output if given).

    Inputs: command-line arguments. Output: none.
    Side effects: reads the CSV files; prints; may write --output (its
        parent directories created).
    Exceptions: as compare_deck_aucs; FileExistsError if --output exists.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, action="append", required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args()

    scalars = compare_deck_aucs(
        arguments.candidate,
        arguments.baseline,
        bootstrap_draws=arguments.bootstrap_draws,
        seed=arguments.seed,
    )
    text = json.dumps(scalars, indent=2, sort_keys=True)
    print(text)
    if arguments.output is not None:
        if arguments.output.exists():
            raise FileExistsError(f"{arguments.output} already exists")
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
