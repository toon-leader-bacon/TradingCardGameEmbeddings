"""Assemble a config (as --check does) and list every dojo whose TRAIN
split has no example: the dojos a training window refuses.

    PYTHONPATH=. python experiments/2026-12-23_resident_v2_shakeout/analysis/empty_train_dojos.py <config.yaml>
"""

import sys
from pathlib import Path

from src.schema.splits import Split
from src.training.config_parsing.config_document import read_config_document
from src.training.dojo_recipes.card_shelf import CardShelf
from src.training.resident.resident_run_config import parse_resident_run_config
from src.training.resident.run_assembly import assemble_resident_run

config = parse_resident_run_config(read_config_document(Path(sys.argv[1])))
assembled = assemble_resident_run(config, CardShelf())
for name, dojo in assembled.parts.dojos.items():
    counts = {split.name: dojo.example_count(split) for split in Split}
    flag = "EMPTY_TRAIN" if counts["TRAIN"] == 0 else ""
    print(name, counts, flag, flush=True)
