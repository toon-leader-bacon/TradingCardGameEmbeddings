"""List the config's metric dojos whose metric parquet (or deck box) is
missing on this machine: the dojos make_configs.py --drop takes.

    PYTHONPATH=. python experiments/2026-12-23_resident_v2_shakeout/analysis/missing_metric_data.py
"""

from pathlib import Path

import yaml

from src.dojos.resident.metric.recipes.registered_recipes import METRIC_RECIPES

CONFIG = Path("configs/resident_v2/scale_full.yaml")

config = yaml.safe_load(CONFIG.read_text())
for dojo in config["dojos"]:
    if not dojo["name"].startswith("metric."):
        continue
    recipe = METRIC_RECIPES[dojo["kind"]]
    path = Path(recipe.declaration.source.path)
    if not path.exists():
        print(dojo["name"], path)
