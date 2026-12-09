"""Fit the behavioral backend on the *fit* split of synthetic truth data.

Validation protocol step 1: respondents are split into fit and test sets once,
by :func:`gye_abm.truth.data.split_ids`; only the fit set is used here.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from gye_abm.backends.behavioral_models import BehavioralModels, fit_models
from gye_abm.config import Config
from gye_abm.truth.data import SurveyData, SurveyDesign, split_ids
from gye_abm.truth.model import generate


def data_hash(data: SurveyData) -> str:
    h = hashlib.sha256()
    for name in sorted(data.tables):
        h.update(name.encode())
        h.update(data.tables[name].hash_rows().to_numpy().tobytes())
    return h.hexdigest()[:16]


def fit_on_truth(
    cfg: Config, *, gbt: bool = True, out: Path | None = None
) -> tuple[BehavioralModels, SurveyDesign, SurveyData, set[int]]:
    """Returns (models, full design, full truth data, test ids)."""
    design, data = generate(cfg)
    fit_ids, test_ids = split_ids(
        [r.id for r in design.respondents], cfg.truth.test_share, cfg.seed
    )
    train = data.subset(fit_ids)
    models = fit_models(
        train.tables,
        list(cfg.costs.income_by_band),
        seed=cfg.seed,
        gbt=gbt,
        meta={
            "source": "synthetic truth",
            "truth_seed": cfg.seed,
            "facts": dict(cfg.truth.facts),
            "split": {
                "test_share": cfg.truth.test_share,
                "n_fit": len(fit_ids),
                "n_test": len(test_ids),
            },
            "train_data_hash": data_hash(train),
        },
    )
    if out is not None:
        models.save(out)
    return models, design, data, test_ids
