import numpy as np
import pytest

from sla_detector.features.pipeline import FEATURES
from sla_detector.models.split import group_kfold_split, temporal_split
from sla_detector.models.train import encode, fit_levels


def test_temporal_split_only_trains_on_known_outcomes(matrix, clean_tables, cfg):
    split = temporal_split(matrix, cfg.split)
    delivered = clean_tables["shipments"].select("shipment_id", "delivered_at").collect()
    for earlier, later in ((split.train, split.valid), (split.valid, split.test)):
        last_outcome = earlier.join(delivered, on="shipment_id")["delivered_at"].max()
        assert last_outcome < later["created_at"].min()


@pytest.mark.parametrize("group", ["customer_id", "origin_hub_id"])
def test_group_folds_are_disjoint_and_complete(matrix, cfg, group):
    held_out = 0
    for train, valid in group_kfold_split(matrix, group, 5, cfg.random_seed):
        assert not set(train[group]) & set(valid[group])
        assert train.height + valid.height == matrix.height
        held_out += valid.height
    assert held_out == matrix.height


def test_unseen_category_is_encoded_as_missing(matrix):
    train = matrix.filter(matrix["courier_id"] != "K01")
    unseen = matrix.filter(matrix["courier_id"] == "K01")
    encoded = encode(unseen, fit_levels(train))
    assert np.isnan(encoded[:, FEATURES.index("courier_id")]).all()
    assert not np.isnan(encoded[:, FEATURES.index("origin_hub_id")]).any()
