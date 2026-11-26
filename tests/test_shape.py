"""Data-set integrity and the published accuracy of the shape surrogates."""
import json

import joblib
import numpy as np
import pytest

from turboai_shape import DATA, RESULTS

D = np.load(DATA / "geo_v1.npz", allow_pickle=True)


def test_dataset_splits_and_ranges():
    split = D["split"]
    assert (split == "train").sum() == 128 and (split == "test").sum() == 32 and (split == "ood").sum() == 16
    names = list(D["X_names"])
    X = D["X"]
    assert np.all(np.abs(X[:, names.index("a1")]) <= 0.03 + 1e-9)
    assert np.all((X[:, names.index("M2is")] >= 0.69) & (X[:, names.index("M2is")] <= 1.06))
    assert np.isfinite(D["Mis_SS"]).all() and np.isfinite(D["Mis_PS"]).all()


@pytest.mark.skipif(not (RESULTS / "models" / "gp_zeta.joblib").exists(), reason="trained models not present")
def test_loss_gp_reproduces_published_test_error():
    gp = joblib.load(RESULTS / "models" / "gp_zeta.joblib")
    te = D["split"] == "test"
    j = list(D["Y_names"]).index("zeta")
    pred = gp.predict(D["X"][te], return_std=False)
    mae_pp = np.mean(np.abs(pred - D["Y"][te, j])) * 100
    published = json.loads((RESULTS / "metrics.json").read_text())["scalars"]["zeta"]["mae"]
    assert mae_pp == pytest.approx(published, rel=0.02)
    assert mae_pp < 0.15                                   # README: loss within about 0.09 % points
