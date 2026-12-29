import numpy as np
import pandas as pd

from sepsis.data import TrainMedians, build_features, split_patients
from sepsis.evaluate import scores


def frame(n=100):
    ids = np.repeat(np.arange(n), 3)
    return pd.DataFrame({
        "Unnamed: 0": np.tile([0, 1, 2], n), "Hour": np.tile([0, 1, 2], n),
        "HR": np.tile([np.nan, 80.0, np.nan], n), "Age": 50.0, "Gender": 1,
        "Unit1": 1.0, "Unit2": 0.0, "HospAdmTime": -1.0, "ICULOS": np.tile([1, 2, 3], n),
        "Patient_ID": ids, "SepsisLabel": (ids % 10 == 0).astype(int)})


def test_no_patient_is_in_two_splits():
    a, b, c = split_patients(frame())
    assert not (a & b or a & c or b & c)
    assert len(a | b | c) == 100


def test_identifiers_are_not_features():
    cols = build_features(frame(2)).columns
    assert not {"Unnamed: 0", "Hour", "Patient_ID", "SepsisLabel"} & set(cols)


def test_fill_uses_only_the_same_patients_past():
    X = build_features(frame(2))
    assert np.isnan(X.HR.iloc[0]) and np.isnan(X.HR.iloc[3])  # no backward or cross-patient fill
    assert X.HR.iloc[2] == 80 and X.HR_measured.tolist() == [0, 1, 1, 0, 1, 1]


def test_medians_come_from_training_data():
    fill = TrainMedians().fit(pd.DataFrame({"a": [1.0, 3.0]}))
    assert fill.transform(pd.DataFrame({"a": [np.nan, 100.0]})).a.tolist() == [2.0, 100.0]


def test_patient_level_alarm_rates():
    s = scores(np.array([0, 1, 0, 0]), np.array([.1, .9, .8, .1]), np.array([1, 1, 2, 3]), 0.5)
    assert s["sepsis_patients_flagged"] == 1.0 and s["other_patients_flagged"] == 0.5
