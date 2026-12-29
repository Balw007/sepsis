"""Loading, patient-level splitting and leak-free feature preparation."""
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "SepsisLabel"
GROUP = "Patient_ID"
# Row counters and identifiers: never model inputs.
NOT_FEATURES = [TARGET, GROUP, "Unnamed: 0", "Hour"]
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]


def load(path="archive.zip"):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("Dataset.csv"))
        with z.open(name) as f:
            df = pd.read_csv(f)
    return df.sort_values([GROUP, "ICULOS"], kind="stable").reset_index(drop=True)


def split_patients(df, seed=42):
    """70/15/15 split of PATIENTS, stratified on whether the patient ever has sepsis."""
    ever = df.groupby(GROUP)[TARGET].max()
    train, rest = train_test_split(ever.index.to_numpy(), test_size=0.30,
                                   random_state=seed, stratify=ever.to_numpy())
    val, test = train_test_split(rest, test_size=0.50, random_state=seed,
                                 stratify=ever.loc[rest].to_numpy())
    return set(train), set(val), set(test)


def build_features(df):
    """Use only information available up to each hour, within one patient.

    Vitals and labs are carried forward from that patient's earlier readings,
    and each gets a flag saying whether it has been measured yet.
    """
    clinical = [c for c in df.columns if c not in NOT_FEATURES + STATIC]
    filled = df.groupby(GROUP, sort=False)[clinical].ffill()
    measured = filled.notna().astype("int8").add_suffix("_measured")
    return pd.concat([filled, df[STATIC], measured], axis=1).astype("float32")


class TrainMedians:
    """Fill what is still missing with medians learned from training patients only."""

    def fit(self, X):
        self.medians = X.median().fillna(0)
        return self

    def transform(self, X):
        return X.fillna(self.medians)
