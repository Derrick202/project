"""
Data cleaning + modelling code taken from the notebook
(group3_buenos_aires_real_estate.ipynb), tidied into reusable functions.

Nothing in here uses Streamlit, so you can also import it in a notebook to test.
"""
import glob
import os

import numpy as np
import pandas as pd

# Columns the notebook drops from every file
COLS_TO_DROP = [
    "lat-lon", "price", "currency", "price_aprox_local_currency",
    "surface_total_in_m2", "price_usd_per_m2", "floor", "rooms",
    "expenses", "properati_url", "place_with_parent_names",
]

CAT_FEATURES = ["neighborhood", "province", "property_type"]
NUM_FEATURES = ["surface_covered_in_m2", "lat", "lon"]
TARGET = "price_aprox_usd"


# --------------------------------------------------------------------------
# 1. Loading + cleaning
# --------------------------------------------------------------------------
def find_csvs(folder: str) -> list:
    """Find the Properati CSV files inside a folder."""
    return sorted(glob.glob(os.path.join(folder, "buenos-aires-real-estate-*.csv")))


def clean_one(df: pd.DataFrame) -> pd.DataFrame:
    """Same steps the notebook repeats for file1 ... file5."""
    df = df.copy()

    # place_with_parent_names looks like "|Argentina|Capital Federal|Palermo|"
    parts = df["place_with_parent_names"].str.split("|", expand=True).reindex(columns=range(4))
    df["province"] = parts[2]
    df["neighborhood"] = parts[3]

    # lat-lon looks like "-34.58,-58.42"
    latlon = df["lat-lon"].str.split(",", expand=True).reindex(columns=range(2))
    df["lat"] = pd.to_numeric(latlon[0], errors="coerce")
    df["lon"] = pd.to_numeric(latlon[1], errors="coerce")

    df = df.drop(columns=COLS_TO_DROP, errors="ignore")
    return df.dropna().reset_index(drop=True)


def combine_files(frames: list) -> tuple:
    """Clean every file and stack them. Returns (combined, raw_row_count)."""
    raw_rows = int(sum(len(f) for f in frames))
    combined = pd.concat([clean_one(f) for f in frames], ignore_index=True)
    return combined, raw_rows


def remove_outliers(combined: pd.DataFrame) -> tuple:
    """
    Outlier steps from the notebook:
      1. keep prices between the 5th and 95th percentile
      2. keep surface area between the 10th and 95th percentile
      3. drop rows with price per sqm >= 10,000 (except Puerto Madero)
    Returns (real_estate, funnel) where funnel is a list of (step, rows).
    """
    funnel = [("After dropping missing values", len(combined))]

    lo, hi = combined[TARGET].quantile([0.05, 0.95])
    within1 = combined[combined[TARGET].between(lo, hi)]
    funnel.append(("After price filter (5th-95th pct)", len(within1)))

    a_lo, a_hi = within1["surface_covered_in_m2"].quantile([0.10, 0.95])
    within2 = within1[within1["surface_covered_in_m2"].between(a_lo, a_hi)]
    funnel.append(("After surface filter (10th-95th pct)", len(within2)))

    real_estate = within2.assign(
        price_per_sqm=lambda x: x[TARGET] / x["surface_covered_in_m2"]
    )
    mask = (real_estate["price_per_sqm"] >= 10_000) & (real_estate["neighborhood"] != "Puerto Madero")
    real_estate = real_estate[~mask].drop(columns="price_per_m2", errors="ignore")
    real_estate = real_estate.reset_index(drop=True)
    funnel.append(("After price/sqm filter (< 10,000)", len(real_estate)))
    return real_estate, funnel


def build_dataset(frames: list) -> dict:
    """Run the whole cleaning pipeline."""
    combined, raw_rows = combine_files(frames)
    real_estate, funnel = remove_outliers(combined)
    funnel.insert(0, ("Raw rows in the CSV files", raw_rows))
    return {"combined": combined, "real_estate": real_estate, "funnel": funnel}


# --------------------------------------------------------------------------
# 2. Modelling (pure NumPy: same method as the notebook's Ridge / Lasso pipelines,
#    written without scikit-learn so it also runs on locked-down Windows PCs)
# --------------------------------------------------------------------------
def r2_score(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = ((y - p) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot else 0.0


def root_mean_squared_error(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def mean_absolute_error(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def _scores(y_true, y_pred) -> dict:
    return {
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def train_test_split_42(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42):
    """Same shuffle as scikit-learn's train_test_split(test_size=0.2, random_state=42)."""
    n = len(X)
    n_test = int(np.ceil(test_size * n))
    perm = np.random.RandomState(seed).permutation(n)
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


class _Encoder:
    """One-hot encode the text columns, then standardise every column (fit on training data only)."""

    def fit(self, X: pd.DataFrame):
        self.cats = {c: np.array(sorted(X[c].dropna().unique())) for c in CAT_FEATURES}
        self.names = [f"{c}_{v}" for c in CAT_FEATURES for v in self.cats[c]] + list(NUM_FEATURES)
        raw = self._raw(X)
        self.mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        self.std = np.where(std == 0, 1.0, std)
        return self

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        blocks = [(X[c].to_numpy()[:, None] == self.cats[c][None, :]).astype(float) for c in CAT_FEATURES]
        blocks.append(X[NUM_FEATURES].to_numpy(float))
        return np.hstack(blocks)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return (self._raw(X) - self.mean) / self.std


class MeanModel:
    """Baseline: always predicts the average training price."""

    def __init__(self, y):
        self.value = float(np.mean(y))

    def predict(self, X) -> np.ndarray:
        return np.full(len(X), self.value)


class LinearModel:
    def __init__(self, enc: _Encoder, coef: np.ndarray, intercept: float, alpha: float):
        self.enc, self.coef_, self.intercept_, self.alpha_ = enc, coef, intercept, alpha

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.enc.transform(X) @ self.coef_ + self.intercept_


def _folds(n: int, k: int = 5) -> list:
    """K contiguous folds, like scikit-learn's KFold(5) without shuffling."""
    idx = np.arange(n)
    return [(np.concatenate([f for j, f in enumerate(np.array_split(idx, k)) if j != i]), f)
            for i, f in enumerate(np.array_split(idx, k))]


def _ridge_fit(Xc: np.ndarray, yc: np.ndarray, alpha: float) -> np.ndarray:
    G = Xc.T @ Xc
    return np.linalg.solve(G + alpha * np.eye(G.shape[0]), Xc.T @ yc)


def _lasso_path(Xc: np.ndarray, yc: np.ndarray, alphas, max_sweeps: int = 400, tol: float = 1e-6) -> list:
    """Coordinate descent for (1/2n)||y - Xw||^2 + alpha*||w||_1, warm-started from large to small alpha."""
    n, p = Xc.shape
    G = (Xc.T @ Xc) / n
    c = (Xc.T @ yc) / n
    diag = np.diag(G).copy()
    w = np.zeros(p)
    Gw = np.zeros(p)
    out = {}
    for alpha in sorted(alphas, reverse=True):
        for _ in range(max_sweeps):
            biggest = 0.0
            for j in range(p):
                if diag[j] == 0:
                    continue
                rho = c[j] - Gw[j] + diag[j] * w[j]
                new = (np.sign(rho) * max(abs(rho) - alpha, 0.0)) / diag[j]
                d = new - w[j]
                if d != 0.0:
                    Gw += G[j] * d
                    w[j] = new
                    biggest = max(biggest, abs(d))
            if biggest <= tol * max(np.abs(w).max(), 1.0):
                break
        out[alpha] = w.copy()
    return [out[a] for a in alphas]


def _fit_cv(Xs: np.ndarray, y: np.ndarray, alphas: list, kind: str) -> tuple:
    """Pick alpha by 5-fold cross-validation, then refit on all the training data."""
    scores = np.zeros(len(alphas))
    for tr, va in _folds(len(y)):
        xm, ym = Xs[tr].mean(axis=0), y[tr].mean()
        Xc, yc = Xs[tr] - xm, y[tr] - ym
        if kind == "ridge":
            ws = [_ridge_fit(Xc, yc, a) for a in alphas]
            preds = [(Xs[va] - xm) @ w + ym for w in ws]
            scores += np.array([r2_score(y[va], p) for p in preds]) / 5        # RidgeCV: R2 (higher is better)
        else:
            ws = _lasso_path(Xc, yc, alphas)
            preds = [(Xs[va] - xm) @ w + ym for w in ws]
            scores += np.array([-np.mean((y[va] - p) ** 2) for p in preds]) / 5  # LassoCV: MSE (lower is better)
    best = alphas[int(np.argmax(scores))]
    xm, ym = Xs.mean(axis=0), y.mean()
    Xc, yc = Xs - xm, y - ym
    w = _ridge_fit(Xc, yc, best) if kind == "ridge" else _lasso_path(Xc, yc, [best])[0]
    return w, float(ym - xm @ w), best


def train_models(real_estate: pd.DataFrame) -> dict:
    """Baseline vs RidgeCV vs LassoCV, as in the notebook."""
    # The notebook used str.contains("apartment", "house"): the 2nd argument is
    # really `case=`, so this keeps apartments only.
    df = real_estate[real_estate["property_type"].str.contains("apartment")]

    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split_42(X, y)

    enc = _Encoder().fit(X_train)
    Xs, yv = enc.transform(X_train), y_train.to_numpy(float)

    w_r, b_r, a_r = _fit_cv(Xs, yv, [0.001, 0.01, 1, 10, 100, 1000, 1000000], "ridge")
    w_l, b_l, a_l = _fit_cv(Xs, yv, [0.001, 0.01, 0.1, 1.0, 10, 100, 1000, 1000000], "lasso")

    models = {
        "Baseline": MeanModel(yv),
        "RidgeCV": LinearModel(enc, w_r, b_r, a_r),
        "LassoCV": LinearModel(enc, w_l, b_l, a_l),
    }
    rows = []
    for name, m in models.items():
        tr, te = _scores(y_train, m.predict(X_train)), _scores(y_test, m.predict(X_test))
        rows.append({
            "Model": name,
            "Train RMSE": tr["RMSE"], "Test RMSE": te["RMSE"],
            "Train MAE": tr["MAE"], "Test MAE": te["MAE"],
            "Train R2": tr["R2"], "Test R2": te["R2"],
        })
    metrics = pd.DataFrame(rows).set_index("Model")

    return {
        "models": models, "metrics": metrics, "best_name": metrics["Test RMSE"].idxmin(),
        "coefs": pd.Series(w_l, index=enc.names), "lasso_alpha": a_l, "ridge_alpha": a_r,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "n_rows": len(df),
    }


def predict_price(model, surface, neighborhood, province, property_type, lat, lon) -> float:
    row = pd.DataFrame([{
        "surface_covered_in_m2": surface, "lat": lat, "lon": lon,
        "neighborhood": neighborhood, "province": province, "property_type": property_type,
    }])
    return float(model.predict(row)[0])
