# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "plotly",
#     "scikit-learn",
#     "scipy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="05 · Advanced ML")

with app.setup:
    import functools

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from scipy.stats import loguniform
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    from sklearn.compose import ColumnTransformer
    from sklearn.datasets import load_breast_cancer, load_digits
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import partial_dependence, permutation_importance
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (
        balanced_accuracy_score,
        brier_score_loss,
        f1_score,
        log_loss,
    )
    from sklearn.model_selection import (
        GridSearchCV,
        HalvingGridSearchCV,
        KFold,
        RandomizedSearchCV,
        StratifiedKFold,
        TimeSeriesSplit,
        TunedThresholdClassifierCV,
        cross_val_score,
        train_test_split,
    )
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
    from sklearn.svm import SVC

    TE_USES_CV_SPLITTER = TargetEncoder().random_state == "deprecated"


@app.function
def style_fig(fig, title: str, height: int = 430):
    sub_anns = [a for a in fig.layout.annotations if a.y == 1.0 and a.yanchor == "bottom"]
    top = 92 if any("<br>" in (a.text or "") for a in sub_anns) else (76 if sub_anns else 60)
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "font": {"size": 15}},
        height=height,
        margin={"l": 55, "r": 25, "t": top, "b": 50},
        paper_bgcolor="white",
        plot_bgcolor="#F8FAFC",
        font={"color": "#0F172A"},
    )
    return fig


@app.function
def make_target_encoder() -> TargetEncoder:
    if TE_USES_CV_SPLITTER:
        return TargetEncoder(
            target_type="binary",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        )
    return TargetEncoder(target_type="binary", cv=5, random_state=42)


@app.function
@functools.lru_cache(maxsize=1)
def make_credit_tabular():
    rng = np.random.default_rng(42)
    n, n_cats = 700, 30
    cat_effect = rng.normal(0, 1.1, size=n_cats)
    cat_id = rng.integers(0, n_cats, size=n)
    credit_score = rng.normal(680, 75, size=n)
    income = rng.lognormal(10.8, 0.45, size=n)
    debt_ratio = rng.uniform(0.05, 0.75, size=n)

    logit = (
        -0.3
        - 0.018 * (credit_score - 680)
        + 3.2 * (debt_ratio - 0.35)
        - 0.4 * ((income - 55000) / 30000)
        + cat_effect[cat_id]
        + rng.normal(0, 0.6, size=n)
    )
    y = (logit > 0.2).astype(int)

    cs_miss = credit_score.copy()
    cs_miss[rng.random(n) < 0.12] = np.nan
    inc_miss = income.copy()
    inc_miss[rng.random(n) < 0.10] = np.nan

    X = np.column_stack([cs_miss, inc_miss, debt_ratio, cat_id.astype(float)])
    return train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)


@app.function
@functools.lru_cache(maxsize=1)
def fit_tabular_baselines():
    X_tr, X_te, y_tr, y_te = make_credit_tabular()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    lr_te = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [("num", num_pipe, [0, 1, 2]), ("cat", make_target_encoder(), [3])]
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    lr_ohe = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        ("num", num_pipe, [0, 1, 2]),
                        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [3]),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    baselines = {}
    for key, est in [("lr_te", lr_te), ("lr_ohe", lr_ohe)]:
        cv_acc = float(cross_val_score(est, X_tr, y_tr, cv=cv).mean())
        est.fit(X_tr, y_tr)
        te_acc = float(est.score(X_te, y_te))
        baselines[key] = (cv_acc, te_acc, est)

    score_grid = np.linspace(480.0, 860.0, 90)
    med_inc = float(np.nanmedian(X_tr[:, 1]))
    slice_x = np.column_stack(
        [
            score_grid,
            np.full_like(score_grid, med_inc),
            np.full_like(score_grid, 0.35),
            np.zeros_like(score_grid),
        ]
    )
    n_te_cols = int(baselines["lr_te"][2].named_steps["pre"].transform(X_te[:1]).shape[1])
    n_ohe_cols = int(baselines["lr_ohe"][2].named_steps["pre"].transform(X_te[:1]).shape[1])
    return baselines, score_grid, slice_x, n_te_cols, n_ohe_cols


@app.function
@functools.lru_cache(maxsize=16)
def fit_tabular_lab(max_depth: int):
    X_tr, X_te, y_tr, y_te = make_credit_tabular()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    baselines, score_grid, slice_x, n_te_cols, n_ohe_cols = fit_tabular_baselines()

    hgb_free = HistGradientBoostingClassifier(
        max_iter=80, max_depth=max_depth, categorical_features=[3], random_state=42
    )
    hgb_mono = HistGradientBoostingClassifier(
        max_iter=80,
        max_depth=max_depth,
        categorical_features=[3],
        monotonic_cst=[-1, 0, 1, 0],
        random_state=42,
    )
    results = dict(baselines)
    for key, est in [("hgb_free", hgb_free), ("hgb_mono", hgb_mono)]:
        cv_acc = float(cross_val_score(est, X_tr, y_tr, cv=cv).mean())
        est.fit(X_tr, y_tr)
        te_acc = float(est.score(X_te, y_te))
        results[key] = (cv_acc, te_acc, est)

    p_free = results["hgb_free"][2].predict_proba(slice_x)[:, 1]
    p_mono = results["hgb_mono"][2].predict_proba(slice_x)[:, 1]
    return results, score_grid, p_free, p_mono, n_te_cols, n_ohe_cols


@app.function
@functools.lru_cache(maxsize=1)
def make_interpretability_data():
    rng = np.random.default_rng(42)
    n = 600
    f_bin = rng.integers(0, 2, size=n).astype(float)
    f_tier = rng.integers(0, 3, size=n).astype(float)
    f_num = rng.normal(0, 1, size=n)
    n_bin = rng.integers(0, 2, size=n).astype(float)
    n_gauss = rng.normal(0, 1, size=n)
    n_id = rng.permutation(n).astype(float)
    logits = -0.8 + 1.6 * f_bin + 0.7 * f_tier + 0.9 * f_num + rng.normal(0, 0.9, size=n)
    y = (logits > 0.5).astype(int)
    X = np.column_stack([f_bin, f_tier, f_num, n_bin, n_gauss, n_id])
    names = [
        "true_binary_flag",
        "true_tier_0_1_2",
        "true_numeric_score",
        "noise_binary",
        "noise_gaussian",
        "noise_random_id",
    ]
    is_noise = [False, False, False, True, True, True]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.30, random_state=42)
    return X_tr, X_te, y_tr, y_te, names, is_noise


@app.function
@functools.lru_cache(maxsize=16)
def fit_interpretability_rf(max_depth: int):
    X_tr, X_te, y_tr, y_te, _, _ = make_interpretability_data()
    depth_arg = None if max_depth >= 18 else max_depth
    rf = RandomForestClassifier(n_estimators=80, max_depth=depth_arg, random_state=42).fit(
        X_tr, y_tr
    )
    return rf, float(rf.score(X_tr, y_tr)), float(rf.score(X_te, y_te)), rf.feature_importances_


@app.function
@functools.lru_cache(maxsize=24)
def fit_interpretability_lab(max_depth: int, eval_split: str):
    X_tr, X_te, y_tr, y_te, names, is_noise = make_interpretability_data()
    rf, tr_acc, te_acc, mdi = fit_interpretability_rf(max_depth)
    X_ev, y_ev = (X_te, y_te) if eval_split.startswith("Held-Out") else (X_tr, y_tr)
    perm = permutation_importance(rf, X_ev, y_ev, n_repeats=15, random_state=42)
    return (
        rf,
        names,
        is_noise,
        tr_acc,
        te_acc,
        mdi,
        perm.importances_mean,
        perm.importances_std,
    )


@app.function
@functools.lru_cache(maxsize=32)
def compute_pdp_ice(max_depth: int, feature_name: str):
    _, X_te, _, _, names, _ = make_interpretability_data()
    rf, *_ = fit_interpretability_rf(max_depth)
    feat_idx = names.index(feature_name)
    pd_res = partial_dependence(rf, X_te, features=[feat_idx], kind="both", grid_resolution=25)
    return pd_res["grid_values"][0], pd_res["average"][0], pd_res["individual"][0][:35]


@app.function
@functools.lru_cache(maxsize=1)
def get_imbalanced_digits():
    digits = load_digits()
    y_bin = (digits.target == 9).astype(int)
    return train_test_split(digits.data, y_bin, stratify=y_bin, test_size=0.25, random_state=0)


@app.function
def make_cal_base(base_name: str):
    if base_name == "GaussianNB":
        return make_pipeline(StandardScaler(), GaussianNB())
    if base_name == "LogisticRegression (balanced)":
        return make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1500)
        )
    return RandomForestClassifier(n_estimators=80, max_depth=8, random_state=42)


@app.function
@functools.lru_cache(maxsize=12)
def fit_calibration_lab(base_name: str, cal_method: str):
    X_tr, X_te, y_tr, y_te = get_imbalanced_digits()
    raw = make_cal_base(base_name).fit(X_tr, y_tr)
    cal = CalibratedClassifierCV(make_cal_base(base_name), method=cal_method, cv=5).fit(X_tr, y_tr)

    p_raw = raw.predict_proba(X_te)[:, 1]
    p_cal = cal.predict_proba(X_te)[:, 1]
    frac_raw, mean_raw = calibration_curve(y_te, p_raw, n_bins=8, strategy="uniform")
    frac_cal, mean_cal = calibration_curve(y_te, p_cal, n_bins=8, strategy="uniform")

    return {
        "frac_raw": frac_raw,
        "mean_raw": mean_raw,
        "frac_cal": frac_cal,
        "mean_cal": mean_cal,
        "brier_raw": float(brier_score_loss(y_te, p_raw)),
        "brier_cal": float(brier_score_loss(y_te, p_cal)),
        "ll_raw": float(log_loss(y_te, p_raw)),
        "ll_cal": float(log_loss(y_te, p_cal)),
    }


@app.function
@functools.lru_cache(maxsize=12)
def fit_threshold_lab(base_name: str, scoring_name: str):
    X_tr, X_te, y_tr, y_te = get_imbalanced_digits()
    tuned = TunedThresholdClassifierCV(
        make_cal_base(base_name),
        scoring=scoring_name,
        cv=5,
        store_cv_results=True,
        random_state=42,
    ).fit(X_tr, y_tr)

    metric_fn = f1_score if scoring_name == "f1" else balanced_accuracy_score
    default_score = float(metric_fn(y_te, tuned.estimator_.predict(X_te)))
    tuned_score = float(metric_fn(y_te, tuned.predict(X_te)))
    return (
        np.asarray(tuned.cv_results_["thresholds"], dtype=float),
        np.asarray(tuned.cv_results_["scores"], dtype=float),
        float(tuned.best_threshold_),
        float(tuned.best_score_),
        default_score,
        tuned_score,
    )


@app.function
@functools.lru_cache(maxsize=1)
def make_timeseries_data():
    rng = np.random.default_rng(7)
    n_steps = 360
    t = np.arange(n_steps, dtype=float)
    ar = np.zeros(n_steps)
    for i in range(1, n_steps):
        ar[i] = 0.94 * ar[i - 1] + rng.normal(0, 0.4)
    y_series = 0.02 * t + np.sin(2 * np.pi * t / 24) + ar
    X = np.column_stack(
        [
            t / n_steps,
            np.sin(2 * np.pi * t / 24),
            np.cos(2 * np.pi * t / 24),
            np.roll(y_series, 1),
            np.roll(y_series, 2),
        ]
    )[2:]
    y = y_series[2:]
    cut = int(len(X) * 0.78)
    return X[:cut], y[:cut], X[cut:], y[cut:]


@app.function
@functools.lru_cache(maxsize=24)
def run_timeseries_lab(est_name: str, gap: int):
    X_hist, y_hist, X_fut, y_fut = make_timeseries_data()
    if est_name == "RandomForestRegressor":
        est = RandomForestRegressor(n_estimators=40, max_depth=12, random_state=42)
    else:
        est = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    ts = TimeSeriesSplit(n_splits=5, gap=gap)
    kf_r2 = float(cross_val_score(est, X_hist, y_hist, cv=kf, scoring="r2").mean())
    ts_r2 = float(cross_val_score(est, X_hist, y_hist, cv=ts, scoring="r2").mean())
    fut_r2 = float(est.fit(X_hist, y_hist).score(X_fut, y_fut))

    split_mat = np.zeros((5, len(X_hist)), dtype=int)
    for fi, (tr_idx, va_idx) in enumerate(ts.split(X_hist)):
        split_mat[fi, tr_idx] = 1
        if gap > 0:
            split_mat[fi, tr_idx[-1] + 1 : va_idx[0]] = 2
        split_mat[fi, va_idx] = 3
    return kf_r2, ts_r2, fut_r2, split_mat


@app.function
@functools.lru_cache(maxsize=1)
def get_search_cancer_split():
    cancer = load_breast_cancer()
    return train_test_split(
        cancer.data, cancer.target, stratify=cancer.target, test_size=0.25, random_state=42
    )


@app.function
@functools.lru_cache(maxsize=1)
def run_svc_grid_budget():
    X_tr, X_te, y_tr, y_te = get_search_cancer_split()
    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    c_grid = np.logspace(-2, 2, 6)
    g_grid = np.logspace(-4, 0, 6)
    cv_folds = 3
    gs = GridSearchCV(pipe, {"svc__C": c_grid, "svc__gamma": g_grid}, cv=cv_folds).fit(X_tr, y_tr)
    grid_row_fits = len(gs.cv_results_["params"]) * len(X_tr) * cv_folds
    return float(gs.score(X_te, y_te)), grid_row_fits


@app.function
@functools.lru_cache(maxsize=12)
def run_svc_random_budget(n_iter: int):
    X_tr, X_te, y_tr, y_te = get_search_cancer_split()
    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    cv_folds = 3
    rs = RandomizedSearchCV(
        pipe,
        {"svc__C": loguniform(1e-2, 1e2), "svc__gamma": loguniform(1e-4, 1.0)},
        n_iter=n_iter,
        cv=cv_folds,
        random_state=42,
    ).fit(X_tr, y_tr)
    rand_row_fits = len(rs.cv_results_["params"]) * len(X_tr) * cv_folds
    rand_pts = [(float(p["svc__C"]), float(p["svc__gamma"])) for p in rs.cv_results_["params"]]
    return float(rs.score(X_te, y_te)), rand_row_fits, rand_pts


@app.function
@functools.lru_cache(maxsize=4)
def run_svc_halving_budget(halving_factor: int):
    X_tr, X_te, y_tr, y_te = get_search_cancer_split()
    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    c_grid = np.logspace(-2, 2, 6)
    g_grid = np.logspace(-4, 0, 6)
    cv_folds = 3
    hs = HalvingGridSearchCV(
        pipe,
        {"svc__C": c_grid, "svc__gamma": g_grid},
        factor=halving_factor,
        min_resources=90,
        cv=cv_folds,
        random_state=42,
    ).fit(X_tr, y_tr)
    halv_row_fits = sum(
        int(nc) * int(nr) * cv_folds
        for nc, nr in zip(hs.n_candidates_, hs.n_resources_, strict=True)
    )
    max_round: dict[tuple[float, float], int] = {}
    for rnd, p in zip(hs.cv_results_["iter"], hs.cv_results_["params"], strict=True):
        key = (float(p["svc__C"]), float(p["svc__gamma"]))
        max_round[key] = max(max_round.get(key, -1), int(rnd))
    return (
        float(hs.score(X_te, y_te)),
        halv_row_fits,
        int(hs.n_iterations_),
        [int(c) for c in hs.n_candidates_],
        [int(r) for r in hs.n_resources_],
        (float(hs.best_params_["svc__C"]), float(hs.best_params_["svc__gamma"])),
        max_round,
    )


@app.function
def run_search_budget_lab(n_iter: int, halving_factor: int):
    grid_test, grid_budget = run_svc_grid_budget()
    rand_test, rand_budget, rand_pts = run_svc_random_budget(n_iter)
    halv_test, halv_budget, halv_rounds, halv_candidates, halv_resources, halv_best, max_round = (
        run_svc_halving_budget(halving_factor)
    )
    return {
        "grid_test": grid_test,
        "rand_test": rand_test,
        "halv_test": halv_test,
        "grid_budget": grid_budget,
        "rand_budget": rand_budget,
        "halv_budget": halv_budget,
        "halv_rounds": halv_rounds,
        "halv_candidates": halv_candidates,
        "halv_resources": halv_resources,
        "halv_best": halv_best,
        "max_round": max_round,
        "rand_pts": rand_pts,
    }


@app.cell
def _():
    mo.md("""
    # 05 · Advanced ML: Modern Tabular, Interpretability & Reliability

    Classic introductory ML workflows stop at basic classifiers, Gini feature importances, and exhaustive grid search. Modern production scikit-learn solves four major gaps that bite practitioners in real-world deployments.

    ### What You'll Explore
    1. **Lab 1 — Modern Tabular Modeling (`HistGradientBoostingClassifier` & `TargetEncoder`):** Native `NaN` + categorical splits, domain **monotonic constraints**, and leak-free cross-fitted target encoding vs. wide one-hot expansion.
    2. **Lab 2 — Model Interpretability (`MDI Bias Trap` vs. `Permutation Importance` & `PDP / ICE`):** Watch a pure random ID rank near the top in Gini MDI, see held-out `permutation_importance` expose it cleanly, and inspect Partial Dependence + ICE curves.
    3. **Lab 3 — Probability Calibration & Leak-Free Threshold Tuning:** Repair overconfident `GaussianNB` and `class_weight="balanced"` drift with `CalibratedClassifierCV`, and optimize thresholds inside CV using `TunedThresholdClassifierCV`.
    4. **Lab 4 — Temporal Validation & Efficient Search:** Expose random `KFold` lookahead leakage on sequential data with `TimeSeriesSplit`, and compare `GridSearchCV` against `RandomizedSearchCV` & `HalvingGridSearchCV`.
    5. **Reference — Modern Scikit-Learn Practice Cheat Sheet.**
    """)


@app.cell
def _():
    mo.md("""
    ---
    ## Lab 1 · Modern Tabular Modeling (`HistGradientBoosting` & `TargetEncoder`)

    Scikit-learn's **`HistGradientBoostingClassifier`** (inspired by LightGBM) bins continuous features for fast training, handles **`NaN` missing values and native categoricals** without manual imputation or one-hot encoding, and enforces domain **monotonic constraints** (e.g., higher credit score must never increase default risk).

    For linear models on high-cardinality categoricals (`30` segments here), **`TargetEncoder`** performs cross-fitted, smoothed target encoding inside your pipeline—replacing dozens of sparse one-hot columns with a single leak-free feature.
    """)


@app.cell
def _():
    tab_depth = mo.ui.slider(
        start=2, stop=8, step=1, value=5, show_value=True, label="HistGBDT max_depth"
    )
    tab_mono = mo.ui.switch(value=True, label="Enforce Monotonic Constraints [-1, 0, +1, 0]")
    mo.callout(
        mo.vstack(
            [
                mo.md(
                    "**Modern Tabular Controls** — Toggle domain monotonicity to eliminate noisy probability inversions in credit risk scoring"
                ),
                mo.hstack([tab_depth, tab_mono], justify="start", wrap=True, gap=1.2),
            ]
        ),
        kind="info",
    )
    return tab_depth, tab_mono


@app.cell
def _(tab_depth, tab_mono):
    _depth = int(tab_depth.value)
    _results, _grid, _p_free, _p_mono, _n_te_cols, _n_ohe_cols = fit_tabular_lab(_depth)
    _hgb_key = "hgb_mono" if tab_mono.value else "hgb_free"
    _hgb_label = "HistGBDT (Monotonic)" if tab_mono.value else "HistGBDT (Unconstrained)"

    _models = [
        (_hgb_label, _results[_hgb_key][0], _results[_hgb_key][1]),
        (f"LogReg + TargetEncoder ({_n_te_cols} cols)", _results["lr_te"][0], _results["lr_te"][1]),
        (
            f"LogReg + OneHotEncoder ({_n_ohe_cols} cols)",
            _results["lr_ohe"][0],
            _results["lr_ohe"][1],
        ),
    ]

    _fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.50, 0.50],
        subplot_titles=[
            "5-Fold CV vs. Test Accuracy (NaNs + 30 Categories)",
            "Monotonicity Check: P(Default) vs. Credit Score",
        ],
        horizontal_spacing=0.11,
    )
    _names = [m[0] for m in _models]
    for _bar_lbl, _idx, _color in [
        ("5-Fold CV", 1, "#2563EB"),
        ("Held-Out Test", 2, "#059669"),
    ]:
        _vals = [m[_idx] for m in _models]
        _fig.add_trace(
            go.Bar(
                name=_bar_lbl,
                x=_names,
                y=_vals,
                marker_color=_color,
                text=[f"{v:.1%}" for v in _vals],
                textposition="outside",
            ),
            row=1,
            col=1,
        )
    _fig.update_yaxes(title_text="Accuracy", range=[0.65, 1.02], row=1, col=1)

    _fig.add_trace(
        go.Scatter(
            x=_grid,
            y=_p_free,
            mode="lines",
            name="Unconstrained HistGBDT",
            line={"color": "#EA580C", "width": 2.2, "dash": "dash"},
        ),
        row=1,
        col=2,
    )
    _fig.add_trace(
        go.Scatter(
            x=_grid,
            y=_p_mono,
            mode="lines",
            name="Monotonic HistGBDT (cst=-1)",
            line={"color": "#2563EB", "width": 3.0},
        ),
        row=1,
        col=2,
    )
    _fig.update_xaxes(title_text="Credit Score (other features fixed)", row=1, col=2)
    _fig.update_yaxes(title_text="Predicted P(Default)", range=[0.0, 1.02], row=1, col=2)
    _fig.update_layout(barmode="group")
    style_fig(
        _fig, "Native NaN/Categorical HistGBDT, TargetEncoder & Monotonic Constraints", height=430
    )

    _free_inversions = int(np.sum(np.diff(_p_free) > 1e-6))
    _mono_inversions = int(np.sum(np.diff(_p_mono) > 1e-6))
    _stats = mo.hstack(
        [
            mo.stat(f"{_results[_hgb_key][1]:.1%}", label=f"{_hgb_label} Test", bordered=True),
            mo.stat(f"{_results['lr_te'][1]:.1%}", label="LogReg + TargetEncoder", bordered=True),
            mo.stat(
                f"{_n_te_cols} vs. {_n_ohe_cols}",
                label="TargetEnc vs. OHE Cols",
                bordered=True,
            ),
            mo.stat(
                f"{_free_inversions} → {_mono_inversions}",
                label="Monotonicity Violations",
                caption="Free → Constrained",
                bordered=True,
            ),
        ],
        widths="equal",
        gap=0.8,
    )
    _note = mo.callout(
        mo.md(
            f"**Why `monotonic_cst` & `TargetEncoder` Matter:** Unconstrained HistGBDT has `{_free_inversions}` upward probability bumps as credit score rises due to finite-sample noise, whereas `monotonic_cst=[-1, 0, 1, 0]` guarantees `{_mono_inversions}` violations while preserving test accuracy. Meanwhile, `TargetEncoder` compresses `30` segments into `1` cross-fitted column (`{_n_te_cols}` total vs. `{_n_ohe_cols}` for `OneHotEncoder`) without leaking target labels."
        ),
        kind="success" if tab_mono.value else "info",
    )
    mo.vstack([_stats, mo.ui.plotly(_fig), _note], gap=0.75)


@app.cell
def _():
    mo.md("""
    ---
    ## Lab 2 · Model Interpretability (`MDI Bias Trap` vs. `Permutation Importance` & `PDP / ICE`)

    Tree models expose `.feature_importances_` (**Mean Decrease in Impurity / MDI**), computed on training splits. Because high-cardinality continuous or random-ID features offer far more split thresholds than binary flags, **MDI systematically inflates pure random noise**!

    Compare **Gini MDI** against **`permutation_importance`** on held-out data—then inspect **Partial Dependence (PDP)** and **Individual Conditional Expectation (ICE)** curves to see *how* each feature shifts predictions.
    """)


@app.cell
def _():
    interp_depth = mo.ui.slider(
        start=3,
        stop=18,
        step=1,
        value=18,
        show_value=True,
        label="Random Forest max_depth (18 = unpruned)",
    )
    interp_split = mo.ui.radio(
        options=["Held-Out Test (Correct)", "Training Set (Overfit Bias)"],
        value="Held-Out Test (Correct)",
        inline=True,
        label="Permutation Split",
    )
    interp_feat = mo.ui.dropdown(
        options=[
            "true_numeric_score",
            "true_binary_flag",
            "true_tier_0_1_2",
            "noise_random_id",
            "noise_gaussian",
            "noise_binary",
        ],
        value="true_numeric_score",
        label="PDP / ICE Feature",
    )
    mo.callout(
        mo.vstack(
            [
                mo.md(
                    "**Interpretability Controls** — Spot the red pure-noise bars inflated by MDI, and toggle `Permutation Split` to see why test-set evaluation matters"
                ),
                mo.hstack(
                    [interp_depth, interp_split, interp_feat], justify="start", wrap=True, gap=1.0
                ),
            ]
        ),
        kind="info",
    )
    return interp_depth, interp_feat, interp_split


@app.cell
def _(interp_depth, interp_split):
    _depth = int(interp_depth.value)
    _, _names, _is_noise, _tr_acc, _te_acc, _mdi, _p_mean, _p_std = fit_interpretability_lab(
        _depth, interp_split.value
    )

    _mdi_order = np.argsort(_mdi)
    _perm_order = np.argsort(_p_mean)

    _fig_imp = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "Gini MDI (Train Splits — High-Cardinality Bias!)",
            f"Permutation Importance ({interp_split.value})",
        ],
        horizontal_spacing=0.22,
    )
    _fig_imp.add_trace(
        go.Bar(
            x=_mdi[_mdi_order],
            y=[_names[i] for i in _mdi_order],
            orientation="h",
            marker_color=["#DC2626" if _is_noise[i] else "#2563EB" for i in _mdi_order],
            text=[f"{_mdi[i]:.3f}" for i in _mdi_order],
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    _fig_imp.add_trace(
        go.Bar(
            x=_p_mean[_perm_order],
            y=[_names[i] for i in _perm_order],
            orientation="h",
            error_x={"type": "data", "array": _p_std[_perm_order], "visible": True},
            marker_color=["#DC2626" if _is_noise[i] else "#2563EB" for i in _perm_order],
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    _fig_imp.add_vline(x=0.0, line_dash="dash", line_color="#475569", row=1, col=2)
    _fig_imp.update_xaxes(
        title_text="MDI Share (Blue = Signal · Red = Noise)",
        range=[0.0, float(np.max(_mdi)) * 1.24],
        row=1,
        col=1,
    )
    _p_lo = float(np.min(_p_mean - _p_std))
    _p_hi = float(np.max(_p_mean + _p_std))
    _fig_imp.update_xaxes(
        title_text="Mean Accuracy Drop ±1 std",
        range=[min(-0.025, _p_lo - 0.015), max(0.05, _p_hi * 1.12)],
        row=1,
        col=2,
    )
    style_fig(
        _fig_imp, "Feature Importance Audit: Gini MDI Trap vs. Permutation Importance", height=390
    )

    _id_idx = _names.index("noise_random_id")
    _stats = mo.hstack(
        [
            mo.stat(f"{_tr_acc:.1%}", label="RF Train Accuracy", bordered=True),
            mo.stat(f"{_te_acc:.1%}", label="RF Test Accuracy", bordered=True),
            mo.stat(
                f"{_mdi[_id_idx]:.3f}",
                label="noise_random_id MDI",
                caption="Inflated by high cardinality",
                bordered=True,
            ),
            mo.stat(
                f"{_p_mean[_id_idx]:+.3f}",
                label="noise_random_id Perm Imp",
                caption=interp_split.value,
                bordered=True,
            ),
        ],
        widths="equal",
        gap=0.8,
    )
    if interp_split.value.startswith("Training"):
        _callout = mo.callout(
            mo.md(
                "**Overfit Permutation Trap:** Computing `permutation_importance` on the **training set** *still* assigns positive importance (`"
                f"{_p_mean[_id_idx]:+.3f}"
                "`) to pure random IDs because deep trees memorized them! Always evaluate permutation importance on **held-out validation/test data**."
            ),
            kind="warn",
        )
    else:
        _callout = mo.callout(
            mo.md(
                "**Trap Exposed:** On training splits, `noise_random_id` receives a large Gini MDI score (`"
                f"{_mdi[_id_idx]:.3f}"
                "`), often rivaling genuine binary features. Held-out `permutation_importance` drops all three red noise features cleanly to `≈ 0` (and selecting `noise_random_id` in PDP/ICE shows a flat curve). *(Caveat: strongly correlated features can split permutation importance between each other.)*"
            ),
            kind="success",
        )
    mo.vstack([_stats, mo.ui.plotly(_fig_imp), _callout], gap=0.75)


@app.cell
def _(interp_depth, interp_feat):
    _grid_vals, _pdp_avg, _ice_curves = compute_pdp_ice(int(interp_depth.value), interp_feat.value)
    _fig_pdp = go.Figure()
    for _idx_ice, _curve in enumerate(_ice_curves):
        _fig_pdp.add_trace(
            go.Scatter(
                x=_grid_vals,
                y=_curve,
                mode="lines",
                line={"color": "rgba(37, 99, 235, 0.16)", "width": 1.2},
                name="Individual Samples (ICE)" if _idx_ice == 0 else None,
                showlegend=(_idx_ice == 0),
                hoverinfo="skip",
            )
        )
    _fig_pdp.add_trace(
        go.Scatter(
            x=_grid_vals,
            y=_pdp_avg,
            mode="lines+markers",
            name="Average Effect (PDP)",
            line={"color": "#EA580C", "width": 3.5},
            marker={"size": 5},
        )
    )
    _fig_pdp.update_xaxes(title_text=interp_feat.value)
    _fig_pdp.update_yaxes(title_text="Predicted P(y=1)", range=[0.0, 1.02])
    style_fig(
        _fig_pdp, f"Partial Dependence (PDP) & ICE Curves for '{interp_feat.value}'", height=360
    )
    mo.ui.plotly(_fig_pdp)


@app.cell
def _():
    mo.md("""
    ---
    ## Lab 3 · Probability Calibration & Leak-Free Threshold Optimization (`digits == 9`)

    High ROC-AUC does **not** mean `.predict_proba()` outputs honest probabilities. `GaussianNB` pushes probabilities toward extreme `0` and `1`, and `LogisticRegression(class_weight="balanced")` systematically inflates probabilities above true class prevalence.

    Use **`CalibratedClassifierCV`** (`sigmoid` / Platt scaling or `isotonic` regression) to align predicted probabilities with observed frequencies—and use **`TunedThresholdClassifierCV`** to pick the optimal decision threshold **strictly inside cross-validation** rather than peeking at the test set.
    """)


@app.cell
def _():
    cal_base = mo.ui.radio(
        options=["GaussianNB", "LogisticRegression (balanced)", "RandomForestClassifier"],
        value="GaussianNB",
        inline=True,
        label="Base Classifier",
    )
    cal_method = mo.ui.radio(
        options=["sigmoid", "isotonic"],
        value="sigmoid",
        inline=True,
        label="Calibration Method",
    )
    thr_metric = mo.ui.radio(
        options={"F1 Score": "f1", "Balanced Accuracy": "balanced_accuracy"},
        value="F1 Score",
        inline=True,
        label="TunedThresholdClassifierCV Objective",
    )
    mo.callout(
        mo.vstack(
            [
                mo.md(
                    "**Calibration & Threshold Controls** — Compare `GaussianNB` extreme overconfidence and `class_weight='balanced'` upward shift before vs. after calibration"
                ),
                mo.hstack([cal_base, cal_method, thr_metric], justify="start", wrap=True, gap=1.0),
            ]
        ),
        kind="info",
    )
    return cal_base, cal_method, thr_metric


@app.cell
def _(cal_base, cal_method, thr_metric):
    _cal = fit_calibration_lab(cal_base.value, cal_method.value)
    _metric_key = str(thr_metric.value)
    _metric_label = "F1 Score" if _metric_key == "f1" else "Balanced Accuracy"
    _thrs, _cv_scores, _best_thr, _best_cv, _def_test, _tun_test = fit_threshold_lab(
        cal_base.value, _metric_key
    )

    _fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            f"Reliability Diagram ({cal_base.value} · {cal_method.value})",
            f"Leak-Free CV Threshold Curve ({_metric_label})",
        ],
        horizontal_spacing=0.11,
    )
    _fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfectly Calibrated",
            line={"color": "#64748B", "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    _fig.add_trace(
        go.Scatter(
            x=_cal["mean_raw"],
            y=_cal["frac_raw"],
            mode="lines+markers",
            name=f"Uncalibrated (Brier {_cal['brier_raw']:.3f})",
            line={"color": "#DC2626", "width": 2.5},
            marker={"size": 8},
        ),
        row=1,
        col=1,
    )
    _fig.add_trace(
        go.Scatter(
            x=_cal["mean_cal"],
            y=_cal["frac_cal"],
            mode="lines+markers",
            name=f"Calibrated ({cal_method.value}, Brier {_cal['brier_cal']:.3f})",
            line={"color": "#2563EB", "width": 2.5},
            marker={"size": 8},
        ),
        row=1,
        col=1,
    )
    _fig.update_xaxes(title_text="Mean Predicted Probability", range=[-0.02, 1.02], row=1, col=1)
    _fig.update_yaxes(
        title_text="Observed Fraction of Positives", range=[-0.02, 1.04], row=1, col=1
    )

    _fig.add_trace(
        go.Scatter(
            x=_thrs,
            y=_cv_scores,
            mode="lines",
            name=f"5-Fold CV {_metric_label}",
            line={"color": "#059669", "width": 2.5},
        ),
        row=1,
        col=2,
    )
    _fig.add_vline(
        x=0.5,
        line_dash="dot",
        line_color="#64748B",
        annotation_text="Default 0.50",
        annotation_position="bottom left",
        row=1,
        col=2,
    )
    _fig.add_trace(
        go.Scatter(
            x=[_best_thr],
            y=[_best_cv],
            mode="markers",
            name=f"CV Best thr={_best_thr:.2f}",
            marker={
                "color": "#FACC15",
                "size": 14,
                "symbol": "star",
                "line": {"width": 1.5, "color": "#0F172A"},
            },
        ),
        row=1,
        col=2,
    )
    _fig.update_xaxes(title_text="Decision Threshold", range=[-0.02, 1.02], row=1, col=2)
    _fig.update_yaxes(title_text=f"CV {_metric_label}", range=[0.0, 1.05], row=1, col=2)
    style_fig(_fig, "Probability Calibration & Cross-Validated Threshold Selection", height=430)

    _stats = mo.hstack(
        [
            mo.stat(
                f"{_cal['brier_raw']:.3f} → {_cal['brier_cal']:.3f}",
                label="Brier Score (Lower Better)",
                bordered=True,
            ),
            mo.stat(
                f"{_cal['ll_raw']:.3f} → {_cal['ll_cal']:.3f}",
                label="Log Loss (Lower Better)",
                bordered=True,
            ),
            mo.stat(f"{_best_thr:.3f}", label="CV-Chosen Threshold", bordered=True),
            mo.stat(
                f"{_def_test:.3f} → {_tun_test:.3f}",
                label=f"Test {_metric_label} (0.50 → Tuned)",
                bordered=True,
            ),
        ],
        widths="equal",
        gap=0.75,
    )
    _note = mo.callout(
        mo.md(
            "**Calibration vs. Thresholding:** Calibration fixes *probability quality* (so `P=0.30` actually happens ~30% of the time—critical for expected-value decisions and risk pricing), whereas `TunedThresholdClassifierCV` optimizes the *binary cutoff* inside CV for your target metric without touching the test set. Prefer `sigmoid` (Platt) on small datasets to avoid `isotonic` overfitting."
        ),
        kind="info",
    )
    mo.vstack([_stats, mo.ui.plotly(_fig), _note], gap=0.75)


@app.cell
def _():
    mo.md("""
    ---
    ## Lab 4 · Temporal Validation (`TimeSeriesSplit`) & Efficient Hyperparameter Search

    Two widespread evaluation pitfalls in production workflows:
    1. **Lookahead Leakage on Time Series:** Random shuffled `KFold` lets models interpolate between `t-1` and `t+1` from the future, producing wildly optimistic scores that collapse in live forecasting. **`TimeSeriesSplit`** enforces strictly chronological train → future validation windows (plus an optional `gap` embargo).
    2. **Grid Search Cost Explosion:** Exhaustive `GridSearchCV` wastes full-dataset fits on terrible hyperparameter corners. **`RandomizedSearchCV`** samples continuous log-uniform distributions directly, while **`HalvingGridSearchCV`** eliminates weak candidates early on small subsamples before committing full data to top finalists.
    """)


@app.cell
def _():
    ts_model = mo.ui.radio(
        options=["RandomForestRegressor", "Ridge (Linear)"],
        value="RandomForestRegressor",
        inline=True,
        label="Time Series Estimator",
    )
    ts_gap = mo.ui.slider(
        start=0, stop=12, step=2, value=0, show_value=True, label="TimeSeriesSplit Gap (Embargo)"
    )
    mo.callout(
        mo.vstack(
            [
                mo.md(
                    "**4a · Chronological Validation (`TimeSeriesSplit`)** — Compare tree extrapolation vs. linear trend and inspect the embargo gap"
                ),
                mo.hstack([ts_model, ts_gap], justify="start", wrap=True, gap=1.2),
            ]
        ),
        kind="info",
    )
    return ts_gap, ts_model


@app.cell
def _(ts_gap, ts_model):
    _gap = int(ts_gap.value)
    _kf_r2, _ts_r2, _fut_r2, _split_mat = run_timeseries_lab(ts_model.value, _gap)

    _fig_ts = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.58, 0.42],
        subplot_titles=[
            f"TimeSeriesSplit Anatomy (gap={_gap}: Blue=Train · Amber=Gap · Orange=Val)",
            f"Lookahead Leakage Check ({ts_model.value} R²)",
        ],
        horizontal_spacing=0.10,
    )
    _fig_ts.add_trace(
        go.Heatmap(
            z=_split_mat,
            y=[f"Split {i + 1}" for i in range(5)],
            colorscale=[
                [0.0, "#F1F5F9"],
                [0.33, "#2563EB"],
                [0.66, "#F59E0B"],
                [1.0, "#EA580C"],
            ],
            zmin=0,
            zmax=3,
            showscale=False,
            hovertemplate="Step %{x} · %{y} · Code=%{z}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    _fig_ts.update_xaxes(title_text="Chronological Time Index", row=1, col=1)

    _ts_labels = [
        "Random KFold<br>(Lookahead Leak!)",
        "TimeSeriesSplit<br>(Honest)",
        "Future Holdout<br>(Unseen)",
    ]
    _ts_vals = [_kf_r2, _ts_r2, _fut_r2]
    _fig_ts.add_trace(
        go.Bar(
            x=_ts_labels,
            y=_ts_vals,
            marker_color=["#DC2626", "#2563EB", "#059669"],
            text=[f"{v:+.2f}" for v in _ts_vals],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    _fig_ts.add_hline(y=0.0, line_color="#475569", line_width=1.2, row=1, col=2)
    _fig_ts.update_yaxes(
        title_text="R² Score",
        range=[min(-0.5, min(_ts_vals) - 0.15), 1.15],
        row=1,
        col=2,
    )
    style_fig(
        _fig_ts, "Chronological Validation: Preventing Future Lookahead in Time Series", height=380
    )

    _ts_note = mo.callout(
        mo.md(
            "**Trend Extrapolation Takeaway:** On trending time series, `RandomForestRegressor` cannot extrapolate beyond training target bounds—`TimeSeriesSplit` catches this immediately while random `KFold` hides it at `R² ≈ +0.96`! Switch to `Ridge (Linear)` to compare trend extrapolation."
        ),
        kind="warn" if ts_model.value.startswith("RandomForest") else "success",
    )
    mo.vstack([mo.ui.plotly(_fig_ts), _ts_note], gap=0.75)


@app.cell
def _():
    search_n_iter = mo.ui.slider(
        start=6, stop=24, step=2, value=12, show_value=True, label="RandomizedSearch n_iter"
    )
    search_factor = mo.ui.radio(
        options={"2": 2, "3": 3}, value="2", inline=True, label="HalvingGrid factor"
    )
    mo.callout(
        mo.vstack(
            [
                mo.md(
                    "**4b · Hyperparameter Search Efficiency** — Compare exhaustive grid search against log-uniform random draws and successive halving"
                ),
                mo.hstack([search_n_iter, search_factor], justify="start", wrap=True, gap=1.2),
            ]
        ),
        kind="info",
    )
    return search_factor, search_n_iter


@app.cell
def _(search_factor, search_n_iter):
    _sr = run_search_budget_lab(int(search_n_iter.value), int(search_factor.value))
    _round_colors = ["#94A3B8", "#3B82F6", "#059669", "#7C3AED"]
    _fig_sr = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.54, 0.46],
        subplot_titles=[
            f"Halving Elimination ({_sr['halv_candidates']} cands @ {_sr['halv_resources']} rows)",
            "Compute Budget (% of Full Grid) & Test Accuracy",
        ],
        horizontal_spacing=0.12,
    )
    for _r in range(_sr["halv_rounds"]):
        _pts = [k for k, v in _sr["max_round"].items() if v == _r]
        if _pts:
            _fig_sr.add_trace(
                go.Scatter(
                    x=[p[1] for p in _pts],
                    y=[p[0] for p in _pts],
                    mode="markers",
                    name=f"Halving max round {_r}",
                    marker={
                        "color": _round_colors[_r % len(_round_colors)],
                        "size": 9 + 4 * _r,
                        "line": {"width": 1, "color": "#0F172A"},
                    },
                ),
                row=1,
                col=1,
            )
    _fig_sr.add_trace(
        go.Scatter(
            x=[p[1] for p in _sr["rand_pts"]],
            y=[p[0] for p in _sr["rand_pts"]],
            mode="markers",
            name=f"RandomizedSearch ({len(_sr['rand_pts'])} draws)",
            marker={"color": "#EA580C", "size": 8, "symbol": "diamond-open", "line": {"width": 2}},
        ),
        row=1,
        col=1,
    )
    _fig_sr.add_trace(
        go.Scatter(
            x=[_sr["halv_best"][1]],
            y=[_sr["halv_best"][0]],
            mode="markers",
            name="Halving Winner",
            marker={
                "color": "#FACC15",
                "size": 15,
                "symbol": "star",
                "line": {"width": 1.5, "color": "#0F172A"},
            },
        ),
        row=1,
        col=1,
    )
    _fig_sr.update_xaxes(type="log", title_text="svc__gamma (log)", row=1, col=1)
    _fig_sr.update_yaxes(type="log", title_text="svc__C (log)", row=1, col=1)

    _b_pcts = [
        100.0,
        100.0 * _sr["rand_budget"] / _sr["grid_budget"],
        100.0 * _sr["halv_budget"] / _sr["grid_budget"],
    ]
    _b_tests = [_sr["grid_test"], _sr["rand_test"], _sr["halv_test"]]
    _fig_sr.add_trace(
        go.Bar(
            x=[
                "GridSearchCV<br>(36 configs)",
                f"RandomizedSearch<br>({search_n_iter.value} draws)",
                "HalvingGridSearch<br>(Successive Halving)",
            ],
            y=_b_pcts,
            marker_color=["#64748B", "#EA580C", "#059669"],
            text=[
                f"{pct:.0f}% budget<br>Test {acc:.1%}"
                for pct, acc in zip(_b_pcts, _b_tests, strict=True)
            ],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    _fig_sr.update_yaxes(
        title_text="Training-Row Evaluations (% of Grid)", range=[0, 122], row=1, col=2
    )
    style_fig(
        _fig_sr,
        "Search Efficiency: Exhaustive Grid vs. Randomized vs. Successive Halving",
        height=400,
    )

    _sr_note = mo.callout(
        mo.md(
            "**Search Efficiency Takeaway:** Both `RandomizedSearchCV` and `HalvingGridSearchCV` match full `GridSearchCV` test accuracy using a fraction of the training-row evaluations."
        ),
        kind="success",
    )
    mo.vstack([mo.ui.plotly(_fig_sr), _sr_note], gap=0.75)


@app.cell
def _():
    _rows = [
        {
            "Tool / Estimator": "HistGradientBoostingClassifier / Regressor",
            "Problem Solved": "Fast modern GBDT with native NaN, categorical & monotonic constraints",
            "Key Rule / Gotcha": "Prefer over legacy GradientBoosting for N >= 10k or missing/categorical tabular features",
        },
        {
            "Tool / Estimator": "TargetEncoder",
            "Problem Solved": "Compact leak-free encoding for high-cardinality categoricals",
            "Key Rule / Gotcha": "Must run inside Pipeline/ColumnTransformer; pass cv=StratifiedKFold(...) in sklearn 1.9+",
        },
        {
            "Tool / Estimator": "permutation_importance",
            "Problem Solved": "Model-agnostic feature importance free from Gini MDI cardinality bias",
            "Key Rule / Gotcha": "Compute on held-out validation/test data; correlated features share importance",
        },
        {
            "Tool / Estimator": "partial_dependence (PDP / ICE)",
            "Problem Solved": "Visualize marginal direction & heterogeneity of feature effects",
            "Key Rule / Gotcha": "PDP averages can cancel opposite subgroups—inspect ICE lines alongside PDP",
        },
        {
            "Tool / Estimator": "CalibratedClassifierCV",
            "Problem Solved": "Align predicted probabilities with true event frequencies (Brier / Log Loss)",
            "Key Rule / Gotcha": "Use sigmoid (Platt) on small data; isotonic needs >= ~1000 calibration samples",
        },
        {
            "Tool / Estimator": "TunedThresholdClassifierCV",
            "Problem Solved": "Optimize binary decision threshold inside CV for F1, cost, or balanced accuracy",
            "Key Rule / Gotcha": "Eliminates test-set threshold leakage; preferred over class_weight='balanced' when calibration matters",
        },
        {
            "Tool / Estimator": "TimeSeriesSplit",
            "Problem Solved": "Expanding-window chronological CV for sequential/forecasting data",
            "Key Rule / Gotcha": "Set gap > 0 when labels or lag features span multiple future steps",
        },
        {
            "Tool / Estimator": "RandomizedSearchCV / HalvingGridSearchCV",
            "Problem Solved": "Cut hyperparameter tuning compute via log-uniform draws or successive halving",
            "Key Rule / Gotcha": "Set min_resources high enough in Halving so every class appears in every early fold",
        },
    ]
    mo.vstack(
        [
            mo.md("---\n## Reference · Advanced & Modern Scikit-Learn Cheat Sheet"),
            mo.ui.table(_rows, selection=None, show_column_summaries=False),
        ],
        gap=0.5,
    )


if __name__ == "__main__":
    app.run()
