from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


FEATURE_COLS = [
    "distance",
    "log_distance",
    "inv_distance",
    "weight_klb",
    "market_index",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "dlat",
    "dlon",
    "mid_lat",
    "mid_lon",
    "haversine",
    "circuity",
    "bearing_sin",
    "bearing_cos",
    "dow",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "dom",
    "is_month_end",
    "doy_sin",
    "doy_cos",
    "eq_Dry Van",
    "eq_Reefer",
    "eq_Flatbed",
]


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> np.ndarray:
    earth_radius_mi = 3958.7613
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * earth_radius_mi * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_features(
    df: pd.DataFrame,
    weight_medians: dict[str, float] | None = None,
    global_mi_median: float | None = None,
    daily_mi_map: dict[pd.Timestamp, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float], float]:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])

    d["weight"] = d["weight"].abs()
    if weight_medians is None:
        weight_medians = d.groupby("equipment")["weight"].median().to_dict()
    for eq, med in weight_medians.items():
        mask = (d["equipment"] == eq) & (d["weight"].isna())
        d.loc[mask, "weight"] = med
    d["weight"] = d["weight"].fillna(float(np.median(list(weight_medians.values()))))

    if daily_mi_map is None:
        daily_mi_map = d.groupby("date")["market_index"].median().to_dict()
    if global_mi_median is None:
        global_mi_median = float(d["market_index"].median())
    d["market_index"] = (
        d["market_index"].fillna(d["date"].map(daily_mi_map)).fillna(global_mi_median)
    )

    d["log_distance"] = np.log1p(d["distance"])
    d["inv_distance"] = 1.0 / np.maximum(d["distance"], 1.0)
    d["weight_klb"] = d["weight"] / 1000.0

    d["dlat"] = d["delivery_lat"] - d["pickup_lat"]
    d["dlon"] = d["delivery_lon"] - d["pickup_lon"]
    d["mid_lat"] = 0.5 * (d["pickup_lat"] + d["delivery_lat"])
    d["mid_lon"] = 0.5 * (d["pickup_lon"] + d["delivery_lon"])
    d["haversine"] = haversine_miles(
        d["pickup_lat"], d["pickup_lon"], d["delivery_lat"], d["delivery_lon"]
    )
    d["circuity"] = d["distance"] / np.maximum(d["haversine"], 1.0)

    bearing = np.arctan2(d["dlon"], d["dlat"])
    d["bearing_sin"] = np.sin(bearing)
    d["bearing_cos"] = np.cos(bearing)

    dow = d["date"].dt.dayofweek
    dom = d["date"].dt.day
    doy = d["date"].dt.dayofyear
    d["dow"] = dow
    d["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    d["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    d["is_weekend"] = (dow >= 5).astype(int)
    d["dom"] = dom
    d["is_month_end"] = d["date"].dt.is_month_end.astype(int)
    d["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    d["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    for eq in ("Dry Van", "Reefer", "Flatbed"):
        d[f"eq_{eq}"] = (d["equipment"] == eq).astype(int)

    return d[FEATURE_COLS], weight_medians, global_mi_median


def make_models(
    random_state: int = 42,
) -> tuple[HistGradientBoostingRegressor, ExtraTreesRegressor]:
    hgb = HistGradientBoostingRegressor(
        max_iter=800,
        learning_rate=0.03,
        max_leaf_nodes=127,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=random_state,
    )
    et = ExtraTreesRegressor(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=random_state,
    )
    return hgb, et


def evaluate_temporal_split(train_raw: pd.DataFrame) -> None:
    df = train_raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]

    tr_df = df[df["date"] < "2025-09-01"].copy()
    va_df = df[df["date"] >= "2025-09-01"].copy()

    tr_clean = tr_df[(tr_df["rpm"] >= 1.0) & (tr_df["rpm"] <= 4.0)].copy()
    va_clean_mask = (va_df["rpm"] >= 1.0) & (va_df["rpm"] <= 4.0)

    X_tr, w_meds, mi_med = build_features(tr_clean)
    X_va, _, _ = build_features(va_df, weight_medians=w_meds, global_mi_median=mi_med)

    hgb, et = make_models()
    hgb.fit(X_tr, tr_clean["rpm"].values)
    et.fit(X_tr, tr_clean["rpm"].values)

    pred_rpm = 0.70 * hgb.predict(X_va) + 0.30 * et.predict(X_va)
    pred_rate = pred_rpm * va_df["distance"].values
    y_true = va_df["posted_rate"].values

    mae_clean = mean_absolute_error(y_true[va_clean_mask], pred_rate[va_clean_mask])
    rmse_clean = root_mean_squared_error(y_true[va_clean_mask], pred_rate[va_clean_mask])
    mape_clean = (
        np.mean(
            np.abs((y_true[va_clean_mask] - pred_rate[va_clean_mask]) / y_true[va_clean_mask])
        )
        * 100.0
    )
    r2_clean = r2_score(y_true[va_clean_mask], pred_rate[va_clean_mask])
    mae_all = mean_absolute_error(y_true, pred_rate)

    print("=== Chronological Holdout Evaluation (Sep-Oct 2025) ===")
    print(f"Clean MAE  : ${mae_clean:.2f}")
    print(f"Clean RMSE : ${rmse_clean:.2f}")
    print(f"Clean MAPE : {mape_clean:.2f}%")
    print(f"Clean R2   : {r2_clean:.5f}")
    print(f"Full MAE   : ${mae_all:.2f} (including target outliers)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train freight rate model and generate predictions."
    )
    parser.add_argument("--train", default="data/train_test.csv")
    parser.add_argument("--val", default="data/validation.csv")
    parser.add_argument("--template", default="data/validation_predictions_template.csv")
    parser.add_argument("--december-inputs", default="data/december_chart_inputs.csv")
    parser.add_argument("--val-output", default="validation_predictions.csv")
    parser.add_argument("--december-output", default="december_predictions.csv")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    train_raw = pd.read_csv(args.train)
    val_raw = pd.read_csv(args.val)
    tmpl = pd.read_csv(args.template)
    dec_raw = pd.read_csv(args.december_inputs)

    train_raw["date"] = pd.to_datetime(train_raw["date"])
    val_raw["date"] = pd.to_datetime(val_raw["date"])
    dec_raw["date"] = pd.to_datetime(dec_raw["date"])

    if not args.skip_eval:
        evaluate_temporal_split(train_raw)

    train_raw["rpm"] = train_raw["posted_rate"] / train_raw["distance"]
    train_clean = train_raw[(train_raw["rpm"] >= 1.0) & (train_raw["rpm"] <= 4.0)].copy()

    X_full, w_meds, mi_med = build_features(train_clean)
    hgb_final, et_final = make_models()
    hgb_final.fit(X_full, train_clean["rpm"].values)
    et_final.fit(X_full, train_clean["rpm"].values)

    val_daily_mi = val_raw.groupby("date")["market_index"].median().to_dict()
    X_val, _, _ = build_features(
        val_raw, weight_medians=w_meds, global_mi_median=mi_med, daily_mi_map=val_daily_mi
    )
    val_pred_rpm = 0.70 * hgb_final.predict(X_val) + 0.30 * et_final.predict(X_val)
    val_pred_rate = np.round(val_pred_rpm * val_raw["distance"].values, 2)

    val_out = pd.DataFrame({"load_id": val_raw["load_id"].values, "predicted_rate": val_pred_rate})
    val_out = tmpl[["load_id"]].merge(val_out, on="load_id", how="left")
    Path(args.val_output).parent.mkdir(parents=True, exist_ok=True)
    val_out.to_csv(args.val_output, index=False)

    all_cities = (
        pd.concat(
            [
                train_raw[["pickup", "pickup_lat", "pickup_lon"]].rename(
                    columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
                ),
                val_raw[["pickup", "pickup_lat", "pickup_lon"]].rename(
                    columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
                ),
            ]
        )
        .drop_duplicates("city")
        .set_index("city")
    )

    dec_feat_df = dec_raw.copy()
    dec_feat_df["pickup_lat"] = dec_feat_df["pickup"].map(all_cities["lat"])
    dec_feat_df["pickup_lon"] = dec_feat_df["pickup"].map(all_cities["lon"])
    dec_feat_df["delivery_lat"] = dec_feat_df["delivery"].map(all_cities["lat"])
    dec_feat_df["delivery_lon"] = dec_feat_df["delivery"].map(all_cities["lon"])
    dec_feat_df["market_index"] = dec_feat_df["date"].map(val_daily_mi)

    X_dec, _, _ = build_features(
        dec_feat_df, weight_medians=w_meds, global_mi_median=mi_med, daily_mi_map=val_daily_mi
    )
    dec_pred_rpm = 0.70 * hgb_final.predict(X_dec) + 0.30 * et_final.predict(X_dec)
    dec_pred_rate = np.round(dec_pred_rpm * dec_feat_df["distance"].values, 2)

    dec_out = dec_raw.copy()
    dec_out["date"] = dec_out["date"].dt.strftime("%Y-%m-%d")
    dec_out["predicted_rate"] = dec_pred_rate
    Path(args.december_output).parent.mkdir(parents=True, exist_ok=True)
    dec_out.to_csv(args.december_output, index=False)

    print(f"Saved {len(val_out):,} validation predictions to {args.val_output}")
    print(f"Saved {len(dec_out):,} December predictions to {args.december_output}")


if __name__ == "__main__":
    main()