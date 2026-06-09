import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)


MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "-"}


@dataclass
class FileSpec:
    path: str
    required_columns: List[str]
    purpose: str


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def normalize_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace(list(MISSING_TOKENS), np.nan)
    return df


def profile_file(df: pd.DataFrame, spec: FileSpec) -> Dict[str, object]:
    columns = list(df.columns)
    missing_required = [c for c in spec.required_columns if c not in columns]
    missing_counts = df.isna().sum().to_dict()
    missing_ratio = (df.isna().mean()).round(6).to_dict()

    return {
        "file": spec.path,
        "purpose": spec.purpose,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": columns,
        "required_columns": spec.required_columns,
        "missing_required_columns": missing_required,
        "ready_for_analysis": len(missing_required) == 0,
        "missing_value_count_by_column": missing_counts,
        "missing_value_ratio_by_column": missing_ratio,
    }


def map_market_to_region(market: str) -> str:
    if not isinstance(market, str):
        return "Global"
    m = market.upper()
    if "EU" in m or "UK" in m:
        return "Europe"
    if "RGGI" in m or "CCA" in m or "CAL" in m or "WCI" in m:
        return "North America"
    if "CHN" in m or "SHANGHAI" in m or "SHENZHEN" in m or "HUBEI" in m or "ASIA" in m:
        return "Asia"
    return "Global"


def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    if "year" in out.columns:
        out["year"] = pd.to_numeric(out["year"], errors="coerce")
    else:
        out["year"] = out["date"].dt.year

    out = out.dropna(subset=["date", "market", "currency", "price"]).copy()
    out["year"] = out["year"].fillna(out["date"].dt.year).astype(int)
    out["region_key"] = out["market"].apply(map_market_to_region)

    out = out.sort_values(["market", "currency", "date"]).drop_duplicates(
        subset=["date", "market", "currency"], keep="last"
    )
    return out


def clean_temperature(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["year_month"] = pd.to_datetime(out["year_month"], format="%Y-%m", errors="coerce")
    out["temp_anomaly_c"] = pd.to_numeric(out["temp_anomaly_c"], errors="coerce")
    out["co2_ppm"] = pd.to_numeric(out["co2_ppm"], errors="coerce")
    out["region"] = out["region"].fillna("Global")
    out = out.dropna(subset=["year_month", "region", "temp_anomaly_c"]).copy()

    out = out.sort_values(["region", "year_month"])
    out["co2_ppm"] = out.groupby("region")["co2_ppm"].ffill().bfill()
    return out


def clean_energy_or_co2(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out = out.dropna(subset=["year", "region"]).copy()
    out["year"] = out["year"].astype(int)

    numeric_cols = out.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.sort_values(["region", "year"])
    out[numeric_cols] = out.groupby("region")[numeric_cols].ffill().bfill()
    return out


def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["region"] = out["region"].fillna("global")
    out["severity_score"] = pd.to_numeric(out["severity_score"], errors="coerce")
    for c in ["is_policy", "is_extreme_weather", "is_disaster"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    out = out.dropna(subset=["date", "region", "severity_score"])
    return out


def aggregate_temperature_features(temp_df: pd.DataFrame) -> pd.DataFrame:
    selected = temp_df[temp_df["region"].isin(["Global", "Europe", "North_America", "Asia"])].copy()
    selected["region"] = selected["region"].replace({"North_America": "North America"})
    pivot = selected.pivot_table(
        index="year_month",
        columns="region",
        values=["temp_anomaly_c", "co2_ppm"],
        aggfunc="mean",
    )
    pivot.columns = [f"{a}_{b}".lower().replace(" ", "_") for a, b in pivot.columns]
    pivot = pivot.reset_index()
    return pivot


def aggregate_year_region(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    keep_cols = [c for c in df.columns if c not in ["country", "iso3"]]
    grouped = df[keep_cols].groupby(["year", "region"], as_index=False).mean(numeric_only=True)
    rename_map = {c: f"{prefix}_{c}" for c in grouped.columns if c not in ["year", "region"]}
    grouped = grouped.rename(columns=rename_map)
    return grouped


def aggregate_events(events_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    global_events = events_df.copy()
    global_events["region"] = global_events["region"].str.lower()
    global_events = global_events[global_events["region"] == "global"]
    g = global_events.groupby("date", as_index=False).agg(
        event_count_global=("event_id", "count"),
        severity_sum_global=("severity_score", "sum"),
        policy_count_global=("is_policy", "sum"),
        extreme_count_global=("is_extreme_weather", "sum"),
        disaster_count_global=("is_disaster", "sum"),
    )

    regional = events_df.copy()
    regional["region"] = regional["region"].replace(
        {
            "global": "Global",
            "USA": "North America",
            "China": "Asia",
        }
    )
    r = regional.groupby(["date", "region"], as_index=False).agg(
        event_count_region=("event_id", "count"),
        severity_sum_region=("severity_score", "sum"),
        policy_count_region=("is_policy", "sum"),
        extreme_count_region=("is_extreme_weather", "sum"),
        disaster_count_region=("is_disaster", "sum"),
    )
    return g, r


def build_features(base_df: pd.DataFrame) -> pd.DataFrame:
    df = base_df.copy()
    df = df.sort_values(["market", "currency", "date"]).reset_index(drop=True)

    group_cols = ["market", "currency"]
    grp = df.groupby(group_cols, group_keys=False)

    for lag in [1, 2, 3, 5, 7, 14, 30]:
        df[f"price_lag_{lag}"] = grp["price"].shift(lag)

    df["price_diff_1"] = grp["price"].diff(1)
    df["price_return_1"] = grp["price"].pct_change(1)
    df["price_log_return_1"] = np.log(df["price"] / grp["price"].shift(1))

    for w in [7, 14, 30]:
        df[f"price_roll_mean_{w}"] = grp["price"].transform(lambda s: s.shift(1).rolling(w).mean())
        df[f"price_roll_std_{w}"] = grp["price"].transform(lambda s: s.shift(1).rolling(w).std())

    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)

    df["dow_sin"] = np.sin(2 * math.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * math.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * math.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * math.pi * df["month"] / 12)

    df["days_since_prev_obs"] = grp["date"].diff().dt.days

    # Event momentum features
    for c in [
        "event_count_global",
        "severity_sum_global",
        "policy_count_global",
        "event_count_region",
        "severity_sum_region",
    ]:
        if c in df.columns:
            df[f"{c}_roll7"] = df[c].rolling(7, min_periods=1).sum()
            df[f"{c}_roll30"] = df[c].rolling(30, min_periods=1).sum()

    return df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    medae = median_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    evs = explained_variance_score(y_true, y_pred)
    maxerr = max_error(y_true, y_pred)

    denom = np.where(np.abs(y_true) < 1e-8, np.nan, np.abs(y_true))
    mape = np.nanmean(np.abs((y_true - y_pred) / denom)) * 100.0
    wmape = (np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))) * 100.0 if np.sum(np.abs(y_true)) > 0 else np.nan

    smape_denom = (np.abs(y_true) + np.abs(y_pred))
    smape = np.nanmean(np.where(smape_denom == 0, np.nan, 2.0 * np.abs(y_true - y_pred) / smape_denom)) * 100.0

    if len(y_true) > 1:
        true_diff = np.diff(y_true)
        pred_diff = np.diff(y_pred)
        direction_acc = np.mean(np.sign(true_diff) == np.sign(pred_diff)) * 100.0
    else:
        direction_acc = np.nan

    return {
        "MSE": float(round(mse, 6)),
        "MAE": float(round(mae, 6)),
        "MedAE": float(round(medae, 6)),
        "RMSE": float(round(rmse, 6)),
        "MAPE": float(round(mape, 6)),
        "sMAPE": float(round(smape, 6)),
        "WMAPE": float(round(wmape, 6)),
        "R2": float(round(r2, 6)),
        "ExplainedVariance": float(round(evs, 6)),
        "MaxError": float(round(maxerr, 6)),
        "DirectionalAccuracyPct": float(round(direction_acc, 6)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end time-series regression pipeline")
    parser.add_argument("--project-dir", default="dataset", help="Directory containing CSV files")
    parser.add_argument("--out-report", default="pipeline_cleaning_report.json", help="Cleaning report JSON")
    parser.add_argument("--out-metrics", default="model_metrics.json", help="Model metrics JSON")
    parser.add_argument("--out-pred", default="predictions_80_20.csv", help="Prediction output CSV")
    parser.add_argument("--out-merged", default="merged_modeling_dataset.csv", help="Merged modeling data CSV")
    args = parser.parse_args()

    specs = [
        FileSpec("cleaned_carbon_prices.csv", ["date", "market", "currency", "price"], "target_daily_prices"),
        FileSpec("carbon_prices_daily.csv", ["date", "market", "currency", "price"], "fallback_target_daily_prices"),
        FileSpec("temperature_anomaly_monthly.csv", ["year_month", "region", "temp_anomaly_c"], "monthly_climate"),
        FileSpec("energy_mix_yearly.csv", ["year", "region", "fossil_total_pct", "renewables_total_pct"], "yearly_energy_mix"),
        FileSpec("co2_emissions_yearly.csv", ["year", "region", "co2_emissions_mt", "co2_per_capita_t"], "yearly_co2"),
        FileSpec("climate_events.csv", ["date", "region", "severity_score", "is_policy"], "event_signals"),
    ]

    loaded: Dict[str, pd.DataFrame] = {}
    reports = []
    missing_files = []

    project_dir = args.project_dir
    if not os.path.exists(project_dir):
        # Backward compatibility if user still keeps CSVs in project root.
        project_dir = "."

    for spec in specs:
        full = os.path.join(project_dir, spec.path)
        if not os.path.exists(full):
            missing_files.append(spec.path)
            continue
        df = pd.read_csv(full)
        df = normalize_columns(df)
        df = normalize_missing(df)
        loaded[spec.path] = df
        reports.append(profile_file(df, spec))

    # Choose target file preference: cleaned first, raw second.
    target_key = "cleaned_carbon_prices.csv" if "cleaned_carbon_prices.csv" in loaded else "carbon_prices_daily.csv"
    if target_key not in loaded:
        raise FileNotFoundError("No target price file found: cleaned_carbon_prices.csv or carbon_prices_daily.csv")

    required_for_model = [
        "temperature_anomaly_monthly.csv",
        "energy_mix_yearly.csv",
        "co2_emissions_yearly.csv",
        "climate_events.csv",
    ]
    for f in required_for_model:
        if f not in loaded:
            raise FileNotFoundError(f"Required feature file missing: {f}")

    prices = clean_prices(loaded[target_key])
    temp = clean_temperature(loaded["temperature_anomaly_monthly.csv"])
    energy = clean_energy_or_co2(loaded["energy_mix_yearly.csv"])
    co2 = clean_energy_or_co2(loaded["co2_emissions_yearly.csv"])
    events = clean_events(loaded["climate_events.csv"])

    temp_feat = aggregate_temperature_features(temp)
    energy_feat = aggregate_year_region(energy, prefix="energy")
    co2_feat = aggregate_year_region(co2, prefix="co2")
    events_global, events_region = aggregate_events(events)

    model_df = prices.copy()
    model_df["year_month"] = model_df["date"].dt.to_period("M").dt.to_timestamp()

    # Merge monthly global/regional climate features.
    model_df = model_df.merge(temp_feat, on="year_month", how="left")

    # Merge yearly regional features based on market-derived region.
    model_df = model_df.merge(energy_feat, left_on=["year", "region_key"], right_on=["year", "region"], how="left")
    model_df = model_df.drop(columns=["region"], errors="ignore")
    model_df = model_df.merge(co2_feat, left_on=["year", "region_key"], right_on=["year", "region"], how="left")
    model_df = model_df.drop(columns=["region"], errors="ignore")

    # Merge event signals.
    model_df = model_df.merge(events_global, on="date", how="left")
    model_df = model_df.merge(
        events_region,
        left_on=["date", "region_key"],
        right_on=["date", "region"],
        how="left",
    )
    model_df = model_df.drop(columns=["region"], errors="ignore")

    event_cols = [
        "event_count_global",
        "severity_sum_global",
        "policy_count_global",
        "extreme_count_global",
        "disaster_count_global",
        "event_count_region",
        "severity_sum_region",
        "policy_count_region",
        "extreme_count_region",
        "disaster_count_region",
    ]
    for c in event_cols:
        if c in model_df.columns:
            model_df[c] = model_df[c].fillna(0)

    # Forward-fill slower frequency features to daily rows.
    slow_cols = [c for c in model_df.columns if c.startswith("temp_anomaly_c_") or c.startswith("co2_ppm_")]
    slow_cols += [c for c in model_df.columns if c.startswith("energy_") or c.startswith("co2_")]
    slow_cols = list(dict.fromkeys(slow_cols))
    model_df = model_df.sort_values(["market", "currency", "date"])
    if slow_cols:
        model_df[slow_cols] = model_df.groupby(["market", "currency"])[slow_cols].ffill().bfill()

    feat_df = build_features(model_df)

    # Drop rows with NA from lag/rolling generation and unresolved joins.
    feat_df = feat_df.dropna().reset_index(drop=True)
    feat_df = feat_df.sort_values("date").reset_index(drop=True)

    cutoff = int(len(feat_df) * 0.8)
    train_df = feat_df.iloc[:cutoff].copy()
    test_df = feat_df.iloc[cutoff:].copy()

    y_train = train_df["price"].values
    y_test = test_df["price"].values

    exclude_cols = {
        "price",
        "date",
        "year_month",
        "region_key",
        "description",
        "event_id",
    }
    feature_cols = [c for c in feat_df.columns if c not in exclude_cols]

    x_train = pd.get_dummies(train_df[feature_cols], columns=["market", "currency"], drop_first=False)
    x_test = pd.get_dummies(test_df[feature_cols], columns=["market", "currency"], drop_first=False)
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0)

    model = RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        n_jobs=-1,
        max_depth=14,
        min_samples_leaf=2,
    )
    model.fit(x_train, y_train)
    pred_train = model.predict(x_train)
    pred_test = model.predict(x_test)

    metrics = {
        "split": {
            "train_ratio": 0.8,
            "test_ratio": 0.2,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_start": str(train_df["date"].min().date()),
            "train_end": str(train_df["date"].max().date()),
            "test_start": str(test_df["date"].min().date()),
            "test_end": str(test_df["date"].max().date()),
        },
        "train_metrics": compute_metrics(y_train, pred_train),
        "test_metrics": compute_metrics(y_test, pred_test),
    }

    pred_out = pd.concat(
        [
            train_df[["date", "market", "currency", "price"]].assign(predicted_price=pred_train, split="train"),
            test_df[["date", "market", "currency", "price"]].assign(predicted_price=pred_test, split="test"),
        ],
        axis=0,
        ignore_index=True,
    ).rename(columns={"price": "actual_price"})

    integration_assessment = {
        "detected_csv_files": sorted([f for f in os.listdir(project_dir) if f.lower().endswith(".csv")]),
        "integration_needed": True,
        "reason": "Model uses multiple feature sources with daily/monthly/yearly granularity.",
        "target_file_used": target_key,
        "data_dir_used": project_dir,
        "missing_optional_files": missing_files,
    }

    cleaning_report = {
        "file_checks": reports,
        "integration_assessment": integration_assessment,
        "post_clean_shapes": {
            "prices": list(prices.shape),
            "temperature": list(temp.shape),
            "energy_mix": list(energy.shape),
            "co2_emissions": list(co2.shape),
            "climate_events": list(events.shape),
            "merged_for_model": list(model_df.shape),
            "feature_dataset": list(feat_df.shape),
        },
    }

    model_df.to_csv(os.path.join(".", args.out_merged), index=False)
    pred_out.to_csv(os.path.join(".", args.out_pred), index=False)

    with open(os.path.join(".", args.out_metrics), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    with open(os.path.join(".", args.out_report), "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, ensure_ascii=False, indent=2)

    print("Pipeline finished successfully.")
    print(f"Cleaning report: {args.out_report}")
    print(f"Metrics: {args.out_metrics}")
    print(f"Predictions: {args.out_pred}")
    print(f"Merged modeling dataset: {args.out_merged}")


if __name__ == "__main__":
    main()
