
"""Shared feature engineering for Part B and the retention copilot."""

import pandas as pd


def add_recharge_features(subscribers, recharges, start_date, cutoff):
    """
    Add six-month recharge features to subscriber data.

    Shared by Part B model training and Part D retention scoring.
    """

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce",
    )

    start_date = pd.Timestamp(start_date)
    cutoff = pd.Timestamp(cutoff)

    recharges = recharges[
        recharges["recharge_date"].between(start_date, cutoff)
    ].copy()

    recharges["success_flag"] = (
        recharges["status"] == "success"
    ).astype(int)

    recharges["failed_flag"] = (
        recharges["status"] == "failed"
    ).astype(int)

    recharge_features = recharges.groupby("subscriber_id").agg(
        n_success_6m=("success_flag", "sum"),
        n_failed_6m=("failed_flag", "sum"),
    )

    last_success = (
        recharges[recharges["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )

    recharge_features = recharge_features.join(last_success)

    data = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
    )

    data["n_success_6m"] = (
        data["n_success_6m"].fillna(0).astype(int)
    )
    data["n_failed_6m"] = (
        data["n_failed_6m"].fillna(0).astype(int)
    )

    data["recency_days"] = (
        cutoff - data["last_success_date"]
    ).dt.days

    data = data.drop(columns=["last_success_date"])

    return data
