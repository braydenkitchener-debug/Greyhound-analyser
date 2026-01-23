"""
End-to-end pipeline that saves recommended bets and a transaction/backtest log.

Run locally:
python run_pipeline.py --data demo.csv --bankroll 1000

Outputs written to ./outputs/:
- recommended_bets.csv       : recommended bets with stake and EV
- backtest_log.csv           : transaction log of bets placed and bankroll evolution
- backtest_summary.json      : summary metrics of the simulated betting run
- stacked_model.joblib       : saved trained model (if training performed)
"""
import argparse
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime

from features import load_data, basic_features, split_by_race
from model import train_model, predict_proba, save_model
from betting import recommend_bets
from evaluate import backtest_fixed_stake

OUTPUT_DIR = "outputs"

def ensure_out_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_and_save(args):
    ensure_out_dir()
    df = load_data(args.data)
    train_df, test_df = split_by_race(df, test_size=args.test_size, seed=args.seed)
    X_train, y_train, train_meta = basic_features(train_df)
    X_test, y_test, test_meta = basic_features(test_df)

    # Ensure group ids for GroupKFold
    groups_train = train_meta["race_id"].values

    print(f"Training rows: {X_train.shape[0]}, Test rows: {X_test.shape[0]}")
    print("Training stacked model with group-aware CV and calibration...")
    model = train_model(X_train.values, y_train, groups=groups_train, calibrate=True, random_state=args.seed)
    save_model(model, args.model_out)
    print(f"Saved model to {args.model_out}")

    # Predict on test with per-race normalization
    race_ids_test = test_meta["race_id"].values
    probs = predict_proba(model, X_test.values, race_ids=race_ids_test, temperature=args.temperature)
    test_with_meta = test_df.reset_index(drop=True).copy()
    test_with_meta["model_prob"] = probs

    # Recommend bets
    recs = recommend_bets(
        test_with_meta[["race_id","dog_id","model_prob","bookmaker_odds"]],
        bankroll=args.bankroll,
        max_fraction=args.max_fraction,
        min_ev=args.min_ev,
        fractional_kelly=args.fractional_kelly
    )

    # Save recommended bets
    recs_path = os.path.join(OUTPUT_DIR, "recommended_bets.csv")
    recs.to_csv(recs_path, index=False)
    print(f"Saved recommended bets to {recs_path}")

    # Build transaction/backtest log using recommended bets and outcomes in test set
    if recs.empty:
        print("No recommended bets -> no transaction log generated.")
        summary = {
            "n_recommended_bets": 0,
            "total_profit": 0.0,
            "final_bankroll": args.bankroll,
            "roi": 0.0
        }
    else:
        # Merge recs with test metadata to get target and race_date, dog_name etc.
        merged = recs.merge(test_with_meta, on=["race_id","dog_id"], how="left", suffixes=("","_meta"))
        # Add useful columns and sort chronologically by race_date if available
        if "race_date" in test_with_meta.columns:
            merged = merged.merge(test_with_meta[["race_id","race_date"]].drop_duplicates(), on="race_id", how="left")
            merged["race_date"] = pd.to_datetime(merged["race_date"])
            merged = merged.sort_values(["race_date","race_id"])
        else:
            merged = merged.sort_values(["race_id"])

        # Simulate sequential staking and bankroll evolution
        bankroll = float(args.bankroll)
        rows = []
        for _, r in merged.iterrows():
            stake = float(r["stake"])
            odds = float(r["bookmaker_odds"])
            p = float(r["model_prob"])
            ev = float(r["ev_per_dollar"])
            # Find if the dog actually won in test set (target)
            # test_with_meta has the 'target' column in original test_df; ensure it's present
            target_row = test_with_meta[(test_with_meta["race_id"]==r["race_id"]) & (test_with_meta["dog_id"]==r["dog_id"])]
            win = False
            if not target_row.empty and "target" in target_row.columns:
                win = bool(int(target_row.iloc[0]["target"]) == 1)
            profit = (odds * stake - stake) if win else -stake
            bankroll += profit
            rows.append({
                "timestamp": datetime.utcnow().isoformat(),
                "race_id": r["race_id"],
                "race_date": r.get("race_date", ""),
                "dog_id": r["dog_id"],
                "model_prob": p,
                "bookmaker_odds": odds,
                "stake": stake,
                "ev_per_dollar": ev,
                "win": int(win),
                "profit": profit,
                "bankroll_after": bankroll
            })
        log_df = pd.DataFrame(rows)
        log_path = os.path.join(OUTPUT_DIR, "backtest_log.csv")
        log_df.to_csv(log_path, index=False)
        print(f"Saved transaction/backtest log to {log_path}")

        # Build summary metrics
        total_profit = log_df["profit"].sum()
        final_bankroll = bankroll
        n_bets = len(log_df)
        total_staked = log_df["stake"].sum()
        roi = total_profit / total_staked if total_staked > 0 else 0.0
        summary = {
            "n_recommended_bets": int(n_bets),
            "total_profit": float(total_profit),
            "final_bankroll": float(final_bankroll),
            "total_staked": float(total_staked),
            "roi": float(roi)
        }

    # Save summary
    summary_path = os.path.join(OUTPUT_DIR, "backtest_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Saved backtest summary to {summary_path}")

    # Also print a simple text summary to console
    print("Backtest summary:", summary)

def main(args):
    run_and_save(args)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--bankroll", type=float, default=1000.0)
    p.add_argument("--max_fraction", type=float, default=0.05)
    p.add_argument("--min_ev", type=float, default=0.02)
    p.add_argument("--stake", type=float, default=1.0)
    p.add_argument("--model_out", type=str, default="stacked_model.joblib")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--fractional_kelly", type=float, default=0.5)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    main(args)
