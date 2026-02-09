"""
Backtest Fee & Turnover Analyser
================================

Analyses backtest CSV files to extract:
  - Final cumulative returns (with and without fees)
  - Daily fee costs and implied portfolio turnover
  - The fee reduction factor and whether it matches the theoretical prediction

Supports two CSV formats:
  1. Single-file format: one CSV contains both 'Cumulative_Returns' (with fee)
     and 'Cumulative_ReturnsNoFee' columns. The 'return_rate' column holds the
     with-fee daily return. The no-fee daily return is reverse-engineered from
     the cumulative no-fee column.

  2. Paired-file format: separate CSVs for fee and no-fee backtests, each with
     'Cumulative_Returns' and 'return_rate' columns. These are matched by name.

Usage:
    # Analyse all CSVs in a directory (auto-detects format)
    python analyse_backtest.py Other_model_backtest_results/model_1/

    # Analyse specific files
    python analyse_backtest.py file1.csv file2.csv

    # Analyse paired files from different directories
    python analyse_backtest.py best_models/backtests/ new_backtest_by_run_backtest_only/

    # Analyse only a specific date range (cumulative returns recomputed)
    python analyse_backtest.py --start 2023-01-01 --end 2024-06-30 file.csv

    # Open-ended: from a start date to the end of available data
    python analyse_backtest.py --start 2022-06-01 best_models/backtests/
"""

import argparse
import os
import sys
import glob
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Core analysis for a single backtest file that contains BOTH fee and no-fee
# data (i.e. has a 'Cumulative_ReturnsNoFee' column).
# ---------------------------------------------------------------------------
def analyse_single_file(path: str, start_date=None, end_date=None) -> dict | None:
    """
    Analyse a backtest CSV that has both fee and no-fee data in one file.

    Expected columns:
      - 'Cumulative_Returns':       cumulative return WITH fees applied
      - 'Cumulative_ReturnsNoFee':  cumulative return WITHOUT fees
      - 'return_rate':              daily return WITH fees (profit - fee_cost)
      - 'Drawdown':                 drawdown series (not used here)

    The no-fee daily returns are not stored directly — we recover them from
    the cumulative no-fee column:
        nofee_daily[0] = CumulativeNoFee[0] - 1.0
        nofee_daily[t] = CumulativeNoFee[t] / CumulativeNoFee[t-1] - 1

    The daily fee cost is then:
        fee_cost[t] = nofee_daily[t] - return_rate[t]

    And the implied turnover (number of stocks changed) is:
        turnover[t] = fee_cost[t] / fee_rate
    where fee_rate = 0.0015 (per the backtest code in utils_2.py).

    Parameters
    ----------
    path : str
        Path to the backtest CSV file.
    start_date : str or None
        If provided, only include trading days >= this date (YYYY-MM-DD).
    end_date : str or None
        If provided, only include trading days <= this date (YYYY-MM-DD).

    Returns
    -------
    dict or None
        Analysis results, or None if the date filter leaves no data.

    IMPORTANT: When a date filter is active, the stored Cumulative_Returns
    column cannot be used directly because it reflects compounding from
    day 0 of the full backtest, not from our start_date. Instead, we
    recompute cumulative returns as prod(1 + daily_return) over the
    filtered window. Similarly for no-fee cumulatives.

    The no-fee daily return recovery (from the cumulative no-fee column)
    MUST be performed on the full unsliced data because the formula
    nofee_daily[t] = cum[t] / cum[t-1] - 1 requires consecutive rows.
    After recovery, we store the daily returns in the DataFrame, then
    apply the date filter, then recompute cumulatives.
    """
    df = pd.read_csv(path, index_col=0)

    # Parse the index as datetime so we can filter by date range.
    df.index = pd.to_datetime(df.index)

    has_nofee = "Cumulative_ReturnsNoFee" in df.columns

    # --- Step 1: recover no-fee daily returns BEFORE any slicing ----------
    # The cumulative no-fee column is a running product from day 0.
    # To get per-day returns we need consecutive rows, so this must
    # happen on the full (unfiltered) DataFrame.
    if has_nofee:
        nofee_cum_full = df["Cumulative_ReturnsNoFee"].values
        nofee_daily_full = np.empty(len(nofee_cum_full))
        # Day 0: cumulative started at an implicit 1.0
        nofee_daily_full[0] = nofee_cum_full[0] - 1.0
        for i in range(1, len(nofee_cum_full)):
            nofee_daily_full[i] = (
                nofee_cum_full[i] / nofee_cum_full[i - 1] - 1
            )
        # Store in the DataFrame so it survives the upcoming slice.
        df["_nofee_daily"] = nofee_daily_full

    # --- Step 2: validate return_rate on the FULL data --------------------
    # This sanity check only makes sense on the unfiltered data.
    full_cum_fee = df["Cumulative_Returns"].iloc[-1]
    full_cum_reconstructed = np.prod(1 + df["return_rate"].values)
    return_rate_matches = np.isclose(
        full_cum_reconstructed, full_cum_fee, atol=1e-4
    )

    # --- Step 3: apply the date filter ------------------------------------
    date_filtered = start_date is not None or end_date is not None
    if start_date is not None:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date is not None:
        df = df[df.index <= pd.to_datetime(end_date)]

    if len(df) == 0:
        print(f"\u26a0\ufe0f  No data in date range for {path}")
        return None

    result = {
        "file": os.path.basename(path),
        "n_days": len(df),
        "date_start": str(df.index[0].date()),
        "date_end": str(df.index[-1].date()),
        "date_filtered": date_filtered,
        "return_rate_matches": return_rate_matches,
    }

    # --- Step 4: recompute cumulative returns from daily returns -----------
    # After slicing, we compound the daily returns ourselves. This gives
    # the correct cumulative return for the sub-period starting at 1.0.
    fee_daily = df["return_rate"].values
    cum_fee = np.prod(1 + fee_daily)
    result["cum_fee"] = cum_fee

    if not has_nofee:
        result["cum_nofee"] = None
        result["has_nofee"] = False
        return result

    result["has_nofee"] = True

    # Extract the pre-computed no-fee daily returns for the filtered range.
    nofee_daily = df["_nofee_daily"].values
    cum_nofee = np.prod(1 + nofee_daily)
    result["cum_nofee"] = cum_nofee

    # Daily fee cost = (no-fee daily return) - (with-fee daily return).
    # This is always >= 0 (fees only subtract from returns).
    daily_fee_cost = nofee_daily - fee_daily

    # Implied turnover: the backtest (utils_2.py line 147) computes
    #   fee_cost = (num_new_stocks / portfolio_size) * fee_rate
    # with fee_rate = 0.0015 and portfolio_size = 10.
    # So: num_new_stocks = fee_cost / 0.0015 * 10,
    #     or turnover_fraction = fee_cost / 0.0015.
    FEE_RATE = 0.0015
    PORTFOLIO_SIZE = 10
    implied_turnover_frac = daily_fee_cost / FEE_RATE
    implied_turnover_stocks = implied_turnover_frac * PORTFOLIO_SIZE

    result["mean_daily_fee"] = daily_fee_cost.mean()
    result["median_daily_fee"] = np.median(daily_fee_cost)
    result["max_daily_fee"] = daily_fee_cost.max()
    result["days_zero_fee"] = int((np.abs(daily_fee_cost) < 1e-10).sum())
    result["days_nonzero_fee"] = int((np.abs(daily_fee_cost) >= 1e-10).sum())

    result["mean_turnover_stocks"] = implied_turnover_stocks.mean()
    result["median_turnover_stocks"] = np.median(implied_turnover_stocks)
    result["max_turnover_stocks"] = implied_turnover_stocks.max()

    # Percentile distribution of turnover
    result["turnover_pctiles"] = {
        p: np.percentile(implied_turnover_stocks, p)
        for p in [0, 10, 25, 50, 75, 90, 100]
    }

    # Fee reduction factor: (with-fee cumulative) / (no-fee cumulative)
    result["ratio_fee_nofee"] = cum_fee / cum_nofee if cum_nofee != 0 else float("nan")

    # Theoretical ratio: if fee_cost is constant at its mean every day,
    # the reduction factor is (1 - mean_fee)^N.
    # This should match the actual ratio closely (by the argument that
    # variance of fee has negligible effect on the product — confirmed
    # by the Monte Carlo simulation).
    result["expected_ratio"] = (1 - daily_fee_cost.mean()) ** len(df)

    # Check for the utils.py fee bug (fee and no-fee are identical)
    result["fee_bug"] = np.allclose(fee_daily, nofee_daily)

    return result


# ---------------------------------------------------------------------------
# Core analysis for PAIRED files (separate fee / no-fee CSVs).
# ---------------------------------------------------------------------------
def analyse_paired_files(fee_path: str, nofee_path: str,
                         start_date=None, end_date=None) -> dict | None:
    """
    Analyse two matched backtest CSVs: one with fees, one without.

    Both files have 'Cumulative_Returns' and 'return_rate' columns.
    The fee file's return_rate includes fee deductions; the no-fee
    file's return_rate does not.

    Parameters
    ----------
    fee_path : str
        Path to the with-fee backtest CSV.
    nofee_path : str
        Path to the no-fee backtest CSV.
    start_date : str or None
        If provided, only include trading days >= this date (YYYY-MM-DD).
    end_date : str or None
        If provided, only include trading days <= this date (YYYY-MM-DD).

    Returns
    -------
    dict or None
        Analysis results, or None if the date filter leaves no data.

    IMPORTANT: For paired files, both fee and no-fee CSVs store daily
    returns in 'return_rate', so we can safely slice by date and then
    recompute cumulative returns from the daily values.
    """
    fee_df = pd.read_csv(fee_path, index_col=0)
    nofee_df = pd.read_csv(nofee_path, index_col=0)

    # Parse indices as datetime for filtering.
    fee_df.index = pd.to_datetime(fee_df.index)
    nofee_df.index = pd.to_datetime(nofee_df.index)

    # Validate return_rate on the full (unfiltered) data.
    full_cum_fee = fee_df["Cumulative_Returns"].iloc[-1]
    full_cum_reconstructed = np.prod(1 + fee_df["return_rate"].values)
    return_rate_matches = np.isclose(
        full_cum_reconstructed, full_cum_fee, atol=1e-4
    )

    # Apply date filter to BOTH DataFrames.
    date_filtered = start_date is not None or end_date is not None
    if start_date is not None:
        fee_df = fee_df[fee_df.index >= pd.to_datetime(start_date)]
        nofee_df = nofee_df[nofee_df.index >= pd.to_datetime(start_date)]
    if end_date is not None:
        fee_df = fee_df[fee_df.index <= pd.to_datetime(end_date)]
        nofee_df = nofee_df[nofee_df.index <= pd.to_datetime(end_date)]

    if len(fee_df) == 0 or len(nofee_df) == 0:
        print(f"\u26a0\ufe0f  No data in date range for {fee_path}")
        return None

    result = {
        "file": os.path.basename(fee_path).replace("_fee", ""),
        "n_days": len(fee_df),
        "date_start": str(fee_df.index[0].date()),
        "date_end": str(fee_df.index[-1].date()),
        "date_filtered": date_filtered,
        "has_nofee": True,
        "return_rate_matches": return_rate_matches,
    }

    fee_daily = fee_df["return_rate"].values
    nofee_daily = nofee_df["return_rate"].values

    # Recompute cumulatives from daily returns. This is correct for both
    # full and date-filtered ranges (starts at an implicit 1.0).
    result["cum_fee"] = np.prod(1 + fee_daily)
    result["cum_nofee"] = np.prod(1 + nofee_daily)

    daily_fee_cost = nofee_daily - fee_daily

    FEE_RATE = 0.0015
    PORTFOLIO_SIZE = 10
    implied_turnover_stocks = (daily_fee_cost / FEE_RATE) * PORTFOLIO_SIZE

    result["mean_daily_fee"] = daily_fee_cost.mean()
    result["median_daily_fee"] = np.median(daily_fee_cost)
    result["max_daily_fee"] = daily_fee_cost.max()
    result["days_zero_fee"] = int((np.abs(daily_fee_cost) < 1e-10).sum())
    result["days_nonzero_fee"] = int((np.abs(daily_fee_cost) >= 1e-10).sum())

    result["mean_turnover_stocks"] = implied_turnover_stocks.mean()
    result["median_turnover_stocks"] = np.median(implied_turnover_stocks)
    result["max_turnover_stocks"] = implied_turnover_stocks.max()

    result["turnover_pctiles"] = {
        p: np.percentile(implied_turnover_stocks, p)
        for p in [0, 10, 25, 50, 75, 90, 100]
    }

    result["ratio_fee_nofee"] = (
        result["cum_fee"] / result["cum_nofee"]
        if result["cum_nofee"] != 0
        else float("nan")
    )
    result["expected_ratio"] = (1 - daily_fee_cost.mean()) ** len(fee_df)
    result["fee_bug"] = np.allclose(fee_daily, nofee_daily)

    return result


# ---------------------------------------------------------------------------
# Pretty-print a result dict.
# ---------------------------------------------------------------------------
def print_result(r: dict):
    print(f"\n{'=' * 70}")
    print(f"  {r['file']}")
    print(f"{'=' * 70}")
    print(f"  Trading days:  {r['n_days']}")
    print(f"  Date range:    {r['date_start']}  →  {r['date_end']}")
    print(f"  return_rate matches Cumulative_Returns: {r['return_rate_matches']}")
    print(f"\n  Cumulative return (with fee):    {r['cum_fee']:.6f}")

    if not r["has_nofee"]:
        print(f"  ⚠️  No no-fee data available in this file.")
        return

    print(f"  Cumulative return (no fee):      {r['cum_nofee']:.6f}")

    if r["fee_bug"]:
        print(f"  ⚠️  FEE AND NO-FEE ARE IDENTICAL — utils.py fee bug detected")
        return

    print(f"\n  --- Daily Fee Cost ---")
    print(f"  Mean:   {r['mean_daily_fee']:.8f}")
    print(f"  Median: {r['median_daily_fee']:.8f}")
    print(f"  Max:    {r['max_daily_fee']:.8f}")
    print(f"  Days with zero fee:    {r['days_zero_fee']}")
    print(f"  Days with nonzero fee: {r['days_nonzero_fee']}")

    print(f"\n  --- Implied Turnover (stocks changed per day out of 10) ---")
    print(f"  Mean:   {r['mean_turnover_stocks']:.2f}")
    print(f"  Median: {r['median_turnover_stocks']:.1f}")
    print(f"  Max:    {r['max_turnover_stocks']:.1f}")
    for pct, val in r["turnover_pctiles"].items():
        print(f"    {pct:>3}th pct: {val:.1f}")

    print(f"\n  --- Fee Reduction Factor ---")
    print(f"  Actual ratio  (fee / nofee):     {r['ratio_fee_nofee']:.6f}")
    print(f"  Expected ratio (1 - mean_f)^N:   {r['expected_ratio']:.6f}")


# ---------------------------------------------------------------------------
# Directory scanner: finds all backtest CSVs and auto-detects format.
# ---------------------------------------------------------------------------
def scan_directory(dirpath: str, start_date=None, end_date=None) -> list[dict]:
    """
    Scan a directory for backtest CSVs.

    If files follow the paired naming convention (e.g. 'Model_backtest_fee.csv'
    and 'Model_backtest_no_fee.csv'), they are analysed as pairs.

    Otherwise, each CSV is analysed as a single file (expecting both fee and
    no-fee columns inside).

    Parameters
    ----------
    dirpath : str
        Directory to scan for CSV files.
    start_date : str or None
        Passed through to analysis functions.
    end_date : str or None
        Passed through to analysis functions.
    """
    results = []
    csvs = sorted(glob.glob(os.path.join(dirpath, "*.csv")))

    # Try to find paired files: look for *_fee.csv / *_no_fee.csv patterns
    fee_files = [f for f in csvs if "_fee" in os.path.basename(f) and "_no_fee" not in os.path.basename(f)]
    nofee_files = [f for f in csvs if "_no_fee" in os.path.basename(f)]

    paired = set()
    for fee_f in fee_files:
        # Construct expected no-fee counterpart
        nofee_f = fee_f.replace("_fee", "_no_fee")
        if nofee_f in nofee_files:
            r = analyse_paired_files(fee_f, nofee_f, start_date, end_date)
            if r is not None:
                results.append(r)
            paired.add(fee_f)
            paired.add(nofee_f)

    # Remaining CSVs: analyse as single files
    for csv_path in csvs:
        if csv_path in paired:
            continue
        basename = os.path.basename(csv_path)
        # Skip summary files
        if "summary" in basename or "baseline_results" in basename:
            continue
        r = analyse_single_file(csv_path, start_date, end_date)
        if r is not None:
            results.append(r)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Backtest Fee & Turnover Analyser",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Each path can be a CSV file or a directory of CSVs.\n"
            "\n"
            "Examples:\n"
            "  python analyse_backtest.py Other_model_backtest_results/model_1/\n"
            "  python analyse_backtest.py --start 2023-01-01 --end 2024-06-30 file.csv\n"
            "  python analyse_backtest.py --start 2022-06-01 best_models/backtests/\n"
        ),
    )
    parser.add_argument(
        "paths", nargs="+",
        help="CSV files or directories to analyse",
    )
    parser.add_argument(
        "--start", type=str, default=None,
        help=(
            "Start date (inclusive) in YYYY-MM-DD format. "
            "Only trading days on or after this date are included. "
            "Cumulative returns are recomputed over the sub-period."
        ),
    )
    parser.add_argument(
        "--end", type=str, default=None,
        help=(
            "End date (inclusive) in YYYY-MM-DD format. "
            "Only trading days on or before this date are included. "
            "Cumulative returns are recomputed over the sub-period."
        ),
    )
    args = parser.parse_args()

    # Validate date formats early so we fail fast with a clear message.
    for label, val in [("--start", args.start), ("--end", args.end)]:
        if val is not None:
            try:
                pd.to_datetime(val)
            except (ValueError, pd.errors.ParserError):
                parser.error(
                    f"{label} '{val}' is not a valid date (use YYYY-MM-DD)"
                )

    all_results = []

    for path in args.paths:
        if os.path.isdir(path):
            all_results.extend(
                scan_directory(path, args.start, args.end)
            )
        elif os.path.isfile(path):
            r = analyse_single_file(path, args.start, args.end)
            if r is not None:
                all_results.append(r)
        else:
            print(f"\u26a0\ufe0f  Path not found: {path}")

    if not all_results:
        print("No results to display.")
        sys.exit(0)

    # Show date filter info once at the top if active.
    if args.start or args.end:
        start_str = args.start or "(beginning)"
        end_str = args.end or "(end)"
        print(f"\nDate filter active: {start_str}  \u2192  {end_str}")
        print("Cumulative returns are RECOMPUTED over this sub-period.")

    for r in all_results:
        print_result(r)

    # Print summary table
    print(f"\n\n{'=' * 70}")
    print("SUMMARY TABLE")
    print(f"{'=' * 70}")
    print(
        f"{'File':<40} {'Days':>5} {'NoFee':>8} {'Fee':>8} "
        f"{'Ratio':>7} {'Turnover':>10}"
    )
    print("-" * 82)
    for r in all_results:
        nofee_str = (
            f"{r['cum_nofee']:.4f}"
            if r.get("cum_nofee") is not None
            else "N/A"
        )
        turn_str = (
            f"{r['mean_turnover_stocks']:.1f}/10"
            if "mean_turnover_stocks" in r
            else "N/A"
        )
        ratio_str = (
            f"{r['ratio_fee_nofee']:.4f}"
            if "ratio_fee_nofee" in r
            else "N/A"
        )
        print(
            f"{r['file']:<40} {r['n_days']:>5} {nofee_str:>8} "
            f"{r['cum_fee']:>8.4f} {ratio_str:>7} {turn_str:>10}"
        )


if __name__ == "__main__":
    main()
