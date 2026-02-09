import os
import argparse
import pandas as pd
import numpy as np
from dataclasses import dataclass
from tqdm import tqdm

# Define argparse
def parse_arguments():
    parser = argparse.ArgumentParser(description="Process the dataset for training, validation, and testing.")
    parser.add_argument('--data_dir', type=str, default='./data', help='directory containing the data')
    parser.add_argument('--train_date', type=str, default='2018-12-31', help='end date for training data') # CHANGED
    parser.add_argument('--valid_date', type=str, default='2020-12-31', help='end date for validation data') # CHANGED
    parser.add_argument('--test_date', type=str, default='2024-01-31', help='end date for test data') # CHANGED
    parser.add_argument('--seq_len', type=int, default=20, help='sequence length for processing')
    parser.add_argument('--norm_window', type=int, default=60, help='rolling window size for normalization (trading days)')
    return parser.parse_args()

# OLD CROSS-SECTIONAL NORMALIZATION (CREATES DATA LEAKAGE)
# def norm(df_tuple):
#     df = df_tuple[1]
#     mean = df.mean()
#     std = df.std()
#     df = (df-mean)/std 
#     return df
# def multi_normalize(df_list):
#     pool = multiprocessing.Pool()
#     results = pool.map(norm, df_list)
#     df = pd.concat(results)
#     pool.close()
#     pool.join()
#     return df

def normalize_time_series(dataset, feature_cols, window=60):
    """
    Normalize features using rolling window per stock (NO DATA LEAKAGE).
    Uses only PAST data for normalization - no same-day cross-sectional information.
    
    This prevents the model from learning to exploit same-day relative rankings,
    which creates unrealistically high backtest returns that don't translate to 
    real trading.
    
    Args:
        dataset: DataFrame with MultiIndex (datetime, instrument)
        feature_cols: List of columns to normalize
        window: Lookback window size (trading days)
    
    Returns:
        DataFrame with normalized features (label unchanged)
    """
    print(f"Applying time-series normalization with {window}-day rolling window...")
    print("This prevents cross-sectional information leakage.")
    
    # Reset index to enable groupby operations
    df = dataset.reset_index()
    
    # CRITICAL: Sort by instrument then datetime for correct rolling window
    print("Sorting data by instrument and datetime...")
    df = df.sort_values(['instrument', 'datetime'])
    
    # Normalize each feature using rolling statistics per stock
    print(f"Normalizing {len(feature_cols)} features...")
    for col in tqdm(feature_cols, desc="Normalizing features"):
        # Calculate rolling mean and std for each stock's history
        # This uses ONLY past data (expanding window up to 'window' size)
        # Use min_periods=2 to avoid std=0 when only 1 data point
        rolling_mean = df.groupby('instrument')[col].transform(
            lambda x: x.rolling(window=window, min_periods=2).mean()
        )
        rolling_std = df.groupby('instrument')[col].transform(
            lambda x: x.rolling(window=window, min_periods=2).std()
        )
        
        # Z-score normalization: (current - historical_mean) / historical_std
        # Handle edge cases:
        # - Add epsilon to avoid division by zero (constant values)
        # - Replace NaN with 0 (insufficient data at beginning)
        # - Clip extreme values to prevent gradient explosion
        normalized = (df[col] - rolling_mean) / (rolling_std + 1e-8)
        normalized = normalized.fillna(0)  # Fill NaN with 0 for first observations
        normalized = normalized.clip(-10, 10)  # Clip to prevent extreme values
        df[col] = normalized
    
    # Restore MultiIndex (datetime, instrument)
    df = df.set_index(['datetime', 'instrument'])
    
    print("Time-series normalization complete!")
    return df

args = parse_arguments()

if not os.path.exists(args.data_dir):
    os.makedirs(args.data_dir)

dataset = pd.read_pickle(os.path.join(args.data_dir,"usdataset.pkl"))
dataset.set_index(["datetime","instrument"],inplace=True)

# NEW: Time-series (lookback) normalization - prevents data leakage
feature_cols = [col for col in dataset.columns if col != 'label']
dataset = normalize_time_series(dataset, feature_cols, window=args.norm_window)

train_range = range(0,len(dataset.loc[dataset.index.get_level_values("datetime")<=pd.to_datetime(args.train_date)]))
valid_range = range(len(dataset.loc[dataset.index.get_level_values("datetime")<=pd.to_datetime(args.train_date)]),len(dataset.loc[dataset.index.get_level_values("datetime")<=pd.to_datetime(args.valid_date)]))
test_range = range(len(dataset.loc[dataset.index.get_level_values("datetime")<=pd.to_datetime(args.valid_date)]),len(dataset))


dataset.to_pickle(os.path.join(args.data_dir,"usdataset_norm2.pkl")) # generate new dataset with different normalisation


# CRITICAL FIX: Sort dates to ensure chronological order
date_list = sorted(list(dataset.index.get_level_values("datetime").unique()))

def get_index(index):
    """
    Get sequence indices for a given data point.
    Returns None if sequence cannot be formed (insufficient history or missing data).
    """
    sequence_length = args.seq_len
    date, stock = dataset.index[index]
    
    # Get the index position of the current date
    try:
        date_idx = date_list.index(date)
    except ValueError:
        return None
    
    # OLD LOGIC 
    # START OF OLD LOGIC
    if date>date_list[-sequence_length]:
        return None
    date_seq = range(date_list.index(date),date_list.index(date)+ sequence_length)
    # END OF OLD LOGIC

    # # The following Section is equivalent to the old logic Use LOOKBACK window [T-19 ... T]
    # # And ensure date_idx is sufficient
    # # START OF Section
    # if date_idx - sequence_length + 1 < 0:
    #     return None
    
    # # Create sequence of date indices
    # date_seq = range(date_idx - sequence_length + 1, date_idx + 1)
    # # END OF Section

    # Map back to dataset indices
    idx_list = [(date_list[i], stock) for i in date_seq]
    
    # Check existence
    if not all(i in dataset.index for i in idx_list):
        return None
    
    return np.stack([dataset.index.get_indexer(idx_list)])

def get_index_sequential(index_list, desc="Processing indices"):
    """
    Process indices sequentially with progress bar (single-threaded).
    Replaces the problematic multiprocessing approach.
    """
    results = []
    for index in tqdm(index_list, desc=desc):
        result = get_index(index)
        if result is not None:
            results.append(result)
    
    if len(results) == 0:
        raise ValueError(f"No valid sequences found for {desc}")
    
    return np.stack(results)

print("\nGenerating train indices...")
train_index = get_index_sequential([i for i in train_range], desc="Train sequences")
np.save(os.path.join(args.data_dir, "train_index.npy"), np.squeeze(train_index))
print(f"Saved {len(train_index)} train sequences")

print("\nGenerating validation indices...")
valid_index = get_index_sequential([i for i in valid_range], desc="Valid sequences")
np.save(os.path.join(args.data_dir, "valid_index.npy"), np.squeeze(valid_index))
print(f"Saved {len(valid_index)} validation sequences")

print("\nGenerating test indices...")
test_index = get_index_sequential([i for i in test_range], desc="Test sequences")
np.save(os.path.join(args.data_dir, "test_index.npy"), np.squeeze(test_index))
print(f"Saved {len(test_index)} test sequences")


print("Success!")

