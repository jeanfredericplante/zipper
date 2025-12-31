import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import datetime

def high_pass(data, cutoff=0.5, fs=30, order=5):
    """
    Applies a high-pass filter to the data.

    Args:
        data: Input data array.
        cutoff: Cutoff frequency.
        fs: Sampling frequency.
        order: Order of the filter.

    Returns:
        Filtered data.
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    y = filtfilt(b, a, data)
    return y

def add_ma_aa_norm(df):
    """
    Adds norm features for magnetometer (ma) and accelerometer (aa).
    """
    df["ma"] = df.apply(lambda x: np.linalg.norm([x.mx,x.my,x.mz]),axis=1 )
    df["aa"] = df.apply(lambda x: np.linalg.norm([x.ax,x.ay,x.az]),axis=1 )
    return df

def process_csv(f, csv_path, i, all_csvs, keep_raw=False, apply_high_pass=True, offset_start=100, offset_end=300):
    """
    Processes a single CSV file.

    Args:
        f: Filename.
        csv_path: Path to the directory containing CSVs.
        i: Index of the file (used for episode ID).
        all_csvs: List of all CSV filenames (used to determine labels from filenames).
        keep_raw: Whether to keep raw sensor columns.
        apply_high_pass: Whether to apply high-pass filter.
        offset_start: Number of samples to clip from the start.
        offset_end: Number of samples to clip from the end.

    Returns:
        Processed DataFrame.
    """
    if len(f) == 0:
        print("needs filename")
        return None
    else:
        df_tmp = pd.read_csv(f"{csv_path}/{f}")
        df_tmp["episode"] = i

        def add_column_from_name(df, filename, key="open"):
            df[key] = 0
            if key in filename: df[key] = 1
            return df

        df_tmp = add_column_from_name(df_tmp, all_csvs[i], "open")
        df_tmp = add_column_from_name(df_tmp, all_csvs[i], "walking")

        if "tm" in df_tmp.columns:
            df_tmp.sort_values("tm", inplace=True)
            # Drop columns if they exist
            cols_to_drop = ['ma','aa','ta','tm']
            df_tmp.drop(columns=[c for c in cols_to_drop if c in df_tmp.columns], inplace=True)

        if apply_high_pass is True:
            for c in ['mx','my','mz','ax','ay','az']:
                if c in df_tmp.columns:
                    df_tmp[c] = high_pass(df_tmp[c])

        df_tmp = add_ma_aa_norm(df_tmp)

        if keep_raw is False:
            df_tmp.drop(columns=['mx','my','mz','ax','ay','az'], inplace=True)

        df_tmp = df_tmp[offset_start:-offset_end]
        time_idx = pd.date_range(start=datetime.datetime(2019, 1, 1), periods=df_tmp.index.size, freq='30ms')
        df_tmp = df_tmp.set_index(time_idx)
        return df_tmp

def create_training_with_fft(df_all, target, window_size=128, step_size=10, batch_list=[],
                             features=["aa","ax","ay","az"], fft_only=False,
                             remove_0_freq=True, add_fft=True, get_batchlist=False,
                             return_neg_freq=True, flatten=False):
    """
    Creates training data with FFT features.

    Args:
        df_all: Input DataFrame containing all episodes.
        target: Target column name.
        window_size: Size of the sliding window.
        step_size: Step size for the sliding window.
        batch_list: List of batches (episodes) to include.
        features: List of feature columns to use.
        fft_only: If True, only return FFT features.
        remove_0_freq: Whether to remove the 0 frequency component.
        add_fft: Whether to add FFT features.
        get_batchlist: Whether to return the list of batch IDs corresponding to samples.
        return_neg_freq: Whether to return negative frequencies.
        flatten: Whether to flatten the output arrays.

    Returns:
        X, Y arrays and optionally batch list.
    """
    x = [] ; y = [] ; blist = []
    if not batch_list: batch_list = df_all.batch.unique() # Assuming 'episode' column is renamed to 'batch' or used as batch

    # Check if 'batch' column exists, otherwise use 'episode'
    batch_col = 'batch' if 'batch' in df_all.columns else 'episode'

    for batch in batch_list:
        dftmp = df_all[df_all[batch_col]==batch]
        if 'ma' not in dftmp.columns:
             # Try to calculate or handle missing column if needed
             pass

        for i in range(0, len(dftmp)-window_size, step_size):
            dfsub = dftmp.iloc[i:i+window_size]
            feat_val = dfsub[features].values

            if remove_0_freq:
                feat_val_fft = (dfsub - dfsub.mean())[features].values
            else:
                feat_val_fft = feat_val

            n = len(feat_val_fft)
            fft_feat_val = np.abs(np.fft.fft(feat_val_fft.T)/n).T

            if not return_neg_freq:
                fft_feat_val = fft_feat_val[np.arange(int(n/2), dtype=int)]

            if add_fft:
                if fft_only:
                    if flatten: x.append(fft_feat_val.T.flatten())
                    else: x.append(fft_feat_val.T)
                else:
                    if flatten:x.append(np.hstack((feat_val.T.flatten(), fft_feat_val.T.flatten())))
                    else: x.append(np.vstack((feat_val.T, fft_feat_val.T)))
            else:
                if flatten: x.append(feat_val.T.flatten())
                else: x.append(feat_val.T)

            # Assuming target value is constant for the window
            y.append(dfsub[target].values[0])
            blist.append(batch)

    if get_batchlist: return np.array(x), np.array(y), blist
    else: return np.array(x), np.array(y)
