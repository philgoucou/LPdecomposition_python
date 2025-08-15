import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
import statsmodels.api as sm
from scipy.stats import t
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

def block_sampler(X, sampling_rate, block_size, num_tree, idx_pos=None):
    if idx_pos is None:
        idx_pos = []

    inbag_list = []
    num_samples = X.shape[0]
    num_groups = int(np.ceil(num_samples / block_size))

    for _ in range(num_tree):
        sample_index = np.arange(num_samples)
        groups = np.sort(np.random.choice(np.arange(num_groups), size=num_samples, replace=True))
        exp_random_vars = np.random.exponential(scale=1, size=num_groups) + 0.1
        rando_vec = exp_random_vars[groups]

        if len(idx_pos) > 0:
            pos_sample_true = groups[idx_pos]
            pos_train = []
            pos_sample = list(np.unique(pos_sample_true))
            target_pos_train_len = int((len(pos_sample_true) * sampling_rate) - block_size / 2)

            while len(pos_train) < target_pos_train_len and pos_sample:
                take_pos = np.random.choice(pos_sample)
                pos_train.extend(np.repeat(take_pos, np.sum(pos_sample_true == take_pos)))
                pos_sample.remove(take_pos)

            pos_val = [g for g in pos_sample_true if g not in np.unique(pos_train)]
            rando_vec[np.isin(groups, np.unique(pos_train))] += np.abs(np.max(rando_vec))
            rando_vec[np.isin(groups, np.unique(pos_val))] -= np.abs(np.max(rando_vec))

        quantile_val = np.quantile(rando_vec, 1 - sampling_rate)
        chosen_ones_indices = np.where(rando_vec > quantile_val)[0]

        inbag_j = np.zeros(num_samples, dtype=int)
        inbag_j[chosen_ones_indices] = 1
        inbag_list.append(inbag_j)

    return {'inbag1': inbag_list, 'inbag2': inbag_list}


def FC_CR(mat, k):
    if isinstance(mat, pd.DataFrame):
        mat = mat.values
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)

    result = []
    for col_idx in range(mat.shape[1]):
        x = mat[:, col_idx]
        x_clean = x[~np.isnan(x)]
        if len(x_clean) == 0:
            result.append(np.nan)
            continue
        sorted_abs_x = np.sort(np.abs(x_clean))[::-1]
        top_k_sum = np.sum(sorted_abs_x[:int(k)])
        total_sum = np.sum(np.abs(x_clean))
        result.append(top_k_sum / total_sum if total_sum > 0 else 0.0)
    return np.array(result)


def data_transform_func(data, T_code, freq, nhor):

    if freq == "monthly":
        n_freq = 12
    else:
        n_freq = 4

    transformed_cols = []
    for col, code in T_code.items():
        series = data[col]
        if code == 1:
            transformed_series = series
        elif code == 2:
            transformed_series = series.diff()
        elif code == 3:
            transformed_series = series.diff().diff()
        elif code == 4:
            transformed_series = np.log(series) * 100
        elif code == 5:  # mom
            transformed_series = np.log(series).diff() * 100
        elif code == 50:  # yoy
            transformed_series = (np.log(series) - np.log(series).shift(n_freq)) * 100
        elif code == 6:
            transformed_series = np.log(series).diff().diff() * 100
        elif code == 60:  # SW
            log_series = np.log(series)
            series_h = (log_series - log_series.shift(nhor)) * (n_freq / nhor)
            series_1 = (log_series - log_series.shift(1)) * n_freq
            transformed_series = series_h - series_1.shift(nhor)
        else:
            transformed_series = series  # Default to no transformation

        transformed_series.name = col
        transformed_cols.append(transformed_series)

    return pd.concat(transformed_cols, axis=1)

def create_leads(df, num_leads):
    lead_cols = []
    for col in df.columns:
        for i in range(num_leads + 1):
            s = df[col].shift(-i)
            s.name = f"{col}_f{i + 1}"
            lead_cols.append(s)
    return pd.concat(lead_cols, axis=1)


def data_prep_MP(directory, targets, set_var, manual_var, instr_slct, trans_infl, p, p_instr, h, c, c_type):

    shocks_raw_df = pd.read_excel(f'{directory}/RRMP_shock.xlsx', sheet_name='shocks', names=["date", "RRMP"],
                                  engine='openpyxl')
    shocks_raw_df['date'] = pd.to_datetime(shocks_raw_df['date'])
    shocks_raw_df = shocks_raw_df.set_index('date')
    SHKraw = shocks_raw_df[instr_slct]

    rawdata = pd.read_csv(f'{directory}/current_monthly.csv')
    trans_row = rawdata.iloc[0]
    data_rows = rawdata.iloc[1:].copy()
    data_rows['sasdate'] = pd.to_datetime(data_rows['sasdate'])
    data_rows = data_rows.set_index('sasdate')
    set_L = [col for col in rawdata.columns if col != "sasdate"]
    trans_code_sugg = trans_row[set_L].astype(int).to_dict()
    data_df = data_rows[set_L].astype(float)

    if trans_infl == "yoy":
        trans_code_sugg["CPIAUCSL"] = 50
    elif trans_infl == "mom":
        trans_code_sugg["CPIAUCSL"] = 5
    elif trans_infl == "SW":
        trans_code_sugg["CPIAUCSL"] = 60

    Xraw = data_transform_func(data_df, trans_code_sugg, freq="monthly", nhor=0)
    Xraw = Xraw.loc['1961-01-01':]

    if set_var == "S":
        set_final_candidate = ["CPIAUCSL", "UNRATE", "INDPRO", "FEDFUNDS", "S.P.500"]
    elif set_var == "manual":
        set_final_candidate = manual_var
    else:
        set_final_candidate = []

    set_final = list(np.unique(targets + set_final_candidate))
    set_final = [var for var in set_final if var in Xraw.columns]

    Xfinal = Xraw[set_final]

    common_index = Xfinal.index.intersection(SHKraw.index)
    Xfinal = Xfinal.loc[common_index].dropna()
    SHKraw = SHKraw.loc[Xfinal.index]

    lag_cols = []
    for col in Xfinal.columns:
        for i in range(p):
            s = Xfinal[col].shift(i + 1)
            s.name = f'{col}_l{i}'
            lag_cols.append(s)
    X_lags = pd.concat(lag_cols, axis=1)

    if p_instr > 0:
        shk_lag_cols = []
        for i in range(p_instr):
            s = SHKraw.shift(i + 1)
            s.name = f'{instr_slct}_l{i}'
            shk_lag_cols.append(s)
        SHK_lags = pd.concat(shk_lag_cols, axis=1)
        X = pd.concat([X_lags, SHK_lags], axis=1)
    else:
        X = X_lags

    if c > 0:
        for order in c_type:
            X[f'trend_{order}'] = np.arange(1, len(X) + 1) ** order

    Ymat = create_leads(Xfinal[targets], h - 1)
    Z = SHKraw.to_frame(name=instr_slct)

    final_data = pd.concat([Z, Ymat, X], axis=1).dropna()

    Z_final = final_data[[instr_slct]]
    ymat_cols = [col for col in final_data.columns if '_f' in col]
    Ymat_final = final_data[ymat_cols]
    X_final = final_data.drop(columns=[instr_slct] + ymat_cols)
    # *** FIX ENDS HERE ***

    return {'Z': Z_final, 'Ymat': Ymat_final, 'X': X_final, 'set.final': set_final, 'dates.final': final_data.index}



