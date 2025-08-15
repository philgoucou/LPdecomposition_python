import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import t

from auxiliaries import data_prep_MP, FC_CR

warnings.filterwarnings("ignore", category=FutureWarning)

# ============== Helpers ==============
def to_dtindex(obj: pd.DataFrame | pd.Series):
    if isinstance(obj.index, pd.PeriodIndex):
        out = obj.copy()
        out.index = obj.index.to_timestamp(how="end")
        return out
    if not isinstance(obj.index, pd.DatetimeIndex):
        out = obj.copy()
        out.index = pd.to_datetime(obj.index)
        return out
    return obj

def add_constant_align(X_df: pd.DataFrame, ref_cols: pd.Index) -> pd.DataFrame:
    Xc = sm.add_constant(X_df, has_constant="add")
    for c in ref_cols:
        if c not in Xc.columns:
            Xc[c] = 0.0
    return Xc[ref_cols]


COLOR_BY_H = {24: "#1f77b4", 48: "#2ca02c", 60: "#000000"}  
def col_h(hh): return COLOR_BY_H.get(hh, "#9467bd")

# ============== Paramètres ==============
directory      = "."
save_plot      = True
plot_dir       = os.path.join(directory, "plot"); os.makedirs(plot_dir, exist_ok=True)

instr_slct     = "RRMP"
targets        = ["CPIAUCSL", "UNRATE"]
start_date_str = "earliest"
end_date_str   = "latest"

trans_infl     = "mom"
set_var_ols    = "S"
manual_var     = None
c              = 0
c_type         = [1, 2]
p              = 12
p_instr        = 12
h              = 60

do_decomp      = True
h_slct         = [24, 48, 60]
type_stderrors = "NW"
alpha          = 0.16

# ============== Main OLS ==============
print("--- Starting Linear Model (OLS) ---")

data = data_prep_MP(
    directory=directory, targets=targets, set_var=set_var_ols, manual_var=manual_var,
    instr_slct=instr_slct, trans_infl=trans_infl, p=p, p_instr=p_instr, h=h, c=c, c_type=c_type
)

# normalisation instrument
data["Z"] = data["Z"] / data["Z"].std()

dict_lp      = {"OLS": {}}
dict_weights = {"OLS": {}}
dict_contrib = {"OLS": {}}
dict_stat    = {"OLS": {}}
dict_pred    = {"OLS": {}}

for target_ii in targets:
    print(f"Processing OLS for target: {target_ii}")

    Ymat_full = data["Ymat"][[c for c in data["Ymat"].columns if c.startswith(target_ii)]].copy()

    Z_raw = data["Z"]
    if isinstance(Z_raw, pd.DataFrame):
        if instr_slct in Z_raw.columns:
            Z_df = Z_raw[[instr_slct]].copy()
        else:
            Z_df = Z_raw.iloc[:, [0]].copy()
            Z_df.columns = [instr_slct]
    else:
        Z_df = Z_raw.to_frame(name=instr_slct)

    X_full = pd.concat([Z_df, data["X"]], axis=1)


    Ymat_full = to_dtindex(Ymat_full)
    X_full    = to_dtindex(X_full)


    train_all   = pd.concat([Ymat_full, X_full], axis=1)
    first_valid = train_all.apply(lambda s: s.first_valid_index())
    last_valid  = train_all.apply(lambda s: s.last_valid_index())
    pos = pd.Series(train_all.index)
    def pos_of(idx): return (pos[pos == idx].index[0] if pd.notna(idx) else None)
    minpos = max([pos_of(i) for i in first_valid if i is not None])
    maxpos = min([pos_of(i) for i in last_valid  if i is not None])
    subset_idx = train_all.index[minpos:maxpos+1]

    if start_date_str != "earliest":
        subset_idx = subset_idx[subset_idx >= pd.to_datetime(start_date_str)]
    if end_date_str != "latest":
        subset_idx = subset_idx[subset_idx <= pd.to_datetime(end_date_str)]

    dates_train = pd.DatetimeIndex(subset_idx)

    split_dt = dates_train.max().to_period("M").to_timestamp(how="end")


    idx_test = X_full.index[(X_full.index > split_dt) & (~X_full.isna().any(axis=1))]


    X_train    = X_full.loc[dates_train]
    X_test     = X_full.loc[idx_test]
    Ymat_train = Ymat_full.loc[dates_train].copy()

    Ymat_train = Ymat_train.apply(np.cumsum, axis=1)


    X_lag_train  = sm.add_constant(X_train, has_constant="add")
    REF_COLS     = X_lag_train.columns
    X_test_const = add_constant_align(X_test, REF_COLS)

    B  = pd.DataFrame(np.nan, index=REF_COLS, columns=Ymat_train.columns)
    SE = B.copy()
    models_by_h = {}

    for hh_idx, hh_col in enumerate(Ymat_train.columns, start=1):
        Y = Ymat_train[hh_col]
        model = sm.OLS(Y, X_lag_train)
        if type_stderrors == "OLS":
            res = model.fit()
        else:
            res = model.fit(cov_type="HAC", cov_kwds={"maxlags": hh_idx, "use_correction": True})
        B[hh_col]  = res.params
        SE[hh_col] = res.bse
        models_by_h[hh_idx] = res

    dfree = len(dates_train) - len(REF_COLS)
    tcrit = t.ppf(1 - alpha/2, df=max(dfree, 1))
    irf    = B.loc[instr_slct].values
    irf_lo = irf - tcrit * SE.loc[instr_slct].values
    irf_up = irf + tcrit * SE.loc[instr_slct].values
    dict_lp["OLS"][target_ii] = pd.DataFrame(
        {"IRF": irf, "IRF_UP": irf_up, "IRF_LO": irf_lo},
        index=[f"h{i}" for i in range(1, h+1)]
    )

    if do_decomp:
        XtX_inv = np.linalg.inv(X_lag_train.T.values @ X_lag_train.values)
        X_tempered0 = X_lag_train.copy(); X_tempered0[instr_slct] = 0
        X_tempered1 = X_lag_train.copy(); X_tempered1[instr_slct] = 1

        X_tempered0.iloc[0, :] = X_tempered0.mean(axis=0)
        X_tempered1.iloc[0, :] = X_tempered1.mean(axis=0)
        avg0 = X_tempered0.iloc[[0], :].values
        avg1 = X_tempered1.iloc[[0], :].values

        def weights_for_rows(Xc: pd.DataFrame) -> pd.Series:
            Xr = Xc.values.T
            w0 = (avg1 @ XtX_inv @ Xr) - (avg0 @ XtX_inv @ Xr)  
            return pd.Series(w0.ravel(), index=Xc.index, dtype=float)

        w_train = weights_for_rows(X_lag_train)
        w_test  = weights_for_rows(X_test_const) if len(X_test_const) else pd.Series(dtype=float)


        all_index = pd.Index(list(dates_train) + list(idx_test))
        weights_all  = pd.DataFrame(index=all_index, columns=[f"h{i}" for i in h_slct], dtype=float)
        contrib_all  = pd.DataFrame(index=all_index, columns=[f"h{i}" for i in h_slct], dtype=float)
        contrib_tr   = pd.DataFrame(index=dates_train, columns=[f"h{i}" for i in h_slct], dtype=float)
        contrib_te   = pd.DataFrame(index=idx_test,    columns=[f"h{i}" for i in h_slct], dtype=float)

        for hh in h_slct:

            weights_all.loc[dates_train, f"h{hh}"] = w_train.values
            if len(w_test): weights_all.loc[idx_test, f"h{hh}"] = w_test.values


            y_h_tr = Ymat_train.iloc[:, hh-1]
            contrib_tr[f"h{hh}"] = w_train.loc[dates_train].values * y_h_tr.values
            contrib_all.loc[dates_train, f"h{hh}"] = contrib_tr[f"h{hh}"].values


            if len(idx_test):
                res_h = models_by_h[hh]
                yhat_te_h = res_h.predict(X_test_const)
                contrib_te[f"h{hh}"] = w_test.loc[idx_test].values * yhat_te_h.values
                contrib_all.loc[idx_test, f"h{hh}"] = contrib_te[f"h{hh}"].values

        contrib_cum_all = contrib_all.sort_index().cumsum(axis=0)

        dict_weights["OLS"][target_ii] = weights_all
        dict_contrib["OLS"][target_ii] = {
            "raw_train": contrib_tr, "raw_test": contrib_te,
            "raw_all": contrib_all, "cumsum_all": contrib_cum_all
        }


        k_prc = max(1, int(len(w_train) * 0.10))
        metric_w = FC_CR(weights_all.loc[dates_train, [f"h{i}" for i in h_slct]], k_prc)
        metric_c = FC_CR(contrib_tr, k_prc)
        dict_stat["OLS"][target_ii] = {"FC": pd.DataFrame({"weights": metric_w, "contrib": metric_c},
                                                          index=[f"h{i}" for i in h_slct])}

    # ---------- PLOTS ----------
    print(f"--- Plotting OLS Results: {target_ii} ---")

    # (1) IRF
    plt.figure(figsize=(12, 7))
    plot_df = dict_lp["OLS"][target_ii].copy()
    horizons = np.arange(1, h+1)
    plt.fill_between(horizons, plot_df["IRF_LO"], plot_df["IRF_UP"], color="0.85", alpha=0.7,
                     label=f"{int((1-alpha)*100)}% CI")
    plt.plot(horizons, plot_df["IRF"], color="black", lw=2, label="IRF")
    plt.axhline(0, color="black", lw=0.8, ls="--")
    for hh in h_slct:
        plt.scatter(hh, plot_df.loc[f"h{hh}", "IRF"], color=col_h(hh), s=80, zorder=5, label=f"h{hh}")
    plt.title(f"IRF {target_ii}", fontsize=18); plt.xlabel("Horizon"); plt.ylabel("")
    plt.legend(); plt.grid(True, ls=":", alpha=0.6)
    if save_plot: plt.savefig(os.path.join(plot_dir, f"IRF_OLS_{target_ii}.png"), dpi=160, bbox_inches="tight")
    plt.show()

    # (2) Cumulative Contributions
    plt.figure(figsize=(12, 7))
    ax = plt.gca()

    last_oos_idx = X_full.index[X_full.index > split_dt]
    x_right = (last_oos_idx.max() + pd.offsets.MonthEnd(1)) if len(last_oos_idx) else (split_dt + pd.offsets.MonthEnd(6))
    ax.set_xlim(X_full.index.min(), x_right)

    for hh in h_slct:
        color = col_h(hh)

        # --- Train ---
        y_h_tr = Ymat_train.iloc[:, hh-1]
        contrib_tr = w_train.loc[dates_train].values * y_h_tr.values
        cum_tr = pd.Series(contrib_tr, index=dates_train).cumsum()

        ax.plot(cum_tr.index, cum_tr.values, color=color, lw=2, label=f"h{hh} (train)")

        # --- Test ---
        if len(X_test_const) > 0:
            yhat_te_h = models_by_h[hh].predict(X_test_const)
            contrib_te = w_test.loc[idx_test].values * yhat_te_h.values
            cum_te = pd.Series(cum_te if 'cum_te' in locals() else None)  


            cum_te = pd.Series(contrib_te, index=idx_test).cumsum() + cum_tr.iloc[-1]

            ax.plot(cum_te.index, cum_te.values, color=color, lw=2, ls="--", label=f"h{hh} (test)")


    ax.axvspan(split_dt, x_right, color="0.95", alpha=0.8, label="OOS (predictions)")

    ax.set_title(f"Cumulative Contributions {target_ii}", fontsize=18)
    ax.set_xlabel("Date"); ax.set_ylabel("Cumulative Contribution")
    ax.grid(True, ls=":", alpha=0.6)


    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), ncol=2)

    if save_plot:
        plt.savefig(os.path.join(plot_dir, f"Contrib_Cum_OLS_{target_ii}.png"), dpi=160, bbox_inches="tight")
    plt.show()


    # (3) Weights
    plt.figure(figsize=(12, 7))
    w_all = (dict_weights["OLS"][target_ii] * 100).sort_index()
    for hh in h_slct:
        color = col_h(hh); colname = f"h{hh}"
        s_tr = w_all[colname].loc[:split_dt]
        plt.plot(s_tr.index, s_tr.values, color=color, lw=1.8, label=f"h{hh} (train)")
        s_te = w_all[colname].loc[w_all.index > split_dt]
        if len(s_te):
            plt.plot(s_te.index, s_te.values, color=color, lw=1.8, label=f"h{hh} (test)")
    plt.title(f"Proximity Weights: {target_ii}", fontsize=18)
    plt.xlabel("Date"); plt.ylabel("Weight (%)")
    plt.axhline(0, color="black", lw=0.8, ls="--")
    plt.legend(ncol=2); plt.grid(True, ls=":", alpha=0.6)
    if save_plot:
        plt.savefig(os.path.join(plot_dir, f"Weights_OLS_{target_ii}.png"), dpi=160, bbox_inches="tight")
    plt.show()

print("--- Done ---")
