"""IJF Revision 8: matched log-VIX robustness, no changes to original results.

Run in the repository's stage6 directory:
  python run_log_vix.py --linear-only
  python run_log_vix.py --workers 2
Optional: --horizons 1 5 10 22 (default), --families garch gjr egarch
The default symmetric GARCH comparisons mirror Tables 3 and 4: HAR current;
Ridge and LSTM current and 21-lag alternatives. All ten paired seeds are used.
Outputs are separate under stage6/results/log_vix/. Never overwrite level forecasts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed

# Keep BLAS and PyTorch workers from competing for all system cores.
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import sklearn
import scipy
from sklearn.linear_model import LinearRegression, Ridge
import s6lib as S

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HORIZONS = (1, 5, 10, 22)
SEEDS = tuple(range(10))
L = 21
SPEC = "exp_t"
ALPHAS = np.logspace(-4, 4, 40)
FAMILIES = ("garch", "gjr", "egarch")
METHODS = ("exp", "smearing")
SPLITS = ("train", "val", "test")


def load_saved_frame(root, families):
    """Reconstruct horizon-matched features from the archived Stage 4/6 fits.
    The symmetric expected-variance recursion is the same as garch_family.py.
    No model is re-estimated; no future returns are read into a feature.
    """
    root = Path(root)
    v = pd.read_csv(root / "stage2/data/raw/stage2_final.csv", parse_dates=["Date"])[["Date", "VIX"]]
    f4 = pd.read_csv(root / "stage4/data/stage4_garch_features.csv", parse_dates=["Date"])
    df = v.merge(f4[["Date", f"garchvol1_{SPEC}", f"garchvol22_{SPEC}"]],
                 on="Date", how="inner", validate="one_to_one").sort_values("Date").reset_index(drop=True)
    assert len(df) == 3680 and df.Date.is_monotonic_increasing and df.Date.is_unique
    assert (df.VIX > 0).all()
    pp = pd.read_csv(root / "stage4/data/stage4_param_paths.csv", parse_dates=["Date"])
    pp = pp[pp.spec == SPEC].sort_values("Date").reset_index(drop=True)
    assert np.array_equal(pp.Date.to_numpy(), df.Date.to_numpy()), "Stage 4 dates differ."
    path = np.empty((len(df), max(HORIZONS)))
    path[:, 0] = pp.sig_1d.to_numpy() ** 2
    om, phi = pp.omega.to_numpy(), pp.persistence.to_numpy()
    for k in range(1, path.shape[1]):
        path[:, k] = om + phi * path[:, k - 1]
    for h in HORIZONS:
        vals = np.sqrt(252 / h * path[:, :h].sum(axis=1))
        if h in (1, 22):
            stored = df[f"garchvol{h}_{SPEC}"].to_numpy()
            assert np.max(np.abs(vals - stored)) < 1e-6, f"GARCH h={h} reconstruction differs."
            vals = stored  # Use exact stored series as in Stage 6.
        df[S.gcol("garch", SPEC, h)] = vals
    for family in families:
        if family == "garch":
            continue
        a = pd.read_csv(root / f"stage6/data/stage6_asym_fits/{family}_{SPEC}.csv", parse_dates=["Date", "win_end"])
        a = a.sort_values("Date").reset_index(drop=True)
        assert np.array_equal(a.Date.to_numpy(), df.Date.to_numpy())
        assert (a.win_end <= a.Date).all()
        for h in HORIZONS:
            df[S.gcol(family, SPEC, h)] = a[f"gv{h}"].to_numpy()
    df = df.drop(columns=[f"garchvol1_{SPEC}", f"garchvol22_{SPEC}"])
    assert np.isfinite(df.drop(columns="Date").to_numpy()).all()
    return df


def make_design(df, h):
    """Use the original level design for dates/splits and its log-input twin."""
    levels = S.Design(df, L, h)
    log_frame = df.copy()
    log_frame["VIX"] = np.log(log_frame["VIX"])
    logs = S.Design(log_frame, L, h)
    for k in SPLITS:
        assert np.array_equal(levels.origin[levels.sl[k]], logs.origin[logs.sl[k]])
        assert np.array_equal(levels.target_date[levels.sl[k]], logs.target_date[logs.sl[k]])
        np.testing.assert_allclose(np.exp(logs.yv[k]), levels.yv[k], rtol=1e-12)
    expected_test = {1:528, 5:524, 10:518, 22:504}[h]
    assert levels.sizes()["test"] == expected_test
    return levels, logs


def retransformation(d, val_log, test_log):
    """Two pre-specified retransforms. Validation residuals only for smearing.
    exp is also the approach of the original Stage 3 log-VIX sensitivity.
    A global smearing factor estimates an unconditional multiplicative correction;
    it is not a claim of conditional unbiasedness under heteroskedasticity.
    """
    val_log, test_log = np.asarray(val_log), np.asarray(test_log)
    assert val_log.shape == d.yv["val"].shape and test_log.shape == d.yv["test"].shape
    assert np.isfinite(val_log).all() and np.isfinite(test_log).all()
    factor = float(np.mean(np.exp(d.yv["val"] - val_log)))
    out = {"exp": np.exp(test_log), "smearing": factor * np.exp(test_log)}
    assert np.isfinite(factor) and factor > 0 and all(np.isfinite(p).all() for p in out.values())
    return out, factor


def fit_har(d, col=None):
    X = {k: S.har_features(d.X[d.sl[k]]) for k in SPLITS}
    if col:
        _, raw = d.garch(col)
        X = {k: np.column_stack([X[k], raw[d.sl[k]][:, -1]]) for k in SPLITS}
    m = LinearRegression().fit(X["train"], d.yv["train"])
    return m.predict(X["val"]), m.predict(X["test"]), None


def fit_ridge(d, col=None, spec=None):
    X = {k: d.Xs[k] for k in SPLITS}
    if col:
        G, _ = d.garch(col)
        X = {k: np.hstack([X[k], G[k][:, -1:] if spec == "current" else G[k]]) for k in SPLITS}
    # Match the Stage 3 log-Ridge tuning rule: validation RMSE in VIX levels
    # after simple exponentiation; smearing is a separate, fixed sensitivity.
    best = None
    val_y = np.exp(d.yv["val"])
    for alpha in ALPHAS:
        m = Ridge(alpha=alpha).fit(X["train"], d.ys["train"])
        v = d.unscale(m.predict(X["val"]))
        score = S.rmse(np.exp(v), val_y)
        if best is None or score < best[0]:
            best = (score, float(alpha), m, v)
    _, alpha, m, v = best
    return v, d.unscale(m.predict(X["test"])), alpha


def compare(y, base, aug, h):
    eb, ea = base-y, aug-y
    rb, ra = S.rmse(base,y), S.rmse(aug,y)
    mb, ma = float(np.mean(np.abs(eb))), float(np.mean(np.abs(ea)))
    dm2,p2 = S.dm_test(ea, eb, h=h, power=2)
    dm1,p1 = S.dm_test(ea, eb, h=h, power=1)
    return {"baseline_rmse":rb,"augmented_rmse":ra,"delta_rmse_pct":100*(ra/rb-1),
            "baseline_mae":mb,"augmented_mae":ma,"delta_mae_pct":100*(ma/mb-1),
            "dm_squared":dm2,"p_squared":p2,"dm_absolute":dm1,"p_absolute":p1}


def record(rows, forecasts, h, model, family, input_set, method, dl, base, aug,
           smear_base, smear_aug, alpha_base=None, alpha_aug=None, n_seeds=0):
    y=dl.yv["test"]
    common={"h":h,"model":model,"family":family.upper(),"input":input_set,"retransform":method}
    rows.append({**common,"n_test":len(y),"n_seeds":n_seeds,
                 "baseline_alpha":alpha_base,"augmented_alpha":alpha_aug,
                 "baseline_smear":smear_base,"augmented_smear":smear_aug,
                 **compare(y,base,aug,h)})
    forecasts.append(pd.DataFrame({**common,"origin":dl.origin[dl.sl["test"]],
                         "target_date":dl.target_date[dl.sl["test"]],
                         "actual_vix":y,"baseline_forecast":base,"augmented_forecast":aug}))


def write_outputs(out, rows, preds, seed_rows, meta):
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"stage6_8_log_vix_comparisons.csv",index=False,encoding="utf-8")
    pd.concat(preds,ignore_index=True).to_csv(out/"stage6_8_log_vix_forecasts.csv",index=False,encoding="utf-8")
    if seed_rows:
        pd.DataFrame(seed_rows).to_csv(out/"stage6_8_log_vix_lstm_seeds.csv",index=False,encoding="utf-8")
    (out/"stage6_8_log_vix_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


# Workers use the original Stage 6 trainer with the log-target design.
_WORKER_DESIGNS = {}
_WORKER_CACHE = None

def init_worker(root, horizons, families, cache):
    import torch
    torch.set_num_threads(1)
    global _WORKER_DESIGNS, _WORKER_CACHE
    df=load_saved_frame(root,families)
    _WORKER_DESIGNS={h:make_design(df,h)[1] for h in horizons}
    _WORKER_CACHE=Path(cache)


def network_job(job):
    h, family, input_set, seed = job
    d = _WORKER_DESIGNS[h]
    path = _WORKER_CACHE / f"H{h}_{family}_{input_set}_s{seed}.npz"
    if path.exists():
        with np.load(path) as a:
            return job, a["val"], a["test"], int(a["stopped"])
    G=None
    if family != "none":
        G,_=d.garch(S.gcol(family,SPEC,h))
        if input_set=="current":
            # Exactly the original Stage 6 parsimonious LSTM presentation.
            G={k: np.repeat(g[:,-1:],L,axis=1) for k,g in G.items()}
    r=S.lstm_run(d,G,seed,epochs=300,patience=25,lr=1e-3,batch=64)
    val,test=np.asarray(r["val_pred"]),np.asarray(r["test_pred"])
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,val=val,test=test,stopped=r["stopped"])
    tmp.replace(path)
    return job,val,test,int(r["stopped"])


def cache_signature(df):
    import torch
    digest=hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(df,index=False).to_numpy().tobytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(S.__file__).read_bytes())
    digest.update(torch.__version__.encode())
    return digest.hexdigest()[:24]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear-only",action="store_true")
    parser.add_argument("--horizons",type=int,nargs="+",choices=HORIZONS,default=list(HORIZONS))
    parser.add_argument("--families",nargs="+",choices=FAMILIES,default=["garch"])
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--out",type=Path,default=HERE/"results/log_vix")
    args=parser.parse_args()
    hs=tuple(dict.fromkeys(args.horizons)); fams=tuple(dict.fromkeys(args.families))
    if args.workers<1: parser.error("--workers must be >=1")
    # Different experiment scopes have separate summaries: no stale seed files or mixed results.
    mode="linear" if args.linear_only else "full"
    out=args.out/("_".join(["h"+"-".join(map(str,hs)),"-".join(fams),mode]))
    df=load_saved_frame(ROOT,fams)
    designs={h:make_design(df,h) for h in hs}
    meta={"status":"linear complete; LSTM not run" if args.linear_only else "linear complete; LSTM pending",
          "horizons":list(hs),"families":list(fams),"lookback":L,"specification":SPEC,
          "paired_lstm_seeds":list(SEEDS),"completed_lstm_jobs":0,
          "split":"original Stage 6 chronological 70/15/15 with L-1+h embargo",
          "target_and_vix_inputs":"natural log; GARCH in original annualised volatility units",
          "retransformation":"exp and validation-only residual smearing; smearing not conditional bias guarantee",
          "ridge_tuning":"validation RMSE in VIX levels using exp, as in Stage 3 log robustness",
          "lstm_tuning":"original Stage 6 architecture; validation log MSE early stopping; per-seed level forecasts then ensemble",
          "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
          "scipy":scipy.__version__,"sklearn":sklearn.__version__}
    rows=[]; forecasts=[]; seed_rows=[]
    for h,(dl,d) in designs.items():
        print("Horizon",h,"split",dl.sizes(),flush=True)
        for model in ("HAR","Ridge"):
            fit=fit_har if model=="HAR" else fit_ridge
            v,t,a=fit(d)
            base,sb=retransformation(d,v,t)
            for fam in fams:
                col=S.gcol(fam,SPEC,h)
                for input_set in (["current"] if model=="HAR" else ["current","21_lags"]):
                    vv,tt,aa=fit(d,col) if model=="HAR" else fit(d,col,input_set)
                    aug,sa=retransformation(d,vv,tt)
                    for method in METHODS:
                        record(rows,forecasts,h,model,fam,input_set,method,dl,base[method],aug[method],sb,sa,a,aa)
    write_outputs(out,rows,forecasts,seed_rows,meta)
    if args.linear_only:
        print(pd.DataFrame(rows).query("retransform == 'smearing'")[["h","model","family","input","baseline_rmse","augmented_rmse","delta_rmse_pct","p_squared"]].to_string(index=False))
        print("Saved linear-only results:",out,flush=True); return
    import torch
    meta["torch"]=torch.__version__
    cache=args.out/"cache"/cache_signature(df)
    cache.mkdir(parents=True,exist_ok=True)
    jobs=[(h,"none","none",seed) for h in hs for seed in SEEDS]
    jobs += [(h,fam,inp,seed) for h in hs for fam in fams for inp in ("current","21_lags") for seed in SEEDS]
    outputs={}
    print(f"Training or loading {len(jobs)} log-VIX networks (seeds 0–9; workers={args.workers})",flush=True)
    if args.workers==1:
        init_worker(ROOT,hs,fams,cache)
        it=map(network_job,jobs)
        for i,(job,v,t,stopped) in enumerate(it,1):
            outputs[job]=(v,t,stopped)
            print(f"[{i}/{len(jobs)}] {job} epoch {stopped}",flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,
                                 initargs=(ROOT,hs,fams,cache)) as pool:
            pending=[pool.submit(network_job,j) for j in jobs]
            for i,f in enumerate(as_completed(pending),1):
                job,v,t,stopped=f.result(); outputs[job]=(v,t,stopped)
                print(f"[{i}/{len(jobs)}] {job} epoch {stopped}",flush=True)
    assert len(outputs)==len(jobs)
    for h,(dl,d) in designs.items():
        cached={}
        def pair(fam,inp,seed):
            key=(h,fam,inp,seed)
            if key not in cached:
                v,t,stopped=outputs[key]; pp,factor=retransformation(d,v,t)
                cached[key]=(pp,factor,stopped)
            return cached[key]
        bases=[pair("none","none",seed) for seed in SEEDS]
        for fam in fams:
            for inp in ("current","21_lags"):
                augs=[pair(fam,inp,seed) for seed in SEEDS]
                for method in METHODS:
                    # Back-transform each seed forecast before averaging in VIX points.
                    bp=np.mean([x[0][method] for x in bases],axis=0)
                    ap=np.mean([x[0][method] for x in augs],axis=0)
                    record(rows,forecasts,h,"LSTM",fam,inp,method,dl,bp,ap,
                           float(np.mean([x[1] for x in bases])),float(np.mean([x[1] for x in augs])),n_seeds=len(SEEDS))
                    for seed,b,a in zip(SEEDS,bases,augs):
                        seed_rows.append({"h":h,"family":fam.upper(),"input":inp,"retransform":method,
                                          "seed":seed,"baseline_smear":b[1],"augmented_smear":a[1],
                                          "baseline_stopped":b[2],"augmented_stopped":a[2],
                                          **compare(dl.yv["test"],b[0][method],a[0][method],h)})
    meta["status"]="complete";meta["completed_lstm_jobs"]=len(outputs)
    write_outputs(out,rows,forecasts,seed_rows,meta)
    print(pd.DataFrame(rows).query("retransform == 'smearing'")[["h","model","family","input","baseline_rmse","augmented_rmse","delta_rmse_pct","p_squared"]].to_string(index=False))
    print("Saved full results:",out,flush=True)

if __name__=="__main__":
    main()
