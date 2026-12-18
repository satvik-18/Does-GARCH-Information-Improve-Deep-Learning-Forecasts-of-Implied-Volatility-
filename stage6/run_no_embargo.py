"""IJF Revision 9: no-embargo sensitivity for the existing linear models.

Run: python stage6/run_no_embargo.py
Uses the original Stage 6 data, horizon-matched expanding Student-t GARCH family,
21-value window and model fits. The training block, train-only scaling, model
specifications, grid and chronological boundaries are unchanged. The only
design change is retaining the first L-1+h validation and test observations.
No original data/results are overwritten. No neural network is retrained.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import Ridge

from run_log_vix import load_saved_frame, compare, HORIZONS, FAMILIES, SPEC, L, ROOT, HERE
import s6lib as S


def remove_embargo(d):
    """A sensitivity design only: the original windows and training stats survive.
    Unlike the main specification, earlier-block targets may be dated after an
    early later-block forecast origin when h > 1. Report this explicitly.
    """
    n = len(d.X)
    i_tr, i_va = int(.70*n), int(.85*n)
    emb = d.L-1+d.H
    assert d.sl["train"].stop==i_tr
    assert d.sl["val"].start==i_tr+emb and d.sl["val"].stop==i_va
    assert d.sl["test"].start==i_va+emb
    r=copy.copy(d)
    r.sl={"train":d.sl["train"],"val":slice(i_tr,i_va),"test":slice(i_va,None)}
    r.Xs={k:(r.X[s]-r.mu)/r.sd for k,s in r.sl.items()}
    r.yv={k:r.y[s] for k,s in r.sl.items()}
    r.ys={k:(r.y[s]-r.mu)/r.sd for k,s in r.sl.items()}
    r.rw=r.X[r.sl["test"],-1]
    np.testing.assert_array_equal(r.Xs["train"],d.Xs["train"])
    np.testing.assert_array_equal(r.yv["train"],d.yv["train"])
    assert r.sizes()["val"]-d.sizes()["val"]==emb
    assert r.sizes()["test"]-d.sizes()["test"]==emb
    assert np.array_equal(r.target_date[r.sl["test"]][emb:],d.target_date[d.sl["test"]])
    return r


def fit_suite(d, cols):
    # Compatible with both the original and final Stage 6 s6lib. Its original
    # HAR/Ridge suite contains the baseline, HAR+current and Ridge+21-lag fits.
    r=S.linear_suite(d, cols)
    # The final Stage 6 parsimonious Ridge uses exactly one separately scaled
    # current GARCH value and the same validation-RMSE penalty grid.
    for col in cols:
        Gs,_=d.garch(col)
        F={k:np.hstack([d.Xs[k],Gs[k][:,-1:]]) for k in d.Xs}
        alpha,val,model=S.fit_ridge(d,F["train"],F["val"])
        r[f"Ridge+Gt|{col}"]={"pred":d.unscale(model.predict(F["test"])),
                                 "alpha":alpha,"val":val}
        control=Ridge(alpha=alpha).fit(d.Xs["train"],d.ys["train"])
        r[f"Ridge(a)Gt|{col}"]={"pred":d.unscale(control.predict(d.Xs["test"])),
                                   "alpha":alpha}
    return r


def record(rows, predictions, d, idx, mode, family, model, input_set, base, aug, control):
    y=d.yv["test"][idx]
    b=np.asarray(base["pred"])[idx]; a=np.asarray(aug["pred"])[idx]
    origin=d.origin[d.sl["test"]][idx]; dates=d.target_date[d.sl["test"]][idx]
    last_val_target=d.target_date[d.sl["val"]][-1]
    common={"h":d.H,"model":model,"family":family.upper(),"input":input_set,"evaluation":mode}
    ctrl_metrics={}
    c=None
    if control is not None:
        c=np.asarray(control["pred"])[idx]
        ctrl_metrics={f"same_alpha_control_{k}":v for k,v in compare(y,c,a,d.H).items()}
    rows.append({**common,"n_test":len(y),"baseline_alpha":base.get("alpha"),
                 "augmented_alpha":aug.get("alpha"),
                 "test_first_origin":str(pd.Timestamp(origin[0]).date()),
                 "test_first_target":str(pd.Timestamp(dates[0]).date()),
                 "test_last_target":str(pd.Timestamp(dates[-1]).date()),
                 "test_origins_before_last_val_target":int((origin<last_val_target).sum()),
                 **compare(y,b,a,d.H),**ctrl_metrics})
    predictions.append(pd.DataFrame({**common,"origin":origin,"target_date":dates,
                                     "actual_vix":y,"baseline_forecast":b,"augmented_forecast":a,
                                     "same_alpha_control_forecast":c if c is not None else np.nan}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results/no_embargo")
    args=parser.parse_args()
    df=load_saved_frame(ROOT,FAMILIES)
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    rows=[]; preds=[]; split_rows=[]
    for h in HORIZONS:
        main_design=S.Design(df,L,h)
        no=remove_embargo(main_design)
        col_names=[S.gcol(fam,SPEC,h) for fam in FAMILIES]
        fit_main=fit_suite(main_design,col_names)
        fit_no=fit_suite(no,col_names)
        common_slice=slice(L-1+h,None)
        # HAR is not tuned; unchanged training block means its predictions
        # on the common dates must match the original exactly.
        for key in ["HAR"]+[f"HAR+G|{c}" for c in col_names]:
            np.testing.assert_allclose(fit_main[key]["pred"],fit_no[key]["pred"][common_slice],atol=1e-11,rtol=1e-11)
        for name,d in [("embargo",main_design),("no_embargo",no)]:
            last_train_target=d.target_date[d.sl["train"]][-1]
            last_val_target=d.target_date[d.sl["val"]][-1]
            vo=d.origin[d.sl["val"]]; to=d.origin[d.sl["test"]]
            split_rows.append({"h":h,"design":name,**d.sizes(),
              "val_origins_before_last_train_target":int((vo<last_train_target).sum()),
              "test_origins_before_last_val_target":int((to<last_val_target).sum()),
              "train_last_target":str(pd.Timestamp(last_train_target).date()),
              "val_first_origin":str(pd.Timestamp(vo[0]).date()),
              "val_last_target":str(pd.Timestamp(last_val_target).date()),
              "test_first_origin":str(pd.Timestamp(to[0]).date())})
        for fam,col in zip(FAMILIES,col_names):
            for model,inp,key in [("HAR","current",f"HAR+G|{col}"),
                                  ("Ridge","current",f"Ridge+Gt|{col}"),
                                  ("Ridge","21_lags",f"Ridge+G|{col}")]:
                for mode,d,idx,fit in [("embargo_matched",main_design,slice(None),fit_main),
                                       ("no_embargo_full",no,slice(None),fit_no),
                                       ("no_embargo_matched",no,common_slice,fit_no)]:
                    ctrl_key=(f"Ridge(a)Gt|{col}" if inp=="current" else f"Ridge(a)|{col}") if model=="Ridge" else None
                    record(rows,preds,d,idx,mode,fam,model,inp,fit[model],fit[key],fit[ctrl_key] if ctrl_key else None)
        print(f"h={h}: main {main_design.sizes()} | no embargo {no.sizes()}",flush=True)
    r=pd.DataFrame(rows)
    assert len(r)==108 and not r.duplicated(["h","model","family","input","evaluation"]).any()
    f=pd.concat(preds,ignore_index=True)
    assert len(f)==sum(r.n_test) and f[["actual_vix","baseline_forecast","augmented_forecast"]].notna().all().all()
    r.to_csv(out/"stage6_9_no_embargo_comparisons.csv",index=False,encoding="utf-8")
    f.to_csv(out/"stage6_9_no_embargo_forecasts.csv",index=False,encoding="utf-8")
    pd.DataFrame(split_rows).to_csv(out/"stage6_9_no_embargo_splits.csv",index=False,encoding="utf-8")
    meta={"status":"complete_linear_models","horizons":list(HORIZONS),"families":list(FAMILIES),
          "models":["HAR","Ridge"],"lookback":L,"specification":SPEC,
          "main":"original 70/15/15 chronological split with L-1+h embargo",
          "sensitivity":"unchanged train block; zero embargo at validation and test boundaries; validation retuning permitted",
          "matched_dates":"first L-1+h test origins excluded from no-embargo forecasts for common-date comparison; not refitted",
          "warning":"The ordinary no-embargo full sample permits earlier-block target dates later than some later-block origins at multi-day horizons. Deliberately a sensitivity, not the primary leakage-free design.",
          "metrics":"VIX points; original Stage 6 DM with squared and absolute loss, negative favours augmented; Ridge controls use augmented model penalty on VIX-only inputs",
          "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
          "scipy":scipy.__version__,"sklearn":sklearn.__version__}
    (out/"stage6_9_no_embargo_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    for mode,g in r.groupby("evaluation",sort=False):
        print(f"{mode}: {len(g)} comparisons, RMSE changes {g.delta_rmse_pct.min():+.3f}% to {g.delta_rmse_pct.max():+.3f}%; squared DM gains={((g.p_squared<.05)&(g.delta_rmse_pct<0)).sum()}, absolute DM gains={((g.p_absolute<.05)&(g.delta_mae_pct<0)).sum()}",flush=True)
    print("Saved results:",out)

if __name__=="__main__":
    main()
