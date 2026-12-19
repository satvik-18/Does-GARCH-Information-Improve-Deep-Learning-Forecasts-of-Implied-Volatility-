"""Builds every table of the manuscript from the stage result files -> tables.json. Run: python tables.py"""
import pandas as pd, numpy as np, json
import os
ROOT=os.environ.get('SOP_ROOT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))+'/'
# The tables use the FINAL Stage 6 results (with the past VIX + G_t extension).
# Point SOP_STAGE6 at that stage6 folder if ../stage6 is an older copy.
U=os.environ.get('SOP_STAGE6',ROOT+'stage6')+'/results/'; R=ROOT
MINUS='−'
def num(x,d=4,sign=False):
    s=f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    return s.replace('-',MINUS)
def star(p): return '*' if p<0.05 else ('†' if p<0.10 else '')
def pfmt(p): return '<0.001' if p<0.0005 else f'{p:.3f}'
def md(header,rows,align=None):
    align=align or ['l']+['r']*(len(header)-1)
    a={'l':':---','r':'---:','c':':--:'}
    out=['| '+' | '.join(header)+' |','|'+'|'.join(a[x] for x in align)+'|']
    out+=['| '+' | '.join(str(c) for c in r)+' |' for r in rows]
    return '\n'.join(out)
T={}
# ---- Table 1
n=json.load(open(R+'stage2/numbers.json'))
A=[['VIX (index points)',num(n['vix']['mean'],2),num(n['vix']['median'],2),num(n['vix']['std'],2),num(n['vix']['min'],2),num(n['vix']['max'],2),num(n['vix']['skew'],2),num(n['vix']['kurt'],1)],
   ['S&P 500 log return (% per day)',num(n['ret']['mean'],3),num(n['ret']['median'],3),num(n['ret']['std'],2),num(n['ret']['min'],2),num(n['ret']['max'],2),num(n['ret']['skew'],2),num(n['ret']['kurt'],1)]]
T['t1a']=md(['Series','Mean','Median','Std. dev.','Min.','Max.','Skewness','Kurtosis'],A)
B=[['Autocorrelation, lag 1',num(n['acf_vix']['1'],3),num(n['acf_ret']['1'],3),num(n['acf_sq']['1'],3)],
   ['Autocorrelation, lag 5',num(n['acf_vix']['5'],3),num(n['acf_ret']['5'],3),num(n['acf_sq']['5'],3)],
   ['Autocorrelation, lag 22',num(n['acf_vix']['22'],3),num(n['acf_ret']['22'],3),num(n['acf_sq']['22'],3)],
   ['ADF statistic',num(n['adf_vix'][0],2)+'*',num(n['adf_ret'][0],2)+'*','—'],
   ['Ljung–Box Q(10)','—',f"{n['lb_ret'][0]:,.1f}*",f"{n['lb_sq'][0]:,.1f}*"],
   ['ARCH-LM(5)','—',f"{n['arch_lm'][0]:,.1f}*",'—']]
T['t1b']=md(['Statistic','VIX','Returns','Squared returns'],B)
fd=pd.read_csv(U+'stage6_feature_descriptives.csv')
C=[]
for _,r in fd.iterrows():
    nm={'GARCH 1-day':'GARCH(1,1)','GJR 1-day':'GJR-GARCH','EGARCH 1-day':'EGARCH','VIX':'VIX'}[r.feature]
    C.append([nm,num(r['mean'],2),'—' if nm=='VIX' else num(r['VIX - G (mean)'],2),'1' if nm=='VIX' else num(r['corr levels'],3),'1' if nm=='VIX' else num(r['corr daily changes'],3),num(r.iloc[5],2,True),num(r.iloc[6],2,True)])
T['t1c']=md(['Measure','Mean','Mean VIX − measure','Corr. with VIX, levels','Corr. with VIX, daily changes','Mean daily change, r > +2%','Mean daily change, r < −2%'],C)
# ---- Table 2 baseline
h=pd.read_csv(U+'stage6_1_horizons.csv'); s3=pd.read_csv(R+'stage3/figures/stage3_summary.csv').set_index('Model')
rows=[]
for H in [1,5,10,22]:
    sub=h[h.h==H].set_index('Model')
    for m in ['Random walk','AR(1)','HAR','Ridge','LSTM']:
        if m=='AR(1)':
            if H!=1: continue
            r=s3.loc['AR(1)']; rows.append([H,m,num(r.RMSE),num(r.MAE),num(r['OOS R2 (train mean)'],3),num(r['OOS R2 (vs RW)'],3),f"{num(r['DM vs RW'],2)} ({pfmt(r.p)}){star(r.p)}"]); continue
        r=sub.loc[m]
        dm='—' if m=='Random walk' else f"{num(r['DM (MSE)'],2)} ({pfmt(r['p (MSE)'])}){star(r['p (MSE)'])}"
        rows.append([H if m=='Random walk' else '',m,num(r.RMSE),num(r.MAE),num(r['OOS R2'],3),num(r['OOS R2 vs RW'],3),dm])
    if H==1: rows[1][0]=''
T['t2']=md(['h','Model','RMSE','MAE','R²~OS~','R²~OS,RW~','DM vs. random walk (p)'],rows,['r','l','r','r','r','r','r'])
# ---- Table 3 main h=1
t5=pd.read_csv(R+'stage5/results/stage5_table.csv'); dm=pd.read_csv(R+'stage5/results/stage5_dm_tests.csv').drop_duplicates('test').set_index('test')

f=pd.read_csv(R+'stage5/results/stage5_test_forecasts.csv'); y=f.VIX.values
def met(c):
    e=y-f[c].values; return np.sqrt((e**2).mean()),np.abs(e).mean(),1-(e**2).sum()/((y-17.258590394376926)**2).sum() if False else None
ytrain_mean=None
def rm(c): e=y-f[c].values; return np.sqrt((e**2).mean()),np.abs(e).mean()
rw=rm('Random walk')[0]
spec=[('HAR','Past VIX','HAR',None,None),('','Past VIX + GARCHVOL~t,1~','HAR + GARCH','HAR','HAR + GARCH vs HAR'),
      ('Ridge','Past VIX','Ridge',None,None),('','Past VIX + GARCHVOL~t,1~','Ridge + G_t','Ridge','Ridge + G_t vs Ridge'),('','Past VIX + 21 GARCH lags','Ridge + GARCH','Ridge','Ridge + GARCH vs Ridge'),
      ('LSTM','Past VIX','LSTM',None,None),('','Past VIX + GARCHVOL~t,1~','LSTM + G_t','LSTM','LSTM + G_t vs LSTM'),('','Past VIX + 21 GARCH lags','LSTM + GARCH','LSTM','LSTM + GARCH vs LSTM')]
cwp={'HAR + GARCH':'0.316','Ridge + G_t':'0.321','Ridge + GARCH':'0.071†'}
rows=[]
for m,inp,col,base,test in spec:
    r,a=rm(col); r2rw=1-(r/rw)**2
    r2=t5[t5.RMSE.round(4)==round(r,4)]['OOS R2'].iloc[0]
    if base is None: rows.append([m,inp,num(r),num(a),num(r2,3),'—','—','—','—'])
    else:
        b=rm(base)[0]; d=dm.loc[test]
        rows.append([m,inp,num(r),num(a),num(r2,3),num((r/b-1)*100,2,True),f"{num(d['DM (MSE)'],2,True)} ({pfmt(d['p (MSE)'])}){star(d['p (MSE)'])}",pfmt(d['p (MAE)'])+star(d['p (MAE)']),cwp.get(col,'—')])
T['t3']=md(['Model','Inputs','RMSE','MAE','R²~OS~','ΔRMSE (%)','DM, squared loss (p)','DM p, absolute loss','CW p'],rows,['l','l','r','r','r','r','r','r','r'])
# ---- Table 4 horizons symmetric
p=pd.read_csv(U+'stage6_4_parsimonious.csv'); p=p[p['GARCH input']=='GARCH'].set_index('h')
a6=pd.read_csv(U+'stage6_2_asymmetric.csv')
rows=[]
for H in [1,5,10,22]:
    sub=h[h.h==H].set_index('Model')
    def cell(r,b,pv): return [num(r),num((r/b-1)*100,2,True),pfmt(pv)+star(pv)]
    b=sub.loc['HAR'].RMSE; g=sub.loc['HAR + GARCH']
    rows.append([H,'HAR',num(b)]+cell(g.RMSE,b,g['p (MSE)'])+['—','—','—'])
    b=sub.loc['Ridge'].RMSE; g=sub.loc['Ridge + GARCH']
    rows.append(['','Ridge',num(b)]+cell(p.loc[H,'Ridge+G_t RMSE'],b,p.loc[H,'Ridge+G_t p'])+cell(g.RMSE,b,g['p (MSE)']))
    b=sub.loc['LSTM'].RMSE; g=sub.loc['LSTM + GARCH']
    rows.append(['','LSTM',num(b)]+cell(p.loc[H,'LSTM+G_t RMSE'],b,p.loc[H,'LSTM+G_t p'])+cell(g.RMSE,b,g['p (MSE)']))
T['t4']=md(['h','Model','Past VIX: RMSE','+ GARCHVOL~t,h~: RMSE','Δ (%)','DM p','+ 21 GARCH lags: RMSE','Δ (%)','DM p'],rows,['r','l','r','r','r','r','r','r','r'])
# ---- Table 5A families
rows=[]
for H in [1,5,10,22]:
    for m in ['HAR','Ridge','LSTM']:
        s=a6[(a6.h==H)&(a6.Model==m)].set_index('GARCH input')
        c=lambda k: f"{num(s.loc[k,'% RMSE vs none'],2,True)} ({pfmt(s.loc[k,'p vs none'])}){star(s.loc[k,'p vs none'])}"
        rows.append([H if m=='HAR' else '',m,num(s.loc['none','RMSE']),c('GARCH'),c('GJR'),c('EGARCH'),pfmt(s.loc['GJR','p vs GARCH'])+star(s.loc['GJR','p vs GARCH']),pfmt(s.loc['EGARCH','p vs GARCH'])+star(s.loc['EGARCH','p vs GARCH'])])
T['t5a']=md(['h','Model','Past VIX: RMSE','+ GARCH: Δ% (p)','+ GJR: Δ% (p)','+ EGARCH: Δ% (p)','GJR vs. GARCH (p)','EGARCH vs. GARCH (p)'],rows,['r','l','r','r','r','r','r','r'])
# ---- Table 5B recursive regimes
rr=pd.read_csv(U+'stage6_3_regimes_recursive.csv'); rr=rr[rr.threshold==25]
rows=[]
for H in [1,5,10,22]:
    for fam in ['GARCH','GJR','EGARCH']:
        row=[H if fam=='GARCH' else '',fam]
        for m in ['HAR','Ridge']:
            r=rr[(rr.h==H)&(rr.Model==m)&(rr['GARCH input']==fam)].iloc[0]
            for k,pk in [('all','p all'),('normal','p_normal'),('high','p_high')]:
                ch=(r[f'RMSE {k}: G']/r[f'RMSE {k}: none']-1)*100
                row.append(f"{num(ch,1,True)} ({pfmt(r[pk])}){star(r[pk])}")
        rows.append(row)
T['t5b']=md(['h','Measure','HAR: all','normal','high','Ridge: all','normal','high'],rows,['r','l','r','r','r','r','r','r'])
# ---- Appendix A1 asymmetry
fl=pd.read_csv(U+'stage6_family_likelihood.csv')
rows=[[r.model if r.model!='GJR' else 'GJR-GARCH',f"{r['log-lik']:,.1f}".replace('-',MINUS),f"{r.BIC:,.1f}",int(r.params),'—' if 'nan' in r['gamma (t-stat)'] else r['gamma (t-stat)'].replace('-',MINUS).replace('+','+').replace('(+','(').replace('('+MINUS,'('+MINUS)] for _,r in fl.iterrows()]
T['a1']=md(['Model','Log-likelihood','BIC','Parameters','Asymmetry parameter γ (t-statistic)'],rows)
# ---- A2 seeds (21 lags)
s1=pd.read_csv(U+'stage6_2_lstm_seeds.csv'); rows=[]
for _,r in s1.iterrows():
    rows.append([int(r.h) if r['GARCH input']=='GARCH' else '',r['GARCH input'],num(r['mean paired test diff'],3,True),f"{int(r['seeds better (test)'])}/10",f"{int(r['DM sig. better'])} / {int(r['DM sig. worse'])}",f"{int(r['seeds better (val)'])}/10"])
T['a2']=md(['h','GARCH measure','Mean paired RMSE difference','Seeds better (test)','Per-seed DM: better / worse','Seeds better (validation)'],rows,['r','l','r','r','r','r'])
# ---- A3 test-block regimes
rt=pd.read_csv(U+'stage6_3_regimes_test.csv'); rt=rt[rt.threshold==25]; rows=[]
for H in [1,5,10,22]:
    for fam in ['GARCH','GJR','EGARCH']:
        row=[H if fam=='GARCH' else '',fam]
        for m in ['HAR','Ridge','LSTM']:
            r=rt[(rt.h==H)&(rt.Model==m)&(rt['GARCH input']==fam)].iloc[0]
            for k,pk in [('normal','p_normal'),('high','p_high')]:
                ch=(r[f'RMSE {k}: G']/r[f'RMSE {k}: none']-1)*100; row.append(num(ch,1,True)+star(r[pk]))
        rows.append(row)
T['a3']=md(['h','Measure','HAR: normal','high','Ridge: normal','high','LSTM: normal','high'],rows,['r','l','r','r','r','r','r','r'])
# ---- A4 parsimonious all families
p=pd.read_csv(U+'stage6_4_parsimonious.csv'); pr=pd.read_csv(U+'stage6_4_parsimonious_recursive.csv'); rows=[]
for _,r in p.iterrows():
    q=pr[(pr.h==r.h)&(pr['GARCH input']==r['GARCH input'])].iloc[0]
    rows.append([int(r.h) if r['GARCH input']=='GARCH' else '',r['GARCH input'],f"{num(r['Ridge+G_t %'],2,True)} ({pfmt(r['Ridge+G_t p'])}){star(r['Ridge+G_t p'])}",pfmt(r['p vs same-alpha']),f"{num(q['%'],2,True)} ({pfmt(q.p)}){star(q.p)}",
      f"{num(r['LSTM+G_t %'],1,True)} ({pfmt(r['LSTM+G_t p'])}){star(r['LSTM+G_t p'])}",f"{int(r['seeds worse (test)'])}/10",f"{int(r['DM sig. better'])} / {int(r['DM sig. worse'])}"])
T['a4']=md(['h','Measure','Ridge + GARCHVOL~t,h~: Δ% (p), test','p vs. same-penalty Ridge','Ridge + GARCHVOL~t,h~: Δ% (p), 2017–2026','LSTM + GARCHVOL~t,h~: Δ% (p), test','Seeds worse','Per-seed DM: better / worse'],rows,['r','l','r','r','r','r','r','r'])
# ---- A5 log-VIX robustness: complete HAR/Ridge/LSTM comparisons, all three families
logdir = R+'stage6/results/log_vix/h1-5-10-22_garch-gjr-egarch_full/'
with open(logdir+'stage6_8_log_vix_metadata.json', encoding='utf-8') as f:
    logmeta=json.load(f)
assert logmeta['status']=='complete' and logmeta['completed_lstm_jobs']==280
logv = pd.read_csv(logdir+'stage6_8_log_vix_comparisons.csv')
seeds = pd.read_csv(logdir+'stage6_8_log_vix_lstm_seeds.csv')
assert len(logv) == 120 and not logv.duplicated(['h','model','family','input','retransform']).any()
assert set(logv['model']) == {'HAR','Ridge','LSTM'} and set(logv['family']) == {'GARCH','GJR','EGARCH'}
assert set(logv['h']) == {1,5,10,22} and set(logv['retransform']) == {'exp','smearing'}
assert (logv.loc[logv.model=='LSTM','n_seeds'] == 10).all()
assert (logv.loc[logv.model!='LSTM','n_seeds'] == 0).all()
assert len(seeds)==480 and not seeds.duplicated(['h','family','input','retransform','seed']).any()
assert set(seeds.seed)==set(range(10))
assert seeds.groupby(['h','family','input','retransform']).ngroups==48
assert seeds.groupby(['h','family','input','retransform']).seed.apply(lambda x: sorted(x)==list(range(10))).all()
assert (logv['n_test']==logv.h.map({1:528,5:524,10:518,22:504})).all()
assert logv[['baseline_rmse','augmented_rmse','delta_rmse_pct','p_squared','p_absolute']].notna().all().all()
assert np.allclose(logv['delta_rmse_pct'], 100*(logv['augmented_rmse']/logv['baseline_rmse']-1))
for method, key in [('exp','a5a'),('smearing','a5b')]:
    rows=[]
    for H in [1,5,10,22]:
        for m, inp in [('HAR','current'),('Ridge','current'),('Ridge','21_lags'),('LSTM','current'),('LSTM','21_lags')]:
            d=logv[(logv.h==H)&(logv.model==m)&(logv['input']==inp)&(logv.retransform==method)].set_index('family')
            assert len(d)==3 and np.allclose(d.baseline_rmse, d.baseline_rmse.iloc[0])
            cells=[f"{'0.00' if abs(d.loc[k,'delta_rmse_pct'])<0.005 else num(d.loc[k,'delta_rmse_pct'],2,True)} ({pfmt(d.loc[k,'p_squared'])}){star(d.loc[k,'p_squared'])}" for k in ['GARCH','GJR','EGARCH']]
            rows.append([H if m=='HAR' else '',m,'Current' if inp=='current' else '21 lags',num(d.baseline_rmse.iloc[0],4),*cells])
    T[key]=md(['h','Model','GARCH input','Past log-VIX: RMSE','GARCH: Δ% (p)','GJR-GARCH: Δ% (p)','EGARCH: Δ% (p)'],rows,['r','l','l','r','r','r','r'])
# ---- A6 no-embargo sensitivity, full test samples (matched-date forecasts in replication CSV)
ne = pd.read_csv(R+'stage6/results/no_embargo/stage6_9_no_embargo_comparisons.csv')
assert len(ne)==108 and not ne.duplicated(['h','model','family','input','evaluation']).any()
assert set(ne['evaluation'])=={'embargo_matched','no_embargo_full','no_embargo_matched'}
assert set(ne['model'])=={'HAR','Ridge'} and set(ne['family'])=={'GARCH','GJR','EGARCH'}
assert np.allclose(ne['delta_rmse_pct'],100*(ne['augmented_rmse']/ne['baseline_rmse']-1))
rows=[]
for H in [1,5,10,22]:
    for m, inp in [('HAR','current'),('Ridge','current'),('Ridge','21_lags')]:
        d=ne[(ne.h==H)&(ne.model==m)&(ne['input']==inp)&(ne.evaluation=='no_embargo_full')].set_index('family')
        assert len(d)==3 and np.allclose(d.baseline_rmse,d.baseline_rmse.iloc[0])
        assert (d.n_test=={1:549,5:549,10:548,22:546}[H]).all()
        cells=[f"{'0.00' if abs(d.loc[k,'delta_rmse_pct'])<0.005 else num(d.loc[k,'delta_rmse_pct'],2,True)} ({pfmt(d.loc[k,'p_squared'])}){star(d.loc[k,'p_squared'])}" for k in ['GARCH','GJR','EGARCH']]
        rows.append([H if m=='HAR' else '',m,'Current' if inp=='current' else '21 lags',num(d.baseline_rmse.iloc[0],4),*cells])
T['a6']=md(['h','Model','GARCH input','Past VIX: RMSE','GARCH: Δ% (p)','GJR-GARCH: Δ% (p)','EGARCH: Δ% (p)'],rows,['r','l','l','r','r','r','r'])
with open('tables.json', 'w', encoding='utf-8') as f:
    json.dump(T, f, ensure_ascii=False, indent=1)
print(T['t3'])
