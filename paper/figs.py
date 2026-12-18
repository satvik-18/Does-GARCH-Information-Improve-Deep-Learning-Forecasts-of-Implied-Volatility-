"""Figures 1-3 of the manuscript. Run from the paper/ folder: python figs.py"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
import os
ROOT=os.environ.get('SOP_ROOT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))+'/'
U=ROOT; R=ROOT
os.makedirs('figures',exist_ok=True)
INK='#0b0b0b'; SEC='#52514e'; GRID='#e4e3df'
C={'GARCH':'#2a78d6','GJR':'#eb6834','EGARCH':'#1baf7a'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.edgecolor':'#b9b8b2','axes.linewidth':0.6,
 'axes.spines.top':False,'axes.spines.right':False,'xtick.color':SEC,'ytick.color':SEC,'axes.labelcolor':SEC,
 'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.5,'axes.titlesize':9,'axes.titleweight':'bold','axes.titlelocation':'left',
 'legend.frameon':False,'legend.fontsize':8,'savefig.dpi':300,'figure.dpi':120})
d=pd.read_csv(U+'stage2/data/raw/stage2_final.csv',parse_dates=['Date']).set_index('Date')
g=pd.read_csv(U+'stage4/data/stage4_garch_features.csv',parse_dates=['Date']).set_index('Date')
gj=pd.read_csv(U+'stage6/data/stage6_asym_fits/gjr_exp_t.csv',parse_dates=['Date']).set_index('Date')
eg=pd.read_csv(U+'stage6/data/stage6_asym_fits/egarch_exp_t.csv',parse_dates=['Date']).set_index('Date')
df=pd.DataFrame({'VIX':d.VIX,'ret':d.ret,'GARCH':g.garchvol1_exp_t,'GJR':gj.gv1,'EGARCH':eg.gv1}).dropna()
assert len(df)==3680
# ---------- Figure 1
fig,ax=plt.subplots(2,1,figsize=(6.6,5.0),sharex=True,sharey=True)
blocks=[('Validation',pd.Timestamp('2022-04-06'),pd.Timestamp('2024-06-12')),('Test',pd.Timestamp('2024-06-13'),pd.Timestamp('2026-08-21'))]
for a in ax:
    for nm,s,e in blocks:
        a.axvspan(s,e,color='#f1f0ec' if nm=='Validation' else '#e7e6e1',lw=0,zorder=0)
    a.plot(df.index,df.VIX,color=INK,lw=0.7,label='VIX',zorder=3)
    a.set_ylabel('Annualised volatility (%)'); a.set_ylim(0,135)
ax[0].plot(df.index,df.GARCH,color=C['GARCH'],lw=0.8,label='GARCH(1,1)',zorder=2)
ax[1].plot(df.index,df.GJR,color=C['GJR'],lw=0.8,label='GJR-GARCH',zorder=2)
ax[1].plot(df.index,df.EGARCH,color=C['EGARCH'],lw=0.8,label='EGARCH',zorder=2)
ax[0].set_title('(a) VIX and symmetric GARCH(1,1)'); ax[1].set_title('(b) VIX and asymmetric GARCH measures')
for a in ax: a.legend(loc='upper left',ncol=3,handlelength=1.6)
for nm,s,e in blocks: ax[0].text(s+(e-s)/2,128,nm,ha='center',va='top',fontsize=7.5,color=SEC)
ax[1].xaxis.set_major_locator(mdates.YearLocator(2)); ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax[1].set_xlim(df.index[0],df.index[-1])
fig.tight_layout(); fig.savefig('figures/fig1_vix_garch.png'); plt.close(fig)
print('fig1 peaks',df.GARCH.idxmax(),df.GARCH.max(),df.GJR.max(),df.EGARCH.max())
# ---------- Figure 2
f=pd.read_csv(R+'stage5/results/stage5_test_forecasts.csv',parse_dates=['Date']).set_index('Date')
assert len(f)==528
def cum(base,alt): return ((f.VIX-f[base])**2-(f.VIX-f[alt])**2).cumsum()
pairs={'HAR':[('HAR','HAR + GARCH',r'+ $\mathrm{GARCHVOL}_{t,1}$')],
       'Ridge':[('Ridge','Ridge + G_t',r'+ $\mathrm{GARCHVOL}_{t,1}$'),('Ridge','Ridge + GARCH','+ 21 GARCH lags')],
       'LSTM':[('LSTM','LSTM + G_t',r'+ $\mathrm{GARCHVOL}_{t,1}$'),('LSTM','LSTM + GARCH','+ 21 GARCH lags')]}
a6=pd.read_csv(U+'stage6/results/stage6_2_asymmetric.csv')
fig=plt.figure(figsize=(6.6,5.6)); gs=fig.add_gridspec(2,3,height_ratios=[1,1],hspace=0.62,wspace=0.12)
top=[fig.add_subplot(gs[0,i]) for i in range(3)]; bot=[fig.add_subplot(gs[1,i]) for i in range(3)]
rally=pd.Timestamp('2025-04-09')
for i,(m,ps) in enumerate(pairs.items()):
    a=top[i]; a.axhline(0,color='#8a8983',lw=0.6); a.axvline(rally,color='#8a8983',lw=0.6,ls=':')
    for base,alt,lab in ps:
        s=cum(base,alt); a.plot(s.index,s.values,color=C['GARCH'],lw=1.3,ls='-' if lab != '+ 21 GARCH lags' else (0,(4,2)),label=lab)
        print(m,lab,'final cum gain',round(s.iloc[-1],1),'April',round(s['2025-04-30']-s[:'2025-03-31'].iloc[-1],1))
    a.set_title(m); a.set_ylim(-800,150)
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1,7))); a.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    a.tick_params(axis='x',labelsize=7)
    if i: a.tick_params(labelleft=False)
top[0].set_ylabel('Cumulative squared-error gain\n(above 0: GARCH helps)')
top[1].legend(loc='lower left',handlelength=2.4,bbox_to_anchor=(0.0,0.08))
top[0].text(rally,-770,' 9 Apr 2025',fontsize=7,color=SEC,ha='left',va='bottom')
hs=[1,5,10,22]; w=0.25
for i,m in enumerate(['HAR','Ridge','LSTM']):
    a=bot[i]; a.axhline(0,color='#8a8983',lw=0.6)
    for k,fam in enumerate(['GARCH','GJR','EGARCH']):
        v=[a6[(a6.h==h)&(a6.Model==m)&(a6['GARCH input']==fam)]['% RMSE vs none'].iloc[0] for h in hs]
        a.bar(np.arange(4)+(k-1)*w,v,width=w-0.03,color=C[fam],label=fam if fam!='GJR' else 'GJR-GARCH',zorder=3)
    a.set_xticks(range(4)); a.set_xticklabels([str(h) for h in hs]); a.set_xlabel('Horizon h (trading days)'); a.set_ylim(-3.5,8); a.grid(axis='x',visible=False)
    a.set_title(m)
    if i: a.tick_params(labelleft=False)
bot[0].set_ylabel('Change in test RMSE (%)\n(below 0: GARCH helps)')
bot[0].legend(loc='upper left',handlelength=1.2)
fig.text(0.01,0.985,'(a) One-day horizon: cumulative gain from adding symmetric GARCH',fontsize=9,fontweight='bold',va='top')
fig.text(0.01,0.475,'(b) All horizons: adding GARCH measures (HAR: current; Ridge/LSTM: 21 lags)',fontsize=9,fontweight='bold',va='top')
fig.subplots_adjust(left=0.13,right=0.985,top=0.905,bottom=0.085)
fig.savefig('figures/fig2_gain_loss.png'); plt.close(fig)
# ---------- Figure 3
w3=df['2025-03-03':'2025-05-30']
fig,ax=plt.subplots(2,1,figsize=(6.6,4.8),sharex=True,gridspec_kw={'height_ratios':[2.4,1]})
a=ax[0]
a.plot(w3.index,w3.VIX,color=INK,lw=1.6,label='VIX',zorder=5)
a.plot(w3.index,w3.GARCH,color=C['GARCH'],lw=1.4,label='GARCH(1,1)')
a.plot(w3.index,w3.GJR,color=C['GJR'],lw=1.4,ls=(0,(5,1.5)),label='GJR-GARCH')
a.plot(w3.index,w3.EGARCH,color=C['EGARCH'],lw=1.4,ls=(0,(2,1.2)),label='EGARCH')
a.axvline(rally,color='#8a8983',lw=0.6,ls=':'); a.set_ylabel('Annualised volatility (%)'); a.legend(loc='upper left',ncol=1)
r=w3.loc[rally]
a.annotate(f"9 April: VIX {r.VIX:.1f}, GARCH {r.GARCH:.1f},\nGJR {r.GJR:.1f}, EGARCH {r.EGARCH:.1f}",xy=(rally,r.GARCH),xytext=(pd.Timestamp('2025-04-22'),57),
           fontsize=7.5,color=SEC,arrowprops=dict(arrowstyle='-',color='#8a8983',lw=0.6))
a.set_title('(a) VIX and one-day GARCH-based volatility measures')
b=ax[1]; b.bar(w3.index,w3.ret,width=0.8,color='#8a8983',zorder=3); b.axhline(0,color='#8a8983',lw=0.6)
b.axvline(rally,color='#8a8983',lw=0.6,ls=':'); b.set_ylabel('S&P 500 return (%)'); b.set_title('(b) Daily S&P 500 log returns')
b.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0,interval=2)); b.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
fig.tight_layout(); fig.savefig('figures/fig3_april2025.png'); plt.close(fig)
print(w3['2025-04-07':'2025-04-11'].round(2))
print('simple ret 9 Apr', (np.exp(r.ret/100)-1)*100)
