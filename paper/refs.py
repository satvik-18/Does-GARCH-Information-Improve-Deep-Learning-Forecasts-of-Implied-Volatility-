# (key, [(family, given)...], year, title, journal, volume, issue, pages, doi)
REFS=[
('andersen1998',[('Andersen','Torben G.'),('Bollerslev','Tim')],1998,'Answering the skeptics: Yes, standard volatility models do provide accurate forecasts','International Economic Review','39','4','885-905','10.2307/2527343'),
('bekaert2014',[('Bekaert','Geert'),('Hoerova','Marie')],2014,'The VIX, the variance premium and stock market volatility','Journal of Econometrics','183','2','181-192','10.1016/j.jeconom.2014.05.008'),
('bekaert2000',[('Bekaert','Geert'),('Wu','Guojun')],2000,'Asymmetric volatility and risk in equity markets','Review of Financial Studies','13','1','1-42','10.1093/rfs/13.1.1'),
('blair2001',[('Blair','Bevan J.'),('Poon','Ser-Huang'),('Taylor','Stephen J.')],2001,'Forecasting S&P 100 volatility: The incremental information content of implied volatilities and high-frequency index returns','Journal of Econometrics','105','1','5-26','10.1016/S0304-4076(01)00068-9'),
('bollerslev1986',[('Bollerslev','Tim')],1986,'Generalized autoregressive conditional heteroskedasticity','Journal of Econometrics','31','3','307-327','10.1016/0304-4076(86)90063-1'),
('bollerslev2009',[('Bollerslev','Tim'),('Tauchen','George'),('Zhou','Hao')],2009,'Expected stock returns and variance risk premia','Review of Financial Studies','22','11','4463-4492','10.1093/rfs/hhp008'),
('bucci2020',[('Bucci','Andrea')],2020,'Realized volatility forecasting with neural networks','Journal of Financial Econometrics','18','3','502-531','10.1093/jjfinec/nbaa008'),
('campbell2008',[('Campbell','John Y.'),('Thompson','Samuel B.')],2008,'Predicting excess stock returns out of sample: Can anything beat the historical average?','Review of Financial Studies','21','4','1509-1531','10.1093/rfs/hhm055'),
('canina1993',[('Canina','Linda'),('Figlewski','Stephen')],1993,'The informational content of implied volatility','Review of Financial Studies','6','3','659-681','10.1093/rfs/6.3.659'),
('carr2009',[('Carr','Peter'),('Wu','Liuren')],2009,'Variance risk premiums','Review of Financial Studies','22','3','1311-1341','10.1093/rfs/hhn038'),
('christensen1998',[('Christensen','B. J.'),('Prabhala','N. R.')],1998,'The relation between implied and realized volatility','Journal of Financial Economics','50','2','125-150','10.1016/S0304-405X(98)00034-8'),
('christensen2023',[('Christensen','Kim'),('Siggaard','Mathias'),('Veliyev','Bezirgen')],2023,'A machine learning approach to volatility forecasting','Journal of Financial Econometrics','21','5','1680-1727','10.1093/jjfinec/nbac020'),
('christie1982',[('Christie','Andrew A.')],1982,'The stochastic behavior of common stock variances: Value, leverage and interest rate effects','Journal of Financial Economics','10','4','407-432','10.1016/0304-405X(82)90018-6'),
('clark2007',[('Clark','Todd E.'),('West','Kenneth D.')],2007,'Approximately normal tests for equal predictive accuracy in nested models','Journal of Econometrics','138','1','291-311','10.1016/j.jeconom.2006.05.023'),
('corsi2009',[('Corsi','Fulvio')],2009,'A simple approximate long-memory model of realized volatility','Journal of Financial Econometrics','7','2','174-196','10.1093/jjfinec/nbp001'),
('arratia2026',[('Arratia','Argimiro'),('El Daou','Mahmoud'),('Kagerhuber','Jan'),('Smolyarova','Yulia')],2026,'Examining challenges in implied volatility forecasting: A critical review of data leakage and feature engineering combined with high-complexity models','Computational Economics','68','4','3323-3345','10.1007/s10614-025-11172-z'),
('degiannakis2025',[('Degiannakis','Stavros'),('Kafousaki','Eleftheria')],2025,'Disaggregating VIX','International Journal of Forecasting','41','4','1559-1588','10.1016/j.ijforecast.2025.01.007'),
('degiannakis2018',[('Degiannakis','Stavros'),('Filis','George'),('Hassani','Hossein')],2018,'Forecasting global stock market implied volatility indices','Journal of Empirical Finance','46','','111-129','10.1016/j.jempfin.2017.12.008'),
('dickey1979',[('Dickey','David A.'),('Fuller','Wayne A.')],1979,'Distribution of the estimators for autoregressive time series with a unit root','Journal of the American Statistical Association','74','366','427-431','10.1080/01621459.1979.10482531'),
('diebold1995',[('Diebold','Francis X.'),('Mariano','Roberto S.')],1995,'Comparing predictive accuracy','Journal of Business & Economic Statistics','13','3','253-263','10.1080/07350015.1995.10524599'),
('engle1982',[('Engle','Robert F.')],1982,'Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation','Econometrica','50','4','987-1007','10.2307/1912773'),
('engle1993',[('Engle','Robert F.'),('Ng','Victor K.')],1993,'Measuring and testing the impact of news on volatility','Journal of Finance','48','5','1749-1778','10.1111/j.1540-6261.1993.tb05127.x'),
('fernandes2014',[('Fernandes','Marcelo'),('Medeiros','Marcelo C.'),('Scharth','Marcel')],2014,'Modeling and predicting the CBOE market volatility index','Journal of Banking & Finance','40','','1-10','10.1016/j.jbankfin.2013.11.004'),
('fleming1995',[('Fleming','Jeff'),('Ostdiek','Barbara'),('Whaley','Robert E.')],1995,'Predicting stock market volatility: A new measure','Journal of Futures Markets','15','3','265-302','10.1002/fut.3990150303'),
('giacomini2006',[('Giacomini','Raffaella'),('White','Halbert')],2006,'Tests of conditional predictive ability','Econometrica','74','6','1545-1578','10.1111/j.1468-0262.2006.00718.x'),
('giot2005',[('Giot','Pierre')],2005,'Relationships between implied volatility indexes and stock index returns','Journal of Portfolio Management','31','3','92-100','10.3905/jpm.2005.500363'),
('glosten1993',[('Glosten','Lawrence R.'),('Jagannathan','Ravi'),('Runkle','David E.')],1993,'On the relation between the expected value and the volatility of the nominal excess return on stocks','Journal of Finance','48','5','1779-1801','10.1111/j.1540-6261.1993.tb05128.x'),
('gu2020',[('Gu','Shihao'),('Kelly','Bryan'),('Xiu','Dacheng')],2020,'Empirical asset pricing via machine learning','Review of Financial Studies','33','5','2223-2273','10.1093/rfs/hhaa009'),
('hansen2005',[('Hansen','Peter R.'),('Lunde','Asger')],2005,'A forecast comparison of volatility models: Does anything beat a GARCH(1,1)?','Journal of Applied Econometrics','20','7','873-889','10.1002/jae.800'),
('hao2013',[('Hao','Jinji'),('Zhang','Jin E.')],2013,'GARCH option pricing models, the CBOE VIX, and variance risk premium','Journal of Financial Econometrics','11','3','556-580','10.1093/jjfinec/nbs026'),
('harvey1997',[('Harvey','David'),('Leybourne','Stephen'),('Newbold','Paul')],1997,'Testing the equality of prediction mean squared errors','International Journal of Forecasting','13','2','281-291','10.1016/S0169-2070(96)00719-4'),
('hochreiter1997',[('Hochreiter','Sepp'),('Schmidhuber','Jürgen')],1997,'Long short-term memory','Neural Computation','9','8','1735-1780','10.1162/neco.1997.9.8.1735'),
('hoerl1970',[('Hoerl','Arthur E.'),('Kennard','Robert W.')],1970,'Ridge regression: Biased estimation for nonorthogonal problems','Technometrics','12','1','55-67','10.1080/00401706.1970.10488634'),
('jiang2005',[('Jiang','George J.'),('Tian','Yisong S.')],2005,'The model-free implied volatility and its information content','Review of Financial Studies','18','4','1305-1342','10.1093/rfs/hhi027'),
('kambouroudis2016',[('Kambouroudis','Dimos S.'),('McMillan','David G.')],2016,'Does VIX or volume improve GARCH volatility forecasts?','Applied Economics','48','13','1210-1228','10.1080/00036846.2015.1096004'),
('kim2018',[('Kim','Ha Young'),('Won','Chang Hyun')],2018,'Forecasting the volatility of stock price index: A hybrid model integrating LSTM with multiple GARCH-type models','Expert Systems with Applications','103','','25-37','10.1016/j.eswa.2018.03.002'),
('kingma2015',[('Kingma','Diederik P.'),('Ba','Jimmy')],2015,'Adam: A method for stochastic optimization','CONF','','','','arXiv:1412.6980'),
('konstantinidi2008',[('Konstantinidi','Eirini'),('Skiadopoulos','George'),('Tzagkaraki','Emilia')],2008,'Can the evolution of implied volatility be forecasted? Evidence from European and US implied volatility indices','Journal of Banking & Finance','32','11','2401-2411','10.1016/j.jbankfin.2008.02.003'),
('kristjanpoller2014',[('Kristjanpoller','Werner'),('Fadic','Anton'),('Minutolo','Marcel C.')],2014,'Volatility forecast using hybrid neural network models','Expert Systems with Applications','41','5','2437-2442','10.1016/j.eswa.2013.09.043'),
('lamoureux1990',[('Lamoureux','Christopher G.'),('Lastrapes','William D.')],1990,'Persistence in variance, structural change, and the GARCH model','Journal of Business & Economic Statistics','8','2','225-234','10.1080/07350015.1990.10509794'),
('liu2015',[('Liu','Qiang'),('Guo','Shuxin'),('Qiao','Gaoxiu')],2015,'VIX forecasting and variance risk premium: A new GARCH approach','North American Journal of Economics and Finance','34','','314-322','10.1016/j.najef.2015.10.001'),
('ljung1978',[('Ljung','G. M.'),('Box','G. E. P.')],1978,'On a measure of lack of fit in time series models','Biometrika','65','2','297-303','10.1093/biomet/65.2.297'),
('nelson1991',[('Nelson','Daniel B.')],1991,'Conditional heteroskedasticity in asset returns: A new approach','Econometrica','59','2','347-370','10.2307/2938260'),
('newey1987',[('Newey','Whitney K.'),('West','Kenneth D.')],1987,'A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix','Econometrica','55','3','703-708','10.2307/1913610'),
('poon2003',[('Poon','Ser-Huang'),('Granger','Clive W. J.')],2003,'Forecasting volatility in financial markets: A review','Journal of Economic Literature','41','2','478-539','10.1257/jel.41.2.478'),
('psaradellis2016',[('Psaradellis','Ioannis'),('Sermpinis','Georgios')],2016,'Modelling and trading the U.S. implied volatility indices. Evidence from the VIX, VXN and VXD indices','International Journal of Forecasting','32','4','1268-1283','10.1016/j.ijforecast.2016.05.004'),
('wen2024',[('Wen','Conghua'),('Zhai','Jia'),('Wang','Yinuo'),('Cao','Yi')],2024,'Implied volatility is (almost) past-dependent: Linear vs non-linear models','International Review of Financial Analysis','95','','103406','10.1016/j.irfa.2024.103406'),
('whaley2000',[('Whaley','Robert E.')],2000,'The investor fear gauge','Journal of Portfolio Management','26','3','12-17','10.3905/jpm.2000.319728'),
('whaley2009',[('Whaley','Robert E.')],2009,'Understanding the VIX','Journal of Portfolio Management','35','3','98-105','10.3905/jpm.2009.35.3.098'),
]
def initials(g):
    out=[]
    for p in g.split():
        if p.endswith('.'): out.append(p)
        elif '-' in p: out.append('-'.join(q[0]+'.' for q in p.split('-')))
        else: out.append(p[0]+'.')
    return ' '.join(out)
def apa(r):
    k,au,y,t,j,v,i,p,d=r
    names=[f"{f}, {initials(g)}" for f,g in au]
    a=names[0] if len(names)==1 else (', '.join(names[:-1])+', & '+names[-1])
    if j=='CONF': return f"{a} ({y}). {t}. *Proceedings of the 3rd International Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1412.6980"
    vi=f"*{v}*"+(f"({i})" if i else '')
    return f"{a} ({y}). {t}{'' if t.endswith('?') else '.'} *{j}*, {vi}, {p.replace('-','–')}. https://doi.org/{d}"
def ris(r):
    k,au,y,t,j,v,i,p,d=r
    L=['TY  - '+('CONF' if j=='CONF' else 'JOUR')]+[f"AU  - {f}, {g}" for f,g in au]+[f"PY  - {y}",f"TI  - {t}"]
    if j=='CONF': L+=["T2  - 3rd International Conference on Learning Representations (ICLR 2015)","UR  - https://arxiv.org/abs/1412.6980","N1  - arXiv:1412.6980"]
    else:
        L+=[f"JO  - {j}",f"T2  - {j}",f"VL  - {v}"]+([f"IS  - {i}"] if i else [])
        if '-' in p: L+=[f"SP  - {p.split('-')[0]}",f"EP  - {p.split('-')[1]}"]
        else: L+=[f"SP  - {p}"]
        L+=[f"DO  - {d}",f"UR  - https://doi.org/{d}"]
    return '\n'.join(L+['ER  - ',''])
def bib(r):
    k,au,y,t,j,v,i,p,d=r
    a=' and '.join(f"{f}, {g}" for f,g in au)
    if j=='CONF': return f"@inproceedings{{{k},\n  author = {{{a}}},\n  title = {{{t}}},\n  booktitle = {{3rd International Conference on Learning Representations (ICLR 2015)}},\n  year = {{{y}}},\n  eprint = {{1412.6980}},\n  archivePrefix = {{arXiv}},\n  url = {{https://arxiv.org/abs/1412.6980}}\n}}\n"
    jj=j.replace('&','\\&')
    s=f"@article{{{k},\n  author = {{{a}}},\n  title = {{{t}}},\n  journal = {{{jj}}},\n  year = {{{y}}},\n  volume = {{{v}}},\n"
    if i: s+=f"  number = {{{i}}},\n"
    pp=p.replace('-','--')
    s+=f"  pages = {{{pp}}},\n  doi = {{{d}}}\n}}\n"
    return s
if __name__=='__main__':
    R=sorted(REFS,key=lambda r:([f.lower() for f,g in r[1]],r[2]))
    open('references.ris','w',encoding='utf-8').write('\n'.join(ris(r) for r in R))
    open('references.bib','w',encoding='utf-8').write('\n'.join(bib(r).replace('S&P','S\\&P') for r in R))
    open('refs.md','w',encoding='utf-8').write('\n\n'.join(apa(r) for r in R))
    print(len(R)); print(open('refs.md').read()[:1500])
