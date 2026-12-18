"""Assembles manuscript.md + tables.json + refs.md into the Word manuscript (needs pandoc, python-docx, lxml).
Run: python tables.py && python figs.py && python refs.py && python build.py"""
import json, subprocess, re, sys
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
T=json.load(open('tables.json',encoding='utf-8'))
def cap(n,title): return f'::: {{custom-style="Table Caption"}}\n**Table {n}.** {title}\n:::\n'
def panel(t): return f'::: {{custom-style="Panel"}}\n*{t}*\n:::\n'
def note(t): return f'::: {{custom-style="Table Note"}}\n*Notes:* {t}\n:::\n'
B={}
B['TABLE1']='\n'.join([cap(1,'Descriptive statistics and preliminary evidence'),
 panel('Panel A. Descriptive statistics'),T['t1a'],'',
 panel('Panel B. Persistence and volatility clustering'),T['t1b'],'',
 panel('Panel C. GARCH-based volatility measures and the VIX, training period'),T['t1c'],'',
 note('Panels A and B use the full sample, 3 January 2012 to 21 August 2026 (3,680 trading days). Kurtosis is not in excess form (normal distribution = 3). ADF is the augmented Dickey–Fuller statistic. \\* denotes rejection of the null hypothesis at the 1% level. Panel C uses the training period, to 5 April 2022. The measures are annualised one-day-ahead conditional volatilities from models re-estimated daily on an expanding window with Student-*t* innovations; *r* is the daily S&P 500 log return, and the last two columns average over the 47 days with *r* > +2% and the 74 days with *r* < −2%.')])
B['TABLE2']='\n'.join([cap(2,'Baseline forecasting results: models using past VIX only'),T['t2'],'',
 note('Test sample ending 21 August 2026 (528, 524, 518 and 504 observations for *h* = 1, 5, 10 and 22). RMSE and MAE are in VIX points. R²~OS~ is measured against the training-sample mean and R²~OS,RW~ against the random walk. DM is the Diebold–Mariano statistic under squared-error loss with the Harvey–Leybourne–Newbold correction; negative values favour the model over the random walk. LSTM rows use the average of the forecasts from ten random seeds. The AR(1) model is estimated at the one-day horizon only. \\* *p* < 0.05.')])
B['TABLE3']='\n'.join([cap(3,'Incremental information in GARCH volatility at the one-day horizon: past VIX versus past VIX plus GARCH'),T['t3'],'',
 note('528 test observations, 16 July 2024 to 21 August 2026. GARCHVOL~t,1~ is the one-day-ahead GARCH(1,1) volatility measure (expanding window, Student-*t* innovations) known at the close of day *t*. ΔRMSE is the percentage change relative to the same model with past VIX only. DM statistics compare each GARCH-augmented model with its VIX-only counterpart; positive values mean that the GARCH-augmented model is less accurate. CW is the one-sided Clark–West *p*-value for the nested linear models (alternative: the GARCH-augmented model is more accurate). LSTM rows use the average of the forecasts from ten paired seeds. \\* *p* < 0.05, † *p* < 0.10.')])
B['TABLE4']='\n'.join([cap(4,'GARCH information across forecasting horizons'),T['t4'],'',
 note('Test RMSE in VIX points. GARCHVOL~t,h~ is the symmetric GARCH(1,1) volatility measure matched to forecast horizon *h* and known at forecast origin *t*. “+ GARCHVOL~t,h~” adds the current value of the horizon-matched measure; “+ 21 lags” adds its 21 most recent values. Δ is the percentage change in RMSE relative to the model with past VIX only, and DM *p* is the *p*-value of the Diebold–Mariano test of that difference under squared-error loss, with *h* − 1 Newey–West lags. \\* *p* < 0.05.')])
B['TABLE5']='\n'.join([cap(5,'Symmetric versus asymmetric GARCH specifications, and results by volatility regime'),
 panel('Panel A. Test sample: percentage change in RMSE from adding each GARCH measure'),T['t5a'],'',
 panel('Panel B. Recursive evaluation, 2017–2026: percentage change in RMSE from adding each GARCH measure, by regime'),T['t5b'],'',
 note('Panel A: entries are the percentage change in test RMSE relative to the model with past VIX only, with the Diebold–Mariano *p*-value in parentheses. HAR receives the current value of the horizon-matched measure; Ridge and the LSTM receive 21 lags. The last two columns give the *p*-value of the DM test between the model with the asymmetric measure and the same model with symmetric GARCH. Panel B: linear models re-estimated each January and evaluated on the following year, 2,422 forecasts per horizon. “High” denotes the 365 forecast origins with VIX~t~ ≥ 25 and “normal” the remainder; *p*-values are from the DM test (all) and from the test of a zero mean loss differential within the regime, with Newey–West standard errors. Positive entries mean that the GARCH-augmented model is less accurate. \\* *p* < 0.05, † *p* < 0.10.')])
B['APPENDIX']='\n'.join([
 cap('A1','Symmetric and asymmetric GARCH models: fit to S&P 500 returns'),T['a1'],'',
 note('Student-*t* models estimated on daily returns from January 1990 to the end of the training period (4 April 2022).'),
 cap('A2','LSTM with 21 GARCH lags: results across ten paired seeds'),T['a2'],'',
 note('The paired difference is the test RMSE of the GARCH-augmented LSTM minus that of the VIX-only LSTM trained with the same seed. “Per-seed DM” counts the seeds in which the Diebold–Mariano test (squared-error loss, 5% level) finds the GARCH-augmented network significantly better / significantly worse.'),
 cap('A3','Test sample: percentage change in RMSE from adding each GARCH measure, by volatility regime'),T['a3'],'',
 note('“High” denotes the 38 forecast origins in the test sample with VIX~t~ ≥ 25. \\* and † denote *p* < 0.05 and *p* < 0.10 for the test of a zero mean loss differential within the regime.'),
 cap('A4','Parsimonious specification: past VIX plus the current value of each GARCH measure'),T['a4'],'',
 note('Entries are percentage changes in RMSE relative to the model with past VIX only, with Diebold–Mariano *p*-values in parentheses. “Same-penalty Ridge” is the VIX-only Ridge re-estimated with the penalty selected by the GARCH-augmented model. \\* *p* < 0.05.'),'',
 cap('A5','Log-VIX robustness: incremental GARCH information in the linear forecasting models'),
 panel('Panel A. Direct exponentiation'),T['a5a'],'',
 panel('Panel B. Validation-residual smearing adjustment'),T['a5b'],'',
 note('Entries report test RMSE in VIX points for the past-log-VIX benchmark and percentage changes in RMSE (two-sided Diebold–Mariano *p*-values under squared-error loss in parentheses) after adding the indicated horizon-matched GARCH measure. “Current” uses its current value; “21 lags” uses its 21 most recent values. Both lagged VIX and the forecasting target are in logs; GARCH volatility inputs remain in annualised volatility units. Sample splits, embargo and forecast horizons match the main design. Panel A exponentiates the log forecast; Panel B multiplies it by the model-specific mean exponentiated log residual estimated on the validation sample. No squared-error comparison is significant at 5% in either panel. For absolute-error loss, the only nominal 5% improvement occurs in Panel B for one-day Ridge with 21 GJR-GARCH values (MAE change −1.12%, *p* = 0.046; squared-error *p* = 0.251). Full RMSE, MAE and DM statistics are provided in the replication CSV. LSTM models are not re-estimated for this check. \\* *p* < 0.05, † *p* < 0.10.'),'',
 cap('A6','No-embargo sensitivity: incremental GARCH information in the linear forecasting models'),T['a6'],'',
 note('Full no-embargo test blocks contain 549, 549, 548 and 546 observations at horizons 1, 5, 10 and 22, respectively. Entries report the VIX-only RMSE in VIX points and the percentage change in RMSE with each horizon-matched GARCH measure; two-sided squared-error Diebold–Mariano *p*-values are in parentheses. The 70/15/15 chronological cutoffs, training sample and training-only scaling are unchanged; the first 20 + *h* observations of the validation and test blocks are retained rather than discarded. At multi-day horizons this can allow early forecast origins to precede the preceding block’s last target date; the embargo-based design remains the main specification. For the ten-day Ridge with current EGARCH, the nominal RMSE gain (−0.97%, *p* = 0.020) is not significant against a VIX-only Ridge with the augmented penalty (*p* = 0.898). Matched-date results and absolute-loss and same-penalty comparisons are supplied in the replication CSV. LSTM models are not re-estimated. \\* *p* < 0.05, † *p* < 0.10.')])
refs=open('refs.md',encoding='utf-8').read().split('\n\n')
B['REFS']='\n\n'.join(f'::: {{custom-style="Reference"}}\n{r}\n:::' for r in refs)
md=open(sys.argv[2] if len(sys.argv)>2 else 'manuscript.md',encoding='utf-8').read()
for k,v in B.items():
    assert '{{'+k+'}}' in md; md=md.replace('{{'+k+'}}',v)
assert '{{' not in md
open('built.md','w',encoding='utf-8').write(md)
subprocess.run(['pandoc','built.md','-o','raw.docx','--from','markdown+pipe_tables+tex_math_dollars+subscript+superscript','--resource-path=.'],check=True)
# ---------- post-process
d=Document('raw.docx')
FONT='Times New Roman'
def setfont(st,size,bold=None,italic=None,color=RGBColor(0,0,0)):
    st.font.name=FONT; st.font.size=Pt(size); st.font.color.rgb=color
    rpr=st.element.get_or_add_rPr(); rf=rpr.find(qn('w:rFonts'))
    if rf is None: rf=OxmlElement('w:rFonts'); rpr.append(rf)
    for a in ('w:ascii','w:hAnsi','w:eastAsia','w:cs'): rf.set(qn(a),FONT)
    for a in ('w:asciiTheme','w:hAnsiTheme','w:eastAsiaTheme','w:cstheme'):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    if bold is not None: st.font.bold=bold
    if italic is not None: st.font.italic=italic
S=d.styles
def fmt(name,size,bold=None,italic=None,before=0,after=6,line=1.5,align=None,first=None,left=None,keep=False):
    m=[x for x in S if x.name==name and x.type==1]
    if not m: print('missing style',name); return
    st=m[0]; setfont(st,size,bold,italic); pf=st.paragraph_format
    pf.space_before=Pt(before); pf.space_after=Pt(after); pf.line_spacing=line
    if align is not None: pf.alignment=align
    if first is not None: pf.first_line_indent=Inches(first)
    if left is not None: pf.left_indent=Inches(left)
    pf.keep_with_next=keep
J=WD_ALIGN_PARAGRAPH.JUSTIFY; C=WD_ALIGN_PARAGRAPH.CENTER; L=WD_ALIGN_PARAGRAPH.LEFT
fmt('Normal',12,line=1.0)
fmt('Body Text',12,after=6,line=1.0,align=J); fmt('First Paragraph',12,after=6,line=1.0,align=J)
fmt('Compact',9,after=0,line=1.0)
fmt('Title',16,bold=True,before=0,after=10,line=1.15,align=C); fmt('Author',12,after=2,line=1.15,align=C)
fmt('Affiliation',11,italic=True,after=14,line=1.15,align=C)
fmt('Abstract Title',12,bold=True,after=4,line=1.15,align=L,keep=True)
fmt('Abstract',11,after=6,line=1.0,align=J); fmt('Keywords',11,after=4,line=1.0,align=L)
fmt('Heading 1',13,bold=True,before=16,after=8,line=1.15,align=L,keep=True)
fmt('Heading 2',12,bold=True,before=12,after=6,line=1.15,align=L,keep=True)
fmt('Heading 3',12,bold=False,italic=True,before=10,after=4,line=1.15,align=L,keep=True)
fmt('Table Caption',10.5,before=12,after=4,line=1.15,align=L,keep=True)
fmt('Panel',10,before=6,after=3,line=1.0,align=L,keep=True)
fmt('Table Note',9,before=4,after=12,line=1.0,align=J)
fmt('Reference',11,after=4,line=1.0,align=L,left=0.4,first=-0.4)
_ref=[x for x in S if x.name=='Reference' and x.type==1]
if _ref: _ref[0].paragraph_format.keep_together=True; _ref[0].paragraph_format.widow_control=True  # an entry (e.g. a long DOI line) never splits across pages
fmt('Image Caption',10,after=12,line=1.15,align=J); fmt('Captioned Figure',10,after=4,line=1.0,align=C,keep=True)
for st in S:
    if st.type==1 and st.name.startswith('Heading'): st.font.color.rgb=RGBColor(0,0,0)
for sec in d.sections:
    sec.page_width=Inches(8.27); sec.page_height=Inches(11.69)
    sec.left_margin=sec.right_margin=Inches(1); sec.top_margin=sec.bottom_margin=Inches(1)
# tables: booktabs rules, small font
def border(cell,**kw):
    tcPr=cell._tc.get_or_add_tcPr(); b=tcPr.find(qn('w:tcBorders'))
    if b is None: b=OxmlElement('w:tcBorders'); tcPr.append(b)
    for edge,sz in kw.items():
        e=b.find(qn('w:'+edge))
        if e is None: e=OxmlElement('w:'+edge); b.append(e)
        e.set(qn('w:val'),'single' if sz else 'nil'); e.set(qn('w:sz'),str(sz)); e.set(qn('w:space'),'0'); e.set(qn('w:color'),'000000')
W=6.27
for t in d.tables:
    t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    ncol=len(t.columns); nrow=len(t.rows)
    size=8.5 if ncol>=8 else 9
    # column widths proportional to longest content
    def tw_(s): return sum(1.45 if ch.isupper() else (0.6 if ch in ' .,()/:' else 1.0) for ch in s)
    body=[max([tw_(t.cell(r,c).text) for r in range(1,nrow)] or [1]) for c in range(ncol)]
    hw=[max((tw_(w)*1.12 for w in t.cell(0,c).text.split()),default=1) for c in range(ncol)]
    hlen=[tw_(t.cell(0,c).text)*1.12 for c in range(ncol)]
    wts=[max(min(bd,30),h,hl/3,5)+2.5 for bd,h,hl in zip(body,hw,hlen)]
    tot=sum(wts); widths=[W*w/tot for w in wts]
    tblPr=t._tbl.tblPr
    tw=tblPr.find(qn('w:tblW'))
    if tw is None: tw=OxmlElement('w:tblW'); tblPr.append(tw)
    tw.set(qn('w:type'),'dxa'); tw.set(qn('w:w'),str(int(W*1440)))
    lay=OxmlElement('w:tblLayout'); lay.set(qn('w:type'),'fixed'); tblPr.append(lay)
    grid=t._tbl.find(qn('w:tblGrid'))
    for gc,w in zip(grid.findall(qn('w:gridCol')),widths): gc.set(qn('w:w'),str(int(w*1440)))
    for r in range(nrow):
        for c in range(ncol):
            cell=t.cell(r,c); cell.width=Inches(widths[c])
            tcPr=cell._tc.get_or_add_tcPr(); mar=OxmlElement('w:tcMar')
            for side in ('left','right'):
                m=OxmlElement('w:'+side); m.set(qn('w:w'),'50'); m.set(qn('w:type'),'dxa'); mar.append(m)
            tcPr.append(mar)
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(1); p.paragraph_format.space_before=Pt(1); p.paragraph_format.line_spacing=1.0
                p.paragraph_format.keep_with_next=True
                for run in p.runs:
                    run.font.size=Pt(size); run.font.name=FONT
                    if r==0: run.font.bold=True
            border(cell,top=8 if r==0 else 0,bottom=8 if r==nrow-1 else (4 if r==0 else 0),left=0,right=0)
    # thin rule above each new horizon/model group (first column non-empty), except first data row
    for r in range(2,nrow):
        if t.cell(r,0).text.strip() and ncol>=6 and t.cell(0,0).text.strip() in ('h','Model'):
            for c in range(ncol): border(t.cell(r,c),top=2)
    trp=t.rows[0]._tr.get_or_add_trPr(); th=OxmlElement('w:tblHeader'); trp.append(th)
    for row in t.rows:
        cs=OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(cs)
# figures: centre, keep with caption
for p in d.paragraphs:
    if p.style.name in ('Captioned Figure',) or p._p.findall('.//'+qn('w:drawing')):
        p.alignment=C; p.paragraph_format.keep_with_next=True; p.paragraph_format.line_spacing=1.0
# page numbers in footer
from docx.oxml import parse_xml
sec=d.sections[0]; fp=sec.footer.paragraphs[0]; fp.alignment=C
for tag,txt in (('begin',None),('instr',' PAGE '),('end',None)):
    r=fp.add_run(); r.font.size=Pt(10); r.font.name=FONT
    if tag=='instr':
        it=OxmlElement('w:instrText'); it.set(qn('xml:space'),'preserve'); it.text=txt; r._r.append(it)
    else:
        fc=OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'),tag); r._r.append(fc)
d.core_properties.author='Satvik Sharma'; d.core_properties.title='Does GARCH-Based Volatility Improve Forecasts of the VIX Beyond Its Own Past?'
out=sys.argv[1] if len(sys.argv)>1 else 'VIX_GARCH_Manuscript.docx'
d.save('tmp_pre.docx')
import normalize_lib
if len(sys.argv)>2:
    import track_lib; track_lib.run('tmp_pre.docx','tmp_tc.docx'); normalize_lib.run('tmp_tc.docx',out)
else:
    normalize_lib.run('tmp_pre.docx',out); print('saved',out,len(d.tables),'tables')
