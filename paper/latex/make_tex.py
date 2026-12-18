"""Builds main.tex (BITS project-report front matter + the article) from src.md,
the pandoc markdown export of VIX_GARCH_Manuscript_revised_fixed.docx."""
import re, subprocess

SRC = open('src.md', encoding='utf-8').read().replace('\u00a0', ' ')
L = SRC.split('\n')

# ---------------------------------------------------------------- inline md -> LaTeX (tables, captions, notes)
def inl(s):
    s = s.strip()
    s = s.replace('\\*', '\x01')                       # escaped star = significance mark
    s = re.sub(r'\\([<>\[\]])', r'\1', s)
    s = s.replace('&', r'\&').replace('%', r'\%').replace('#', r'\#')
    s = s.replace('R²~OS,RW~', r'$R^2_{\mathrm{OS,RW}}$').replace('R²~OS~', r'$R^2_{\mathrm{OS}}$')
    s = re.sub(r'([A-Za-z]+)~([^~]+)~', lambda m: m.group(1) + r'$_{' + ('\\mathrm{' + m.group(2) + '}' if len(m.group(2)) > 1 else m.group(2)) + '}$', s)
    s = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', s)
    s = re.sub(r'\*(.+?)\*', r'\\textit{\1}', s)
    s = re.sub(r'"([^"]+)"', r"``\1''", s)
    s = s.replace('≥', r'$\geq$').replace('<', r'$<$').replace('>', r'$>$')
    s = s.replace('Δ', r'$\Delta$').replace('γ', r'$\gamma$').replace('²', r'\textsuperscript{2}')
    s = s.replace('†', r'\textsuperscript{\dag}').replace('\x01', r'\textsuperscript{*}')
    s = s.replace('−', r'$-$')
    s = s.replace('$$', '')                              # merge adjacent math fragments
    return s

def parse_pipe(rows):
    out = []
    for r in rows:
        if re.match(r'^\|[-:| ]+\|$', r.strip()):
            continue
        cells = [c.strip() for c in r.strip().strip('|').split('|')]
        out.append(cells)
    return out

def latex_table(cells, size):
    hdr, body = cells[0], cells[1:]
    ncol = len(hdr)
    def is_text(c):
        vals = [r[c] for r in body if r[c] and r[c] != '---']
        return sum(bool(re.search(r'[A-Za-z]{2,}', v)) for v in vals) > len(vals) / 2
    textcols = [is_text(c) for c in range(ncol)]
    if all(textcols): textcols[-1] = False
    def wid(c):
        b = max([len(r[c]) for r in body] + [1])
        h = max(len(w) for w in hdr[c].replace('**', '').split()) if hdr[c].strip('* ') else 1
        return max(b, h + 1, 5)
    xs = [c for c in range(ncol) if not textcols[c]]
    tot = sum(wid(c) for c in xs)
    spec = ''
    for c in range(ncol):
        if textcols[c]: spec += 'l'
        else: spec += r'>{\hsize=%.3f\hsize\raggedleft\arraybackslash}X' % (wid(c) * len(xs) / tot)
    lines = [r'\setlength{\tabcolsep}{4pt}', r'\begin{tabularx}{\linewidth}{@{}' + spec + r'@{}}', r'\toprule']
    hcells = []
    for c, h in enumerate(hdr):
        h = inl(h.replace('**', ''))
        hcells.append(h if spec_col(spec, c) == 'l' else h)
    lines.append(' & '.join(r'\textbf{' + h + '}' for h in hcells) + r' \\')
    lines.append(r'\midrule')
    first = True
    for r in body:
        if not first and r[0].strip() and hdr[0].replace('*', '') in ('h', 'Model'):
            lines.append(r'\addlinespace[3pt]')
        first = False
        lines.append(' & '.join(inl(x).replace(' (', '~(') for x in r) + r' \\')
    lines += [r'\bottomrule', r'\end{tabularx}']
    return '\n'.join(lines)

def spec_col(spec, c):
    toks = re.findall(r'l|>\{.*?\\arraybackslash\}X', spec)
    return 'l' if toks[c] == 'l' else 'X'

def table_block(block):
    m = re.match(r'^\*\*Table (\w+)\.\*\* (.*)$', block[0])
    num, title = m.group(1), m.group(2)
    widest = max((len(parse_pipe([r])[0]) for r in block if r.startswith('|') and not re.match(r'^\|[-:| ]+\|$', r)), default=0)
    size = r'\scriptsize' if widest >= 8 else r'\footnotesize'
    out = [r'\begin{table}[!htbp]', r'\centering', size,
           r'\caption*{\normalsize\textbf{Table ' + num + r'.} \textit{' + inl(title) + '}}']
    i = 1
    while i < len(block):
        l = block[i]
        if l.startswith('*Panel'):
            out.append(r'\par\smallskip{\raggedright\footnotesize\textit{' + inl(l.strip('*')) + r'}\par}\smallskip')
        elif l.startswith('|'):
            j = i
            while j < len(block) and block[j].startswith('|'):
                j += 1
            out.append(latex_table(parse_pipe(block[i:j]), size)); i = j; continue
        elif l.startswith('*Notes:*'):
            out.append(r'\par\smallskip\noindent\parbox{\linewidth}{\scriptsize\textit{Notes:} ' + inl(l[len('*Notes:*'):]) + '}')
        i += 1
    out.append(r'\end{table}')
    return '```{=latex}\n' + '\n'.join(out) + '\n```'

FIGS = {'1': 'fig1_vix_garch.png', '2': 'fig2_gain_loss.png', '3': 'fig3_april2025.png'}
def figure_block(line):
    cap = re.match(r'^!\[(.*)\]\(', line).group(1)
    m = re.match(r'Figure (\d)\. (.*)$', cap)
    n, rest = m.group(1), m.group(2)
    return ('```{=latex}\n' + r'\begin{figure}[!htbp]' + '\n' + r'\centering' + '\n'
            + r'\includegraphics[width=\linewidth]{figures/' + FIGS[n] + '}\n'
            + r'\caption*{\small\textbf{Figure ' + n + r'.} ' + inl(rest) + '}\n'
            + r'\end{figure}' + '\n```')

# ---------------------------------------------------------------- split the export
i_intro = L.index('# 1. Introduction')
i_refs = L.index('# References')
i_app = L.index('# Appendix A. Additional Results')
head = [l for l in L[:i_intro] if l.strip()]
abstract = head[head.index('Abstract') + 1]
keywords = [l for l in head if l.startswith('**Keywords')][0]
jel = [l for l in head if l.startswith('**JEL')][0]

def process(lines):
    out, i = [], 0
    while i < len(lines):
        l = lines[i]
        if re.match(r'^\*\*Table \w+\.\*\*', l):
            j = i
            while not lines[j].startswith('*Notes:*'):
                j += 1
            out.append(table_block([x for x in lines[i:j + 1] if x.strip()])); i = j + 1; continue
        if l.startswith('!['):
            out.append(figure_block(l))
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines) and lines[i].startswith('Figure '):   # duplicate caption paragraph
                i += 1
            continue
        out.append(l); i += 1
    return out

body = process(L[i_intro:i_refs])
refs = [l for l in L[i_refs + 1:i_app] if l.strip()]
app = process(L[i_app:])

md = []
md += ['```{=latex}', r'\begin{center}', r'{\LARGE\bfseries Does GARCH-Based Volatility Improve Forecasts of the VIX Beyond Its Own Past?\par}',
       r'\vspace{6pt}{\large Satvik Sharma\par}', r'\vspace{2pt}{\itshape Department of Economics and Finance, Birla Institute of Technology and Science, Pilani, Hyderabad Campus, India\par}',
       r'\end{center}', '```', '', '# Abstract {-}', '', abstract, '', keywords, '', jel, '']
md += body
md += ['', '```{=latex}', r'\FloatBarrier', '```', '', '# References {-}', '', '```{=latex}',
       r'\begingroup\small\setlength{\parindent}{-0.35in}\setlength{\leftskip}{0.35in}\setlength{\parskip}{3pt}', '```', '']
for r in refs:
    md += [r, '']
md += ['```{=latex}', r'\endgroup', r'\clearpage', '```', '']
md += app
body_md = '\n'.join(md)
body_md = body_md.replace(r'\mathbb{1}', r'\mathbf{1}')
open('body.md', 'w', encoding='utf-8').write(body_md)
subprocess.run(['pandoc', 'body.md', '-f', 'markdown+tex_math_dollars+raw_tex+raw_attribute', '-t', 'latex',
                '--wrap=preserve', '-o', 'body.tex'], check=True)

bt = open('body.tex', encoding='utf-8').read()
bt = re.sub(r'(?<![{/])(https://[^\s}]+)', lambda m: r'\url{' + m.group(1).replace('\\_', '_') + '}', bt)
open('body.tex', 'w', encoding='utf-8').write(bt)
pre = open('preamble.tex', encoding='utf-8').read()
front = open('front.tex', encoding='utf-8').read()
tex = pre + '\n\\begin{document}\n' + front + '\n' + open('body.tex', encoding='utf-8').read() + '\n\\end{document}\n'
open('main.tex', 'w', encoding='utf-8').write(tex)
print('main.tex written')
