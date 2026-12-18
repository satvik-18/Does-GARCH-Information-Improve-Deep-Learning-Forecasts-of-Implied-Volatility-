"""Turns the typed author-year citations and reference list of the manuscript into
Mendeley citation fields (the CSL_CITATION format of the Mendeley Desktop plugin),
which Mendeley Cite converts into its own citations."""
import re, json, sys, copy, uuid
from lxml import etree
sys.path.insert(0, '/home/claude/repo/paper')
from refs import REFS

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
q = lambda t: '{%s}%s' % (W, t)
XML_SPACE = '{http://www.w3.org/XML/1998/namespace}space'

# ------------------------------------------------------------ CSL-JSON for every reference
BYKEY = {}
for k, au, y, t, j, v, i, p, doi in REFS:
    item = {'author': [{'family': f, 'given': g, 'dropping-particle': '', 'non-dropping-particle': '',
                        'parse-names': False, 'suffix': ''} for f, g in au],
            'issued': {'date-parts': [[str(y)]]}, 'title': t, 'id': k}
    if j == 'CONF':
        item.update({'type': 'paper-conference',
                     'container-title': '3rd International Conference on Learning Representations (ICLR 2015)',
                     'URL': 'https://arxiv.org/abs/1412.6980'})
    else:
        item.update({'type': 'article-journal', 'container-title': j, 'volume': v, 'page': p, 'DOI': doi})
        if i: item['issue'] = i
    BYKEY[(au[0][0], str(y))] = item

def cite_json(items, text):
    """items: list of (refitem, suppress_author)."""
    ci = []
    for n, (it, sup) in enumerate(items, 1):
        data = copy.deepcopy(it)            # one stable id per reference, shared by every citation of it
        u = str(uuid.uuid5(uuid.NAMESPACE_URL, 'vix-garch-manuscript/' + it['id']))   # unique per reference
        e = {'id': u, 'itemData': dict(data, id=u), 'uris': ['http://www.mendeley.com/documents/?uuid=' + u]}
        if sup: e['suppress-author'] = 1
        ci.append(e)
    return 'ADDIN CSL_CITATION ' + json.dumps({
        'citationItems': ci,
        'mendeley': {'formattedCitation': text, 'plainTextFormattedCitation': text, 'previouslyFormattedCitation': text},
        'properties': {'noteIndex': 0},
        'schema': 'https://github.com/citation-style-language/schema/raw/master/csl-citation.json'}, ensure_ascii=False)

# ------------------------------------------------------------ citation patterns
NAME = r"[A-Z][A-Za-z\-]+"
ONE = re.compile(r"^(" + NAME + r")(?: et al\.| (?:&|and) " + NAME + r")?, ((?:19|20)\d\d)$")
PAREN = re.compile(r"\(([A-Z][^()]*?(?:19|20)\d\d)\)")
NARR = re.compile(r"(" + NAME + r")(?: et al\.| and " + NAME + r")?(?:’s|'s)? (\(((?:19|20)\d\d)\))")

def find_cites(text):
    """Returns sorted list of (start, end, display_text, [(item, suppress)])."""
    out, problems = [], []
    for m in PAREN.finditer(text):
        parts = [s.strip() for s in m.group(1).split(';')]
        items = []
        for s in parts:
            mm = ONE.match(s)
            key = (mm.group(1), mm.group(2)) if mm else None
            if not key or key not in BYKEY:
                items = None; problems.append(m.group(0)); break
            items.append((BYKEY[key], False))
        if items:
            out.append((m.start(), m.end(), m.group(0), items))
    taken = [(a, b) for a, b, _, _ in out]
    for m in NARR.finditer(text):
        a, b = m.start(2), m.end(2)
        if any(a >= x and b <= y for x, y in taken):
            continue
        key = (m.group(1), m.group(3))
        if key not in BYKEY:
            problems.append(m.group(0)); continue
        out.append((a, b, m.group(2), [(BYKEY[key], True)]))
    return sorted(out), problems

# ------------------------------------------------------------ field construction
def mk_run(rpr, child):
    r = etree.Element(q('r'))
    if rpr is not None: r.append(copy.deepcopy(rpr))
    r.append(child); return r
def fld(kind):
    e = etree.Element(q('fldChar')); e.set(q('fldCharType'), kind); return e
def txt(s, tag='t'):
    e = etree.Element(q(tag)); e.text = s; e.set(XML_SPACE, 'preserve'); return e

def field_runs(rpr, instr, display):
    return [mk_run(rpr, fld('begin')), mk_run(rpr, txt(instr, 'instrText')),
            mk_run(rpr, fld('separate')), mk_run(rpr, txt(display)), mk_run(rpr, fld('end'))]

def main(src_dir):
    tree = etree.parse(src_dir + '/word/document.xml'); root = tree.getroot()
    body = root.find(q('body'))
    paras = list(body.iter(q('p')))
    ptext = lambda p: ''.join(t.text or '' for t in p.iter(q('t')))
    i_ref = next(i for i, p in enumerate(paras) if ptext(p).strip() == 'References')
    i_app = next(i for i, p in enumerate(paras) if ptext(p).strip().startswith('Appendix A'))
    n_fields = 0; cited = set(); problems = []
    for p in paras[:i_ref]:
        for r in list(p.iter(q('r'))):
            ts = r.findall(q('t'))
            if len(ts) != 1 or not ts[0].text: continue
            text = ts[0].text
            cites, prob = find_cites(text); problems += prob
            if not cites: continue
            rpr = r.find(q('rPr')); new = []; pos = 0
            for a, b, disp, items in cites:
                if a > pos: new.append(mk_run(rpr, txt(text[pos:a])))
                new += field_runs(rpr, cite_json(items, disp), disp)
                for it, _ in items: cited.add(it['id'])
                n_fields += 1; pos = b
            if pos < len(text): new.append(mk_run(rpr, txt(text[pos:])))
            parent = r.getparent(); idx = parent.index(r); parent.remove(r)
            for k, nr in enumerate(new): parent.insert(idx + k, nr)
    # bibliography: one field spanning all reference paragraphs
    refparas = [p for p in paras[i_ref + 1:i_app] if ptext(p).strip()]
    first, last = refparas[0], refparas[-1]
    rr = first.find(q('r')); rpr = rr.find(q('rPr')) if rr is not None else None
    ppr = first.find(q('pPr')); at = 1 if ppr is not None else 0
    for k, nr in enumerate([mk_run(rpr, fld('begin')),
                            mk_run(rpr, txt('ADDIN Mendeley Bibliography CSL_BIBLIOGRAPHY ', 'instrText')),
                            mk_run(rpr, fld('separate'))]):
        first.insert(at + k, nr)
    last.append(mk_run(rpr, fld('end')))
    tree.write(src_dir + '/word/document.xml', xml_declaration=True, encoding='UTF-8', standalone=True)
    allkeys = {it['id'] for it in BYKEY.values()}
    print('citation fields:', n_fields)
    print('references cited:', len(cited), 'of', len(allkeys), '| never cited:', sorted(allkeys - cited))
    print('unmatched citation-like text:', problems)
    print('bibliography field spans', len(refparas), 'paragraphs')

if __name__ == '__main__':
    main(sys.argv[1])
