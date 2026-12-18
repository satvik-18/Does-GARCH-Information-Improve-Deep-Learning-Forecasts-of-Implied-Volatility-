"""Turns runs styled TCIns / TCDel (pandoc custom character styles) into Word tracked insertions / deletions."""
import zipfile, copy
from lxml import etree
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
q=lambda t:'{%s}%s'%(W,t)
AUTHOR='Claude'; DATE='2026-11-24T05:30:00Z'
def run(src,dst):
    zin=zipfile.ZipFile(src)
    sty=etree.fromstring(zin.read('word/styles.xml'))
    ids={}
    for s in sty.findall(q('style')):
        n=s.find(q('name'))
        if n is not None and n.get(q('val')) in ('TCIns','TCDel'): ids[s.get(q('styleId'))]=n.get(q('val'))
    assert len(ids)==2, ids
    doc=etree.fromstring(zin.read('word/document.xml'))
    nid=[9000]; counts={'TCIns':0,'TCDel':0}
    for r in list(doc.iter(q('r'))):
        rpr=r.find(q('rPr'))
        if rpr is None: continue
        rs=rpr.find(q('rStyle'))
        if rs is None or rs.get(q('val')) not in ids: continue
        kind=ids[rs.get(q('val'))]; rpr.remove(rs)
        if len(rpr)==0: r.remove(rpr)
        if kind=='TCDel':
            for t in r.findall(q('t')):
                t.tag=q('delText'); t.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
        for t in r.findall(q('t'))+r.findall(q('delText')):
            if t.text and '¤' in t.text:
                t.text=t.text.replace('¤',' '); t.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
        par=r.getparent(); prev=r.getprevious()
        tag=q('ins') if kind=='TCIns' else q('del')
        if prev is not None and prev.tag==tag:   # merge into the wrapper just before
            prev.append(r)
        else:
            w=etree.Element(tag); w.set(q('id'),str(nid[0])); nid[0]+=1
            w.set(q('author'),AUTHOR); w.set(q('date'),DATE)
            par.replace(r,w); w.append(r); counts[kind]+=1
    print('tracked wrappers',counts)
    zout=zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED)
    for it in zin.infolist():
        if it.filename.endswith('/'): continue
        data=zin.read(it.filename)
        if it.filename=='word/document.xml': data=etree.tostring(doc,xml_declaration=True,encoding='UTF-8',standalone=True)
        zout.writestr(it.filename,data)
    zout.close()
