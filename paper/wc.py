import re
s=open('manuscript.md',encoding='utf-8').read()
s=re.sub(r'^---.*?---\n','',s,flags=re.S)
s=re.sub(r'\$\$.*?\$\$','',s,flags=re.S)
s=re.sub(r'!\[.*?\]\(.*?\)\{.*?\}','',s,flags=re.S)
s=re.sub(r'\{\{.*?\}\}','',s)
s=re.sub(r'^:::.*$','',s,flags=re.M)
s=re.sub(r'\$[^$]*\$','X',s)
parts=re.split(r'^# ',s,flags=re.M)
tot=0
def n(t): return len([w for w in re.sub(r'^#+ .*$','',t,flags=re.M).split() if re.search(r'\w',w)])
pre=parts[0]
ab=pre.split('Abstract',1)[1].split('**Keywords',1)[0]; print('abstract',n(ab))
for p in parts[1:]:
    title=p.split('\n',1)[0]; body=p.split('\n',1)[1]
    if title.startswith('5.'):
        subs=re.split(r'^## ',body,flags=re.M)
        for sp in subs[1:]:
            print('  ',sp.split('\n',1)[0],n(sp.split('\n',1)[1]))
    c=n(body); print(title,c)
    if not title.startswith(('References','Appendix')): tot+=c
print('MAIN TEXT TOTAL',tot)
