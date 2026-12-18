import zipfile, sys, shutil
from lxml import etree
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'; M='http://schemas.openxmlformats.org/officeDocument/2006/math'
ORD={
 (W,'pPr'):'pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange'.split(),
 (W,'rPr'):'rStyle rFonts b bCs i iCs caps smallCaps strike dstrike outline shadow emboss imprint noProof snapToGrid vanish webHidden color spacing w kern position sz szCs highlight u effect bdr shd fitText vertAlign rtl cs em lang eastAsianLayout specVanish oMath'.split(),
 (W,'style'):'name aliases basedOn next link autoRedefine hidden uiPriority semiHidden unhideWhenUsed qFormat locked personal personalCompose personalReply rsid pPr rPr tblPr trPr tcPr tblStylePr'.split(),
 (W,'tblPr'):'tblStyle tblpPr tblOverlap bidiVisual tblStyleRowBandSize tblStyleColBandSize tblW jc tblCellSpacing tblInd tblBorders shd tblLayout tblCellMar tblLook tblCaption tblDescription'.split(),
 (W,'tcPr'):'cnfStyle tcW gridSpan hMerge vMerge tcBorders shd noWrap tcMar textDirection tcFitText vAlign hideMark'.split(),
 (W,'tcBorders'):'top start left bottom end right insideH insideV tl2br tr2bl'.split(),
 (W,'tcMar'):'top start left bottom end right'.split(),
 (M,'dPr'):'begChr sepChr endChr grow shp ctrlPr'.split(),
 (M,'rPr'):'lit nor scr sty brk aln'.split(),
}
def fix(root):
    for el in root.iter():
        if not isinstance(el.tag,str): continue
        q=etree.QName(el)
        key=(q.namespace,q.localname)
        if key in ORD:
            order=ORD[key]; kids=list(el)
            def rank(k):
                ln=etree.QName(k).localname if isinstance(k.tag,str) else ''
                return order.index(ln) if ln in order else len(order)
            srt=sorted(kids,key=rank)   # stable
            if srt!=kids:
                for k in kids: el.remove(k)
                for k in srt: el.append(k)
            if key==(W,'rPr') and el.text and el.text.strip(): el.text=None
        if key==(M,'rPr'):
            if el.find('{%s}nor'%M) is not None:
                for k in el.findall('{%s}sty'%M)+el.findall('{%s}scr'%M): el.remove(k)
        if key==(W,'tblPr'):
            ls=el.findall('{%s}tblLayout'%W)
            for k in ls[:-1]: el.remove(k)
        if key==(W,'pgMar'):
            for a,v in (('header','720'),('footer','720'),('gutter','0')):
                if el.get('{%s}%s'%(W,a)) is None: el.set('{%s}%s'%(W,a),v)
        if key==(W,'nsid'):
            v=el.get('{%s}val'%W)
            if v and len(v)<8: el.set('{%s}val'%W,v.rjust(8,'0'))
    return root
def run(src,dst):
    zin=zipfile.ZipFile(src); zout=zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED)
    for it in zin.infolist():
        if it.filename.endswith('/'): continue
        data=zin.read(it.filename)
        if it.filename.endswith('.xml') and it.filename.startswith('word/'):
            root=etree.fromstring(data); fix(root)
            if it.filename=='word/settings.xml':
                z=root.find('{%s}zoom'%W)
                if z is not None: root.remove(z); root.insert(0,z)
                SORD='writeProtection view zoom removePersonalInformation removeDateAndTime doNotDisplayPageBoundaries displayBackgroundShape printPostScriptOverText printFractionalCharacterWidth printFormsData embedTrueTypeFonts embedSystemFonts saveSubsetFonts saveFormsData mirrorMargins alignBordersAndEdges bordersDoNotSurroundHeader bordersDoNotSurroundFooter gutterAtTop hideSpellingErrors hideGrammaticalErrors activeWritingStyle proofState formsDesign attachedTemplate linkStyles stylePaneFormatFilter stylePaneSortMethod documentType mailMerge revisionView trackRevisions doNotTrackMoves doNotTrackFormatting documentProtection autoFormatOverride styleLockTheme styleLockQFSet defaultTabStop autoHyphenation consecutiveHyphenLimit hyphenationZone doNotHyphenateCaps showEnvelope summaryLength clickAndTypeStyle defaultTableStyle evenAndOddHeaders bookFoldRevPrinting bookFoldPrinting bookFoldPrintingSheets drawingGridHorizontalSpacing drawingGridVerticalSpacing displayHorizontalDrawingGridEvery displayVerticalDrawingGridEvery doNotUseMarginsForDrawingGridOrigin drawingGridHorizontalOrigin drawingGridVerticalOrigin doNotShadeFormData noPunctuationKerning characterSpacingControl printTwoOnOne strictFirstAndLastChars noLineBreaksAfter noLineBreaksBefore savePreviewPicture doNotValidateAgainstSchema saveInvalidXml ignoreMixedContent alwaysShowPlaceholderText doNotDemarcateInvalidXml saveXmlDataOnly useXSLTWhenSaving saveThroughXslt showXMLTags alwaysMergeEmptyNamespace updateFields hdrShapeDefaults footnotePr endnotePr compat docVars rsids mathPr attachedSchema themeFontLang clrSchemeMapping doNotIncludeSubdocsInStats doNotAutoCompressPictures forceUpgrade captions readModeInkLockDown smartTagType schemaLibrary shapeDefaults doNotEmbedSmartTags decimalSymbol listSeparator'.split()
                kids=list(root)
                rk=lambda k: SORD.index(etree.QName(k).localname) if isinstance(k.tag,str) and etree.QName(k).localname in SORD else len(SORD)
                for k in kids: root.remove(k)
                for k in sorted(kids,key=rk): root.append(k)
            data=etree.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True)
        zout.writestr(it.filename,data)
    zout.close()
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
