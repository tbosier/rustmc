import glob,sys,os
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools import subset
S,W,O=sys.argv[1:]
chars=set(map(chr,range(0x20,0x7f)))|set(map(chr,range(0xa0,0x100)))|set("\u2013\u2014\u2018\u2019\u201c\u201d\u2026\u2022\u2212\u2192\u2190\u2264\u2265\u00d7\u03a3\u03bb\u03c3\u03bc\u207b\u2081\u2500\u2502\u2032")
for f in glob.glob(W+"/docs/**/*.md",recursive=True)+glob.glob(W+"/examples/*.py"): chars|={c for c in open(f).read() if ord(c)>126}
for src,out,limits in (("librefranklin-LibreFranklin.ttf","rustmc-sans",{"wght":(400,700)}),("sourceserif4-SourceSerif4.ttf","rustmc-serif",{"opsz":14,"wght":(400,700)}),("sourceserif4-SourceSerif4-Italic.ttf","rustmc-serif-italic",{"opsz":14,"wght":(400,700)}),("sourcecodepro-SourceCodePro.ttf","rustmc-code",{"wght":(400,700)})):
    f=instantiateVariableFont(TTFont(f"{S}/ttf/{src}"),limits); f.save(f"{S}/ttf/tmp.ttf"); f=TTFont(f"{S}/ttf/tmp.ttf",lazy=False); have=set(f.getBestCmap())
    o=subset.Options(); o.flavor="woff2"; o.layout_features=["kern","liga","mark","mkmk","ccmp","locl","tnum","lnum"]
    s=subset.Subsetter(o); s.populate(unicodes=[ord(c) for c in chars]); s.subset(f)
    for r in f['name'].names:
        if r.nameID in (1,3,4,6,16,25): r.string='Rustmc'+out[6:].title().replace('-','')
    f.flavor="woff2"; f.save(f"{O}/{out}.woff2")
    print(out,os.path.getsize(f"{O}/{out}.woff2"),"missing:","".join(sorted(c for c in chars if ord(c) not in have and ord(c)>126)))

# average advance over English letter frequencies, for matched fallbacks
F=dict(zip("etaoinshrdlucmfwypvbgkjqxz ",[12.7,9.1,8.2,7.5,7,6.7,6.3,6.1,6,4.3,4,2.8,2.8,2.4,2.2,2.4,2,1.9,1,1.5,2,.8,.15,.1,.15,.07,19]))
def m(p,w=None):
    f=TTFont(p,lazy=False)
    if w and "fvar" in f: f=instantiateVariableFont(f,{"wght":w})
    c=f.getBestCmap(); h=f["hmtx"]; u=f["head"].unitsPerEm; o=f["hhea"]
    return sum(v*h[c[ord(k)]][0] for k,v in F.items())/sum(F.values())/u, o.ascent/u, -o.descent/u, o.lineGap/u
L="/usr/share/fonts/liberation/Liberation"
for n,w,fb in (("rustmc-sans",400,"Sans-Regular"),("rustmc-sans",600,"Sans-Bold"),("rustmc-serif",400,"Serif-Regular"),("rustmc-code",400,"Mono-Regular")):
    a=m(f"{O}/{n}.woff2",w); b=m(L+fb+".ttf"); r=a[0]/b[0]
    print(f"{n} {w} vs {fb}: size-adjust {100*r:.1f}% ascent-override {100*a[1]/r:.1f}% descent-override {100*a[2]/r:.1f}% line-gap {100*a[3]/r:.1f}%")
