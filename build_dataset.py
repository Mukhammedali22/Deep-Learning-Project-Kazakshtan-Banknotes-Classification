import os,sys,glob,hashlib,re,random,collections
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from PIL import Image,ImageOps
from pillow_heif import register_heif_opener
from kzt.data import dhash
register_heif_opener()
K="Kazakh Banknote Image Dataset (KBID)"; N="Kazakhstan_Banknotes_Dataset"; OUT="data/public"; DROP={2,2000,20000}  # not in the project class list

def info(p):
    b=open(p,'rb').read()
    return hashlib.md5(b).hexdigest(), b[4:12]==b'ftypheic'

def convert(job):
    src,dst,box=job
    im=Image.open(src); o=im.getexif().get(274,1); heic=im.format=='HEIF'
    im.draft('RGB',(1024,1024))
    im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((1024,1024),Image.LANCZOS)
    os.makedirs(os.path.dirname(dst),exist_ok=True); im.save(dst,quality=92)
    dh=dhash(dst)
    if box:  # YOLO boxes refer to stored pixels, so rotate them together with the image
        x,y,w,h=box
        if o==3: x,y=1-x,1-y
        elif o==6: x,y,w,h=1-y,x,h,w
        elif o==8: x,y,w,h=y,1-x,h,w
        x0,x1=max(0,x-w/2),min(1,x+w/2); y0,y1=max(0,y-h/2),min(1,y+h/2)
        box=((x0+x1)/2,(y0+y1)/2,x1-x0,y1-y0)
    return dh,im.size,o,box

def main():
    assert not os.path.exists(OUT), OUT+" already exists"
    rows=[]
    for p in sorted(glob.glob(glob.escape(N)+"/*/*/*.jpg")):
        p=p.replace('\\','/'); _,osplit,folder,name=p.split('/')
        v=int(folder.split('_')[0]); t=p[:-4]+'.txt'
        L=[tuple(map(float,l.split()[1:5])) for l in open(t) if l.strip()]
        rows.append(dict(src=p,source='kzbd',value=v,series='',stem=name[:-4],num=int(name[:-4].split('_')[-1]),
                         box=max(L,key=lambda b:b[2]*b[3]) if L else None))
    rows=[r for r in rows if r["value"] not in DROP]
    mix=[]
    for p in sorted(glob.glob(glob.escape(K)+"/images/**/*.jpg",recursive=True)):
        p=p.replace('\\','/'); parts=p[len(K)+1:].split('/')
        if parts[1]=='Mix': mix.append(p); continue
        if int(parts[1]) in DROP: continue
        series=parts[2] if len(parts)==4 else 'current'
        rows.append(dict(src=p,source='kbid',value=int(parts[1]),series=series,stem=f"{series}_{parts[-1][:-4]}",num=int(parts[-1][:-4]),box=None))
    with ProcessPoolExecutor(6) as ex:
        inf=list(ex.map(info,[r['src'] for r in rows],chunksize=16))
        seen={}; keep=[]; dups=[]
        for r,(md5,heic) in zip(rows,inf):
            r['heic']=heic
            if md5 in seen: dups.append(dict(removed=r['src'],kept=seen[md5]['src'],same_class=r['value']==seen[md5]['value'])); continue
            seen[md5]=r; keep.append(r)
        for r in keep:
            r['cls']=f"{r['value']}_tenge"
            r['tmp']=f"{OUT}/_tmp/{r['cls']}/{r['source']}_{r['stem']}.jpg"
        assert len({r['tmp'] for r in keep})==len(keep)
        for r,(dh,size,o,box) in zip(keep,ex.map(convert,[(r['src'],r['tmp'],r['box']) for r in keep],chunksize=8)):
            r.update(dh=dh,w=size[0],h=size[1],exif=o,box=box)
        list(ex.map(convert,[(p,f"data/mix_unlabeled/{os.path.basename(p)}",None) for p in mix],chunksize=8))
    # split: blocks of 10 consecutive shots and identical-looking images never cross splits
    parent={}
    def find(a):
        while parent.setdefault(a,a)!=a: parent[a]=parent[parent[a]]; a=parent[a]
        return a
    for r in keep:
        r['block']=(r['cls'],r['source'],r['series'],(r['num']-1)//10)
        parent[find(('h',r['dh']))]=find(r['block'])
    strata=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in keep: strata[(r['cls'],r['source'],r['series'])][find(r['block'])].append(r)
    rng=random.Random(42)
    for key in sorted(strata):
        groups=list(strata[key].values()); rng.shuffle(groups)
        total=sum(map(len,groups)); target={'train':.8*total,'val':.2*total}; got=collections.Counter()
        for g in sorted(groups,key=len,reverse=True):
            s=max(target,key=lambda k:(target[k]-got[k])/target[k]); got[s]+=len(g)
            for r in g: r['split']=s
    out=[]
    for r in keep:
        dst=f"{OUT}/{r['split']}/{r['cls']}/{os.path.basename(r['tmp'])}"
        os.makedirs(os.path.dirname(dst),exist_ok=True); os.replace(r['tmp'],dst)
        b=r['box'] or ('','','','')
        out.append(dict(path=dst[len(OUT)+1:],split=r['split'],cls=r['cls'],value=r['value'],source=r['source'],series=r['series'],
                        original=r['src'],width=r['w'],height=r['h'],box_x=b[0],box_y=b[1],box_w=b[2],box_h=b[3]))
    for root,dirs,files in os.walk(OUT+"/_tmp",topdown=False): os.rmdir(root)
    m=pd.DataFrame(out); m.to_csv(OUT+"/manifest.csv",index=False)
    pd.DataFrame(dups).to_csv(OUT+"/removed_duplicates.csv",index=False)
    a=m.groupby(['cls','source']).size().unstack(fill_value=0); b=m.groupby(['cls','split']).size().unstack()[['train','val']]
    t=a.join(b); t['total']=a.sum(axis=1); t.loc['TOTAL']=t.sum(); t.to_csv(OUT+"/class_counts.csv")
    print(t.to_string()); print("mix",len(mix),"dups removed",len(dups),"cross-class dups",sum(not d['same_class'] for d in dups),"heic",sum(r['heic'] for r in keep))
    print("exif",collections.Counter((r['source'],r['exif']) for r in keep))

if __name__=='__main__': main()
