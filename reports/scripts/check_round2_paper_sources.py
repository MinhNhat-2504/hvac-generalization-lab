"""Read public organizer sources only; retain evidence without changing paper."""
import concurrent.futures,hashlib,io,json,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'experiments/round2/public_research_20261205'
URLS={
 'template':'https://drive.google.com/uc?export=download&id=1NHtpV2Kwz39wuPDwA2FiyVWaQr7vGbWt',
 'openreview_group':'https://api2.openreview.net/groups?id=NeurIPS.cc%2F2026%2FWorkshop%2FSB26_Challenge',
 'openreview_invitations':'https://api2.openreview.net/invitations?id=NeurIPS.cc%2F2026%2FWorkshop%2FSB26_Challenge%2F-%2FSubmission'}
def fetch(item):
    name,url=item
    try:
        with urllib.request.urlopen(url,timeout=20) as r:data=r.read(10000000)
        (OUT/(name+'.bin')).write_bytes(data)
        result=dict(url=url,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        if name=='template':
            z=zipfile.ZipFile(io.BytesIO(data));matches=[]
            for n in z.namelist():
                if n.endswith('.tex'):
                    lines=z.read(n).decode(errors='replace').splitlines()
                    matches.extend(dict(file=n,line=i+1,text=line) for i,line in enumerate(lines) if any(w in line.lower() for w in ('january','november','maximum','minimum','round two')))
            result['requirement_lines']=matches
        else:
            d=json.loads(data);result['response']=d
        return name,result
    except Exception as e:return name,dict(url=url,error=str(e))
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=dict(pool.map(fetch,URLS.items()))
    (OUT/'organizer_sources.json').write_text(json.dumps(results,indent=2));
    for k,v in results.items():print(k,json.dumps({n:x for n,x in v.items() if n!='response'})[:2800])
if __name__=='__main__':main()
