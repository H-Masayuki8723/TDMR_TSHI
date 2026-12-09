"""Read-only summary of committed packets, including a currently active run."""
from pathlib import Path
import argparse,datetime,sqlite3,json,time
ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);args=ap.parse_args();root=args.directory.resolve()
db=sqlite3.connect((root/'results.sqlite').as_uri()+'?mode=ro',uri=True)
db.execute('begin')
n,mean=db.execute('select count(*),avg(seconds) from packets').fetchone()
clock=json.loads((root/'clock.json').read_text());end=datetime.datetime.fromtimestamp(clock['end']).astimezone()
print(f'paired noise draws={n}, distinct payloads={min(60,n)}, deadline={end.isoformat(timespec="seconds")}')
if mean:print(f'mean elapsed={mean:.2f}s/draw, rough additional if running continuously={max(0,int((clock["end"]-time.time())/mean))}')
print('physical matrix schedule  draws  detector_BER  LDPC_word_FER  fixed/lost_vs_MMM  wrong_zero_syndrome')
for p,a,m,k,d,f,x,y,z in db.execute('select p,a,m,count(*),sum(det),sum(berr>0),sum(rescue),sum(loss),sum(berr>0 and sy=0) from scores group by p,a,m order by p,a,m'):
    print(f'{p:8s} {a} {m:4s} {k:6d}  {d/(36102*k):.5g}  {f}/{k}={f/k:.5g}  {x}/{y}  {z}')
print('Endpoint is an LDPC word, not returned payload BER or sector FSR. Bin breakdown: progress.json / diagnostics.')
