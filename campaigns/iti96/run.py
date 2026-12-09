"""Restartable WSL campaign; one atomic record per fully paired noise realization."""
import argparse, collections, datetime, fcntl, hashlib, json, os, resource
from pathlib import Path
import shutil, signal, sqlite3, sys, time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
from model import Decoder, MODES, PHYSICAL, N, SIGMA, TAU, means, receive, wave, np

HERE=Path(__file__).resolve().parent
DEFAULT=HERE.parents[1]/'outputs/iti96_win_20261209'
ENTROPY=int.from_bytes(hashlib.sha256(b'iti96:windows:noise:v1:20261209').digest()[:16],'big')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bh(v):return hashlib.sha256(np.packbits(v,bitorder='little').tobytes()).hexdigest()
def atomic(p,obj):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:json.dump(obj,f,indent=1,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def bank():
    fix=json.loads((HERE/'fixture.json').read_text())
    if sha(HERE/'legal_bank.npz')!=fix['sha256']:raise ValueError('word bank checksum mismatch')
    with np.load(HERE/'legal_bank.npz',allow_pickle=False) as f:
        ids=f['ids']
        assert np.array_equal(np.sort(ids[ids>=0]),np.arange(N)) and (ids<0).sum()==144
        arms={a:(np.unpackbits(f['words'+a],axis=1,count=N,bitorder='little'),Decoder(f['r'+a],f['c'+a])) for a in 'ABCD'}
    return ids,arms,fix
def grid(w,ids):
    v=np.zeros(ids.shape,np.uint8);active=ids>=0;v[active]=w[ids[active]];return v
def check(ids,arms,fix):
    noise=np.random.default_rng(916491).standard_normal(ids.shape);active=ids>=0;n=0
    for a,(words,f) in arms.items():
        if any(f.syndrome(w) for w in words):raise ValueError('non-codeword in bank')
        first,final=receive(wave(grid(words[0],ids),noise,'nominal'),ids,f)
        for m in MODES:
            ll,w,it,sy=final[m]
            if [bh(first[m[0]][0][active]>0),bh(ll),bh(w),it,sy]!=fix['gold'][a+m]:
                raise ValueError('canonical Mac fixture mismatch: '+a+m)
            n+=1
    return n
def case(i,ids,arms):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(ENTROPY,spawn_key=(i,))))
    noise=rng.standard_normal(ids.shape);act=ids>=0;rows=[];diag=[]
    for a,(words,f) in arms.items():
        w=words[i%len(words)];gr=grid(w,ids);mu=means(gr)
        for phys in PHYSICAL:
            y=wave(gr,noise,phys);first,final=receive(y,ids,f)
            # After reception only. Same confidence bins under both cancellation arms.
            ll=np.abs(first['M'][0]);neighbor=np.full_like(ll,np.inf)
            neighbor[1:]=np.minimum(neighbor[1:],ll[:-1]);neighbor[:-1]=np.minimum(neighbor[:-1],ll[1:])
            bins=np.searchsorted([2.,6.],neighbor,side='right')
            bad={k:(v[0]>0)!=gr for k,v in first.items()}
            for j in range(3):
                mask=act&(bins==j);x=bad['M'][mask];z=bad['L'][mask]
                diag.append([a,phys,j,int(mask.sum()),int((x&~z).sum()),int((~x&z).sum()),
                     float(np.square(first['M'][1][mask]-mu[mask]).sum()),float(np.square(first['L'][1][mask]-mu[mask]).sum())])
            wrong={m:int(np.count_nonzero(final[m][1]!=w)) for m in MODES}
            for m in MODES:
                detected,_,it,sy=final[m]
                rows.append([a,phys,m,int(np.count_nonzero(detected!=w)),wrong[m],it,sy,
                      int(wrong['MMM']>0 and not wrong[m]),int(not wrong['MMM'] and wrong[m]>0),
                      int(wrong['LLL']>0 and not wrong[m]),int(not wrong['LLL'] and wrong[m]>0)])
    assert len(rows)==48 and len(diag)==48
    return rows,diag
def profile():return dict(wall_hours=96,SNR_dB=12.25,nominal_physical_ITI=.35,NLTS_T=TAU,windows_noise_key=hex(ENTROPY),
    physical=list(PHYSICAL),modes=list(MODES),matrix=list('ABCD'),fixed_payloads=60,LDPC_bit_count=N,
    interpretation='Noise repetitions conditional on 60 fixed synthetic payloads, paired across arms. Not independent fresh user payloads. LDPC endpoint FER is word mismatch after 20/re-detect/40, not final payload FSR or returned BER.',
    code={p:sha(HERE/p) for p in ('run.py','model.py','fixture.json')},numpy=np.__version__)
def progress(root,db,state,clock,n,elapsed=None):
    q=db.execute('select a,p,m,sum(det),sum(berr),sum(berr>0),sum(sy=0 and berr>0),sum(rescue),sum(loss),sum(rl),sum(ll) from scores group by a,p,m')
    table={a+'/'+p+'/'+m:dict(n=n,det_errors=de,det_BER=de/(N*n),ldpc_bit_errors=be,ldpc_word_failures=fail,ldpc_word_FER=fail/n,
        wrong_with_zero_syndrome=zw,rescued_vs_MMM=rs,lost_vs_MMM=lo,rescued_vs_LLL=rl,lost_vs_LLL=ll) for a,p,m,de,be,fail,zw,rs,lo,rl,ll in q}
    diags={a+'/'+p+'/'+str(j):dict(cells=c,corrected_cells=rs,new_bad_cells=lo,matched_MSE=ms/c if c else None,weak_MSE=ls/c if c else None)
        for a,p,j,c,rs,lo,ms,ls in db.execute('select a,p,j,sum(cells),sum(fixed),sum(lost),sum(sq_m),sum(sq_l) from diag group by a,p,j')}
    atomic(root/'progress.json',dict(state=state,scored_noise_draws=n,distinct_payloads=min(n,60),clock=clock,
        snapshot_at=time.time(),last_seconds=elapsed,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
        metrics=table,diagnostics=diags))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['check','run','status']);ap.add_argument('--output',type=Path,default=DEFAULT)
    ap.add_argument('--packets',type=int,help='stop after this many additional complete draws; deadline unchanged')
    args=ap.parse_args();root=args.output.resolve()
    if args.command=='status':
        z=json.loads((root/'progress.json').read_text());print(json.dumps({k:v for k,v in z.items() if k not in ('metrics','diagnostics')},indent=2));print('Detailed rates:',root/'progress.json');return
    ids,arms,fix=bank()
    if args.command=='check':
        ct=check(ids,arms,fix);print(f'PASS: {ct} canonical paths; 60 payloads x 4 legal LDPC words; 36,102 bits + 144 guards');return
    if args.packets is not None and args.packets<=0:ap.error('--packets must be positive')
    root.mkdir(exist_ok=True,parents=True);lock=(root/'lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=profile();sp=root/'protocol.json'
    if sp.exists():
        if json.loads(sp.read_text())!=spec:raise ValueError('protocol or runtime changed; keep the old results separate')
    else:check(ids,arms,fix);atomic(sp,spec)
    cp=root/'clock.json'
    if not cp.exists():
        now=time.time();atomic(cp,dict(start=now,end=now+96*3600))
    clock=json.loads(cp.read_text());db=sqlite3.connect(root/'results.sqlite');db.executescript("""
    CREATE TABLE IF NOT EXISTS packets(i INTEGER PRIMARY KEY,word_id INTEGER,seconds REAL);
    CREATE TABLE IF NOT EXISTS scores(i INTEGER,a TEXT,p TEXT,m TEXT,det INTEGER,berr INTEGER,it INTEGER,sy INTEGER,rescue INTEGER,loss INTEGER,rl INTEGER,ll INTEGER, PRIMARY KEY(i,a,p,m));
    CREATE TABLE IF NOT EXISTS diag(i INTEGER,a TEXT,p TEXT,j INTEGER,cells INTEGER,fixed INTEGER,lost INTEGER,sq_m REAL,sq_l REAL, PRIMARY KEY(i,a,p,j));
    """)
    n,last=db.execute('select count(*),max(i) from packets').fetchone();assert last is None or last==n-1
    assert db.execute('select count(*) from scores').fetchone()[0]==48*n and db.execute('select count(*) from diag').fetchone()[0]==48*n
    start_n=n;state='running';last_sec=None;progress(root,db,state,clock,n)
    def stop(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        while True:
            if clock['end']-time.time()<max(1,1.5*(last_sec or 0)):state='finished_time_budget';break
            if shutil.disk_usage(root).free<2*1024**3:state='paused_low_disk';break
            before=time.perf_counter();rows,diagnostics=case(n,ids,arms);last_sec=time.perf_counter()-before
            with db:
                db.executemany('insert into scores values(?,?,?,?,?,?,?,?,?,?,?,?)',[(n,*r) for r in rows])
                db.executemany('insert into diag values(?,?,?,?,?,?,?,?,?)',[(n,*r) for r in diagnostics])
                db.execute('insert into packets values(?,?,?)',(n,n%60,last_sec))
            n+=1;print(time.strftime('%F %T'),f'complete={n}, last={last_sec:.2f}s',flush=True)
            if n==1 or n%10==0:progress(root,db,'running',clock,n,last_sec)
            if args.packets and n-start_n>=args.packets:state='paused_packet_limit';break
    except KeyboardInterrupt:state='paused_interrupt'
    except Exception:state='failed';raise
    finally:progress(root,db,state,clock,n,last_sec);db.close()
if __name__=='__main__':main()
