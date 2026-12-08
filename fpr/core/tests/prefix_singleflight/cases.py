import os,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1])
def run(exe,on,rows,opts):
 p=root/'case.trace';p.write_text(''.join(' '.join(map(str,r))+'\n' for r in rows))
 env={k:v for k,v in os.environ.items() if not k.startswith(('PHYS_','FPR_','HERZ_'))}
 env.update(FPR_PREFILL_MIXED_CAP_HI='2048',FPR_PREFILL_MIXED_CAP_LO='4096',FPR_PREFILL_MIXED_HI_SEQS='16',HERZ_PREFIX_SINGLEFLIGHT=str(on),**opts)
 return subprocess.check_output([root/exe,p],env=env,text=True).strip().split(',')
print('case,disabled_rows,enabled_rows,held,disabled_p95_first_steps,enabled_p95_first_steps')
for name,n in [('warm4',4),('warm8',8),('warm30',30),('different',8),('no_cold_overlap',8),('cancel',8),('deadline',8),('bypass',8),('bypass62',62)]:
 prefix=131072; ext=0 if name=='no_cold_overlap' else 8192
 rows=[(0,1,prefix,256,1)]+[(100,i+2 if name=='different' else 1,prefix+ext,256,16) for i in range(n)]
 if name=='bypass62': rows=[(0,77,1024,256,1)]+[(100,1,16384,256,16) for i in range(n)]
 if name.startswith('bypass'): rows.append((100,55,0,180,12))
 opts={'CANCEL_LEADER':'1'} if name=='cancel' else {'COARSE_CLOCK':'1'} if name=='deadline' else {'CHECK_BYPASS':'1'} if name.startswith('bypass') else {}
 a=run('candidate',0,rows,opts); b=run('candidate',1,rows,opts)
 assert int(a[0])==0,(name,'followers held while disabled',a)
 if name in ('different','no_cold_overlap'): assert a==b,(name,a,b)
 else: assert int(b[0])>0,(name,b)
 if name.startswith('warm'): assert int(b[5])<int(a[5]),(name,a,b)
 print(','.join(map(str,[name,a[5],b[5],b[0],a[9],b[9]])))
