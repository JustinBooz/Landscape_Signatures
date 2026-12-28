"""Root-owned GPU engineering command accounting; call through shared RAM gate.
A private child session only is terminated on bounds; unrelated services untouched.
"""
import datetime,hashlib,json,os,resource,shutil,signal,subprocess,sys,time
from pathlib import Path

admission_path,out_s,*cmd=sys.argv[1:]
admission_path=Path(admission_path);a=json.loads(admission_path.read_text());out=Path(out_s)
assert a['purpose']=='development_resource_timing_only' and a['actual_authorized'] is True
assert cmd==a['command'] and str(out)==a['operation_directory'] and not out.exists()
c=a['caps'];start=time.monotonic()
for p,h in a['source_sha256'].items():
 assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h, p

def mem_available():
 for line in Path('/proc/meminfo').read_text().splitlines():
  if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
assert mem_available()>=c['host_free_floor_bytes']
assert shutil.disk_usage(out.parent).free>=c['disk_free_floor_bytes']
out.mkdir();cpus=sorted(os.sched_getaffinity(0))[:c['cpu_affinity_count']]
env=os.environ.copy()
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 env[key]=str(c['numerical_library_threads'])
env['PYTHONDONTWRITEBYTECODE']='1';env['HF_HUB_OFFLINE']='1';env['TRANSFORMERS_OFFLINE']='1'
def preexec():
 os.sched_setaffinity(0,cpus)
 resource.setrlimit(resource.RLIMIT_CPU,(c['cpu_seconds'],c['cpu_seconds']+1))

def tree_bytes():
 total=0
 for p in out.rglob('*'):
  try:
   if p.is_file():total+=p.stat().st_size
  except FileNotFoundError:pass
 return total

def dump(name,obj):
 (out/name).write_text(json.dumps(obj,indent=2)+'\n')
dump('start.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=cmd,
 admission_sha256=hashlib.sha256(admission_path.read_bytes()).hexdigest(),caps=c,cpu_affinity=cpus,
 wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
peak_rss=peak_vram=peak_output=0;peak_io={k:0 for k in ('rchar','wchar','read_bytes','write_bytes')}
reason=None;sample_count=0;last_live=None
with (out/'stdout.log').open('wb') as sout,(out/'stderr.log').open('wb') as serr:
 child=subprocess.Popen(cmd,env=env,stdout=sout,stderr=serr,start_new_session=True,preexec_fn=preexec)
 dump('process.json',dict(pid=child.pid,process_group=child.pid))
 while True:
  pid,status,ru=os.wait4(child.pid,os.WNOHANG)
  if pid:break
  members=[];rss=0;ios={k:0 for k in peak_io}
  for proc in Path('/proc').iterdir():
   if not proc.name.isdigit():continue
   try:
    raw=(proc/'stat').read_text();s=raw[raw.rindex(')')+2:].split()
    if int(s[2])!=child.pid:continue
    members.append(int(proc.name));rss+=int(s[21])*os.sysconf('SC_PAGE_SIZE')
    for line in (proc/'io').read_text().splitlines():
     k,v=line.split(':');
     if k in ios:ios[k]+=int(v)
   except (FileNotFoundError,ProcessLookupError,PermissionError):continue
  peak_rss=max(peak_rss,rss);peak_io={k:max(peak_io[k],ios[k]) for k in ios}
  vram=0
  try:
   gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
   if gpu.returncode:reason='GPU monitor failed'
   gpu_lines=gpu.stdout.splitlines()
  except (subprocess.TimeoutExpired,OSError):
   reason='GPU monitor unavailable';gpu_lines=[]
  for line in gpu_lines:
   try:
    pid_s,mib=line.split(',')
    if int(pid_s.strip()) in members:vram+=int(mib.strip())*(1<<20)
   except ValueError:pass
  peak_vram=max(peak_vram,vram)
  amount=tree_bytes();peak_output=max(peak_output,amount)
  elapsed=time.monotonic()-start;sample_count+=1
  last_live=dict(pid=child.pid,elapsed_seconds=elapsed,tree_rss_bytes=rss,tree_vram_bytes=vram,output_bytes=amount,process_count=len(members),io=ios)
  dump('live.json',last_live)
  if elapsed>c['wall_seconds']:reason='wall cap'
  elif rss>c['rss_bytes']:reason='RSS cap'
  elif vram>c['vram_bytes']:reason='VRAM cap'
  elif peak_io['rchar']>c['syscall_read_bytes']:reason='syscall read cap'
  elif amount>c['output_and_cache_bytes']:reason='output/cache cap'
  elif mem_available()<c['host_free_floor_bytes']:reason='host RAM floor'
  elif shutil.disk_usage(out).free<c['disk_free_floor_bytes']:reason='disk floor'
  if reason:
   os.killpg(child.pid,signal.SIGTERM)
   time.sleep(2)
   try:os.killpg(child.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   pid,status,ru=os.wait4(child.pid,0);break
  time.sleep(2)
 exitcode=os.waitstatus_to_exitcode(status);child.returncode=exitcode
end=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),exit_code=exitcode,stop_reason=reason,
 wall_seconds=time.monotonic()-start,child_cpu_seconds=ru.ru_utime+ru.ru_stime,
 child_rusage_peak_rss_bytes=ru.ru_maxrss*1024,sampled_tree_peak_rss_bytes=peak_rss,sampled_tree_peak_vram_bytes=peak_vram,
 child_filesystem_input_blocks_512=ru.ru_inblock,child_filesystem_output_blocks_512=ru.ru_oublock,
 sampled_syscall_io_high_water=peak_io,sample_count=sample_count,
 output_and_cache_bytes=tree_bytes(),
 sampling_limit='2 second process-tree samples may miss brief peaks or already-exited grandchildren; rusage includes reaped child descendants. rchar is syscall input incl libraries, not exact model/image logical reads and excludes mmap reads. CUDA allocator peak belongs in child receipt.',
 caps=c,complete_command_measured=True)
dump('end.json',end);print(json.dumps(end));sys.exit(exitcode if exitcode else (2 if reason else 0))
