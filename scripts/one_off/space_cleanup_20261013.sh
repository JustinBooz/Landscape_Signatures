#!/usr/bin/env bash
# Space cleanup 2026-10-13 (user: "What I need more than anything is to reclaim some of that space").
# Lists frozen by space_cleanup_20261013_lists.py in v2_data/logs/space_survey_20261013/delete_<GROUP>.tsv (see its docstring).
# Group V1 (Data_2/Shards, the remaining 1,001 v1 dataset-unified tars, 1,000 GB) was frozen separately on 2026-10-13 13:38.
# Approved 2026-10-13 13:38: S1 and V1 (not S2, not P).
#   bash scripts/one_off/space_cleanup_20261013.sh                  # dry run of all groups
#   bash scripts/one_off/space_cleanup_20261013.sh --delete S1 P    # deletes the approved groups, logs each path
# Per path, at run time: SKIPPED if it no longer exists, if its bytes or newest mtime differ from the frozen list (it changed
# after the review), or if any running process has it (or anything inside it) open, as fd, mmap or working directory.
# Log: v2_data/logs/space_survey_20261013/cleanup.log
set -u
MODE=dry; [[ ${1:-} == --delete ]] && { MODE=delete; shift; }
WANT=("$@"); ((${#WANT[@]})) || WANT=(S1 S2 P)
D=/home/jubooz/landscape_signatures/v2_data/logs/space_survey_20261013; LOG=$D/cleanup.log
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
[[ $MODE == delete ]] && echo "# $(date -Is) space cleanup 2026-10-13, approved groups: ${WANT[*]}" >> "$LOG"
for g in "${WANT[@]}"; do
  [[ -f $D/delete_$g.tsv ]] || { echo "no list for group $g"; exit 2; }
  "$PY" - "$D/delete_$g.tsv" "$MODE" "$LOG" "$g" <<'PYEOF'
import os, sys, shutil, subprocess, time
lst, mode, log, g = sys.argv[1:5]

def stat(p):
    if os.path.isfile(p) and not os.path.islink(p):
        s = os.lstat(p); return s.st_blocks * 512, int(s.st_mtime)
    b = m = 0
    for a, _, fs in os.walk(p):
        for f in fs:
            s = os.lstat(os.path.join(a, f)); b += s.st_blocks * 512; m = max(m, int(s.st_mtime))
    return b, m

def open_now():
    files = set()
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            for fd in os.listdir(f'/proc/{pid}/fd'):
                try: files.add(os.readlink(f'/proc/{pid}/fd/{fd}'))
                except OSError: pass
            for l in open(f'/proc/{pid}/maps'):
                x = l.split(None, 5)
                if len(x) == 6: files.add(x[5].strip())
            files.add(os.readlink(f'/proc/{pid}/cwd'))
        except OSError: pass
    return files

openf = open_now(); done = skipped = 0
for line in open(lst):
    if not line.strip(): continue
    p, b0, m0 = line.rstrip('\n').split('\t'); b0 = int(b0); m0 = int(m0)
    if not os.path.exists(p): print(f'absent    [{g}] {p}'); continue
    rp = os.path.realpath(p)
    if any(f == rp or f.startswith(rp + '/') for f in openf):
        print(f'SKIP-OPEN [{g}] {p}'); skipped += 1; continue
    b, m = stat(p)
    if (b, m) != (b0, m0):
        print(f'SKIP-CHANGED [{g}] {p} (bytes {b0}->{b}, mtime {m0}->{m})'); skipped += 1; continue
    if mode == 'dry':
        print(f'would del [{g}] {b/1e9:7.2f} GB  {p}'); done += b; continue
    try:
        if os.path.isdir(p) and not os.path.islink(p):
            subprocess.run(['rm', '-rf', '--one-file-system', '--', p], check=True)
        else:
            os.unlink(p)
        open(log, 'a').write(f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")}\tDELETED\t{g}\t{b}\t{p}\n'); done += b
        print(f'deleted   [{g}] {b/1e9:7.2f} GB  {p}')
    except Exception as e:
        open(log, 'a').write(f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")}\tFAILED\t{g}\t{p}\t{e}\n'); print(f'FAILED    [{g}] {p}: {e}')
print(f'== group {g}: {done/1e9:.1f} GB {"would be freed" if mode == "dry" else "freed"}; {skipped} skipped')
PYEOF
done
df -h / /media/jubooz/{DISK_1,DISK_2,DISK_3,DISK_4,EXTERNAL_1,EXTERNAL_2,EXTERNAL_3,EXTERNAL_4,Data_1,Data_2} | awk '{print "  " $0}'
