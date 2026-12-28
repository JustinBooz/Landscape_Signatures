"""Whole-command watchdog of the header census. Standard library only; run as a script, never imported by it.

    python -I -B census_watchdog.py JOB JOB_SHA256 [PYTHON]

It starts one child interpreter that imports the census package and calls ``header_census.launch_bounded`` for
the job, and it ends that child and every descendant at ``external.watchdog_s`` seconds, measured from the
first statement below. So the bound covers the child's interpreter start and imports, the launcher, the
supervisor, the worker, and the launcher's last write. Cleanup is finite: after SIGKILL it waits at most
``external.cleanup_s`` seconds.

Completion is this process's verdict and exit status (0 only for ``completed``), not any record a child wrote.
A verdict other than ``completed`` charges at least the full watchdog time. What this file cannot bound is
its own start and its own last write: no claim is made about them. A caller that needs a hard ceiling wraps
this whole command in its own deadline.

Output ownership. The record folder a job declares is only a name. This script never looks at it, lists it
or writes into it unless the launcher handed it over: one line on a private pipe, written by
``launch_bounded`` after it validated the job, protected every path and created or pinned the empty folder,
naming the job digest, the folder and the directory's device and inode. The folder is then opened without
following links and must be that same directory. Without a valid handoff (a refused or unadmitted job, a
launcher that died early) the verdict goes to standard output only, at most 4096 bytes.
"""
import time
BEGAN = time.monotonic()
import hashlib, json, os, signal, subprocess, sys   # noqa: E402

VERDICTS = ('completed', 'launcher_failed', 'killed_watchdog', 'cleanup_incomplete', 'refused')
CHILD = ('import json, sys\n'
         'sys.path.insert(0, sys.argv[1])\n'
         'from scripts.landscape_qualification.city import header_census as H\n'
         'record = H.launch_bounded(sys.argv[2], sys.argv[3], ownership_fd=int(sys.argv[4]))\n'
         'inner = record.get("supervisor_result") or {}\n'
         'print(json.dumps({"state": record["state"], "supervisor": inner.get("state"),\n'
         '                  "last_write_verified": inner.get("last_write_verified")}))\n'
         'raise SystemExit(0 if record["state"] == "exited" else 6)\n')


def tree(pid):
    seen, queue = [], [pid]
    while queue:
        here = queue.pop()
        seen.append(here)
        try:
            for task in os.listdir(f'/proc/{here}/task'):
                with open(f'/proc/{here}/task/{task}/children') as handle:
                    queue += [int(c) for c in handle.read().split()]
        except (OSError, ValueError):
            pass
    return seen


def main(argv, interval_s=0.05, began=None):
    began = BEGAN if began is None else began
    job_path, job_sha256 = argv[0], argv[1]
    python = argv[2] if len(argv) > 2 else sys.executable
    with open(job_path, 'rb') as handle:
        raw = handle.read(65537)
    verdict, child, elapsed, launcher, owned = 'refused', None, None, None, None
    external = None
    if len(raw) <= 65536 and hashlib.sha256(raw).hexdigest() == job_sha256:
        external = json.loads(raw).get('external')
    fine = isinstance(external, dict) and all(
        type(external.get(k)) in (int, float) and 0 < external[k] < 1e15 for k in ('wall_s', 'watchdog_s', 'cleanup_s')
    ) and external['watchdog_s'] > external['wall_s'] and isinstance(external.get('record_folder'), str)
    if fine:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        hand_r, hand_w = os.pipe()
        os.set_blocking(hand_r, False)
        child = subprocess.Popen(
            [python, '-B', '-c', CHILD, root, job_path, job_sha256, str(hand_w)], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd='/', start_new_session=True, pass_fds=(hand_w,),
            env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': '',
                 'HOME': '/nonexistent', 'TMPDIR': '/nonexistent'})
        os.close(hand_w)
        everyone, killed = set(), False
        while child.poll() is None:
            everyone.update(tree(child.pid))
            if time.monotonic() - began > external['watchdog_s']:
                killed = True
                for pid in sorted(everyone | set(tree(child.pid)), reverse=True):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                break
            time.sleep(interval_s)
        try:
            child.wait(timeout=external['cleanup_s'])
            reaped = True
        except subprocess.TimeoutExpired:
            reaped = False
        elapsed = time.monotonic() - began
        try:
            launcher = json.loads(os.read(child.stdout.fileno(), 4096).decode().strip().splitlines()[-1]) if reaped else None
        except (ValueError, IndexError, OSError):
            launcher = None
        # Ownership: only the launcher's handoff line, and only if the directory opened now is the one it pinned.
        try:
            line = json.loads(os.read(hand_r, 4096).decode().splitlines()[0])
            if (set(line) == {'job_sha256', 'record_folder', 'st_dev', 'st_ino'} and line['job_sha256'] == job_sha256
                    and line['record_folder'] == external['record_folder']):
                owned = os.open(external['record_folder'], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                held = os.fstat(owned)
                if (held.st_dev, held.st_ino) != (line['st_dev'], line['st_ino']):
                    os.close(owned)
                    owned = None
        except (OSError, ValueError, IndexError, KeyError, TypeError):
            owned = None
        os.close(hand_r)
        late = False
        if owned is not None:
            try:
                os.stat('external_overrun_000.json', dir_fd=owned, follow_symlinks=False)
                late = True
            except OSError:
                pass
        verdict = ('cleanup_incomplete' if not reaped else 'killed_watchdog' if killed or elapsed > external['watchdog_s']
                   else 'completed' if child.returncode == 0 and not late and owned is not None and isinstance(
                       launcher, dict) and launcher.get('state') == 'exited' and launcher.get('supervisor') == 'completed'
                   and launcher.get('last_write_verified') is True else 'launcher_failed')
    record = {'schema': 'landscape_qualification.city_header_census/watchdog-1', 'verdict': verdict,
              'job_sha256': job_sha256, 'elapsed_s': elapsed, 'watchdog_s': external['watchdog_s'] if fine else None,
              'cleanup_s': external['cleanup_s'] if fine else None,
              'charged_wall_s': None if elapsed is None else elapsed if verdict == 'completed' else max(
                  elapsed, external['watchdog_s']),
              'launcher_exit_code': None if child is None else child.returncode, 'launcher_result': launcher,
              'record_folder_ownership': 'handed over by the launcher' if owned is not None else
                                         'not established: nothing was inspected or written there',
              'covers': 'from the first statement of this script: launcher interpreter start and imports, '
                        'launch_bounded and its last write, the kill and the bounded wait',
              'not_covered': 'the start of this interpreter and the write of this record'}
    data = (json.dumps(record, sort_keys=True, indent=1) + '\n').encode()
    if owned is not None:
        try:                                           # only into the directory the launcher handed over
            if len(data) <= 4096:
                fd = os.open('watchdog_000.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=owned)
                try:
                    os.write(fd, data)
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except OSError:
            pass
        finally:
            os.close(owned)
    sys.stdout.write(data.decode()[:4096])
    return 0 if verdict == 'completed' else 7


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
