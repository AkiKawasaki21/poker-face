"""Run a command in its own process group and stop the whole group if it needs more memory than allowed.
    guard.py LIMIT_MB LOG command ..."""
import os, signal, subprocess, sys, time
limit, log, cmd = float(sys.argv[1]), sys.argv[2], sys.argv[3:]
p, peak, last = subprocess.Popen(cmd, start_new_session=True), 0, 0
while p.poll() is None:
    rows = [l.split(None, 2) for l in subprocess.run(["ps", "-axo", "pgid=,rss=,pid="], capture_output=True, text=True).stdout.splitlines()]
    mine = [int(r[1]) / 1024 for r in rows if int(r[0]) == p.pid]
    peak = max(peak, sum(mine))
    if sum(mine) > limit:
        os.killpg(p.pid, signal.SIGTERM); print(f"STOPPED: {sum(mine):.0f} MB in {len(mine)} processes at {time.strftime('%H:%M:%S')}", flush=True); sys.exit(1)
    if time.time() - last > 60:
        last = time.time(); open(log, "a").write(f"{time.strftime('%H:%M:%S')} {sum(mine):.0f} MB in {len(mine)} processes, peak {peak:.0f} MB\n")
    time.sleep(1)
print(f"exit code {p.returncode}, peak {peak:.0f} MB", flush=True); sys.exit(p.returncode)
