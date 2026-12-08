"""Terminate the vLLM-Omni serve on 127.0.0.1:18089 (plus a launcher tree), by explicit pid.

Selection -- never the caller itself or any of its ancestors:
  * every process whose cmdline contains both ``vllm serve`` and ``--port 18089``
  * every ppid==1 process whose cmdline contains one of the non-flag arguments (launcher name)
  * all descendants of the above
Every pid is printed before anything is signalled. Without ``--kill`` this is a dry run.

usage: kill_serve.py [launcher-script-name ...] [--kill]
"""
import os
import signal
import sys
import time

DO_KILL = "--kill" in sys.argv[1:]
NEEDLES = [arg for arg in sys.argv[1:] if not arg.startswith("--")]


def snapshot():
    procs = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                stat = f.read()
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        procs[int(entry)] = (int(stat[stat.rindex(")") + 2 :].split()[1]), cmd)
    return procs


procs = snapshot()
ancestors = set()
cur = os.getpid()
while cur > 0 and cur not in ancestors:
    ancestors.add(cur)
    cur = procs.get(cur, (0, ""))[0]

children = {}
for pid, (ppid, _cmd) in procs.items():
    children.setdefault(ppid, []).append(pid)

roots = [
    pid
    for pid, (ppid, cmd) in procs.items()
    if pid not in ancestors
    and (
        ("vllm serve" in cmd and "--port 18089" in cmd)
        or (ppid == 1 and any(needle in cmd for needle in NEEDLES))
    )
]
order = []
stack = list(roots)
while stack:
    pid = stack.pop()
    if pid in ancestors:
        continue
    order.append(pid)
    stack.extend(children.get(pid, []))

for pid in order:
    print(f"  {pid:>7} ppid={procs[pid][0]:<7} {procs[pid][1][:100]}")
if not DO_KILL:
    print(f"dry-run: {len(order)} process(es) selected, nothing signalled")
    sys.exit(0)
for pid in reversed(order):  # leaves first
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
deadline = time.time() + 30
while time.time() < deadline and any(os.path.exists(f"/proc/{pid}") for pid in order):
    time.sleep(1)
alive = [pid for pid in order if os.path.exists(f"/proc/{pid}")]
print(f"SIGTERM sent to {len(order)} process(es); still alive after wait: {alive}")
