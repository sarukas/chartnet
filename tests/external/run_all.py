"""Runs the networks on every file of usage.json, two at a time, and writes ours.json.

    cd <directory that holds the four checkouts> && python3 <path>/run_all.py usage.json ours.json <dir for cut copies>

Each file gets a process of its own (run_one.py) and 240 seconds."""
import concurrent.futures
import json
import pathlib
import subprocess
import sys

usage, target, cut = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
ONE = str(pathlib.Path(__file__).with_name("run_one.py"))
pathlib.Path(cut).mkdir(parents=True, exist_ok=True)


def one(name):
    try:
        r = subprocess.run([sys.executable, ONE, usage[name]["path"], "3000", cut], capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return name, {"error": "no answer in 240 s"}
    if r.returncode:
        return name, {"error": (r.stderr.strip().split("\n") or ["?"])[-1][:200]}
    return name, json.loads(r.stdout.strip().split("\n")[-1])


out = {}
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    for name, r in pool.map(one, sorted(usage)):
        out[name] = r
        print(name, r.get("error") or r["mark"], flush=True)
json.dump(out, open(target, "w"), indent=1)
