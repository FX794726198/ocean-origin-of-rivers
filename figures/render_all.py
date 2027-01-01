"""Draws all figures of the paper into figures/out/. Optional arguments name single scripts, e.g. fig02 fig06."""

import concurrent.futures as cf
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [f"fig{i:02d}" for i in range(1, 12)] + ["appendix_figures"]


def run(name):
    r = subprocess.run([sys.executable, os.path.join(HERE, name + ".py")], capture_output=True, text=True)
    return name, r.returncode, r.stderr[-800:]


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with cf.ThreadPoolExecutor(min(4, os.cpu_count())) as ex:
        results = list(ex.map(run, sys.argv[1:] or SCRIPTS))
    for name, code, err in results:
        print(name, "ok" if code == 0 else "failed\n" + err)
    sys.exit(any(code for _, code, _ in results))
