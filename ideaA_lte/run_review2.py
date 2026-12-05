"""Second round of reviewer scenarios (corrosion, door SCF from the weld-notch model): probability
tables one by one, then exact MILP fronts + gap filling with and without re-inspection, 4 at a time.
Same commands as run_review.sh (portable, used on the Windows PC).

  python run_review2.py  -> ../results/ideaA/review/log_<scenario>.log, run_review2.log
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

SC = sys.argv[1:] or ["A24u|corr=2", "A24L|corr=2", "A24u|scf_door_fix=2.27", "A24u|scf_door=2.27"]
R = os.path.join("..", "results", "ideaA", "review")
L = os.path.join(R, "run_review2.log" if len(sys.argv) < 2 else "run_review2b.log")
env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def log(s):
    with open(L, "a") as f:
        f.write(s + "\n")


def front(job):
    sc, tag = job
    f = (sc + "_" + tag).replace("|", "_").replace("=", "_").replace(",", "_")
    extra = [] if tag == "x" else [tag]
    with open(os.path.join(R, f"log_{f}.log"), "w") as fo:
        rc = subprocess.call([sys.executable, "exact.py", "milp", sc, "bi", *extra, "eps=40"], stdout=fo,
                             stderr=subprocess.STDOUT, env=env)
        if rc == 0:
            rc = subprocess.call([sys.executable, "exact.py", "fill", sc, *extra], stdout=fo,
                                 stderr=subprocess.STDOUT, env=env)
    log(f"done {sc} {tag} rc={rc}")


if __name__ == "__main__":
    for sc in SC:
        rc = subprocess.call([sys.executable, "-c", "import sys; from problem import Instance; Instance(sys.argv[1])", sc],
                             env=env)
        log(f"tables {sc} rc={rc}")
    log("TABLES_DONE")
    with ThreadPoolExecutor(4 if len(sys.argv) < 2 else 2) as ex:
        list(ex.map(front, [(s, t) for s in SC for t in ("x", "noreinsp")]))
    log("REVIEW2_DONE")
