"""CUDA-X benchmark as an ML Job on a GPU pool: identical script on CPU vs cuml.accel/cudf.pandas."""
import json, subprocess, sys, os

N = sys.argv[1] if len(sys.argv) > 1 else "200000"
SCRIPT = r'''
import time, json, sys
import numpy as np, pandas as pd
from sklearn.datasets import make_classification, make_blobs
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from umap import UMAP
import hdbscan
N = int(sys.argv[1]); t = {}
def timed(k, f):
    f()  # warm-up (CUDA context / JIT) - excluded from timing
    s = time.time(); f(); t[k] = round(time.time() - s, 2)
df = pd.DataFrame({"key": np.random.randint(0, 10_000, N * 50), "val": np.random.rand(N * 50)})
timed("pandas_groupby_%dM_rows" % (N * 50 // 1_000_000), lambda: df.groupby("key")["val"].agg(["mean", "std", "count"]))
X, y = make_classification(n_samples=N, n_features=40, n_informative=20, random_state=0)
timed("random_forest", lambda: RandomForestClassifier(n_estimators=100, max_depth=16, n_jobs=-1).fit(X, y))
timed("kmeans", lambda: KMeans(n_clusters=20, n_init=3).fit(X))
B, _ = make_blobs(n_samples=N // 2, n_features=50, centers=10, random_state=0)
e = {}
timed("umap", lambda: e.__setitem__("e", UMAP(n_components=5, n_neighbors=15).fit_transform(B)))
timed("hdbscan", lambda: hdbscan.HDBSCAN(min_cluster_size=50).fit(e["e"]))
print("T " + json.dumps(t))
'''
open("/tmp/bench.py", "w").write(SCRIPT)

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in p.stdout.splitlines() if l.startswith("T ")]
    if not lines:
        print("FAILED", cmd, p.stderr[-3000:]); return None
    return json.loads(lines[-1][2:])

gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
cpu = run([sys.executable, "/tmp/bench.py", N])
gpu = run([sys.executable, "-m", "cuml.accel", "-m", "cudf.pandas", "/tmp/bench.py", N]) \
      or run([sys.executable, "-m", "cuml.accel", "/tmp/bench.py", N])
print("BENCH_JSON " + json.dumps({"gpu": gpu_name, "cpus": os.cpu_count(), "n": int(N), "cpu": cpu, "gpu_t": gpu}))
