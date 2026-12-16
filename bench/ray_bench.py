"""Ray benchmark as an ML Job (multi-node). Prints one JSON line with timings."""
import json, time
import numpy as np, pandas as pd, ray
from snowflake.snowpark.context import get_active_session

session = get_active_session()
session.use_schema("ML_DEMOS.RAY_CUDA")
ray.init(address="auto", ignore_reinit_error=True)
res = {"cluster_cpus": ray.cluster_resources().get("CPU"), "nodes": len([n for n in ray.nodes() if n["Alive"]])}

# --- Ray Core tasks: serial vs parallel
def simulate(seed, n=4_000_000):
    pts = np.random.default_rng(seed).random((n, 2))
    return 4 * np.mean((pts ** 2).sum(axis=1) <= 1.0)

N_TASKS = 48
remote_simulate = ray.remote(simulate)
ray.get([remote_simulate.remote(i) for i in range(4)])  # warm-up
t0 = time.time(); [simulate(i) for i in range(N_TASKS)]; res["tasks_serial_s"] = round(time.time() - t0, 1)
t0 = time.time(); ray.get([remote_simulate.remote(i) for i in range(N_TASKS)]); res["tasks_ray_s"] = round(time.time() - t0, 1)

# --- Ray Data from a Snowflake table
session.sql("""
CREATE OR REPLACE TABLE CUSTOMER_CHURN AS
SELECT SEQ4() AS CUSTOMER_ID, UNIFORM(18,80,RANDOM()) AS AGE, UNIFORM(1,120,RANDOM()) AS TENURE_MONTHS,
       ROUND(UNIFORM(10,250,RANDOM())::FLOAT,2) AS MONTHLY_SPEND, UNIFORM(0,15,RANDOM()) AS SUPPORT_TICKETS,
       UNIFORM(0,60,RANDOM()) AS LOGINS_LAST_30D,
       ARRAY_CONSTRUCT('BASIC','PLUS','PRO')[UNIFORM(0,2,RANDOM())]::STRING AS PLAN,
       IFF(0.15*SUPPORT_TICKETS-0.03*TENURE_MONTHS-0.05*LOGINS_LAST_30D+0.004*MONTHLY_SPEND
           +IFF(PLAN='BASIC',0.8,0)+NORMAL(0,1,RANDOM())>-1.5,1,0) AS CHURNED
FROM TABLE(GENERATOR(ROWCOUNT => 1000000))""").collect()

from snowflake.ml.data.data_connector import DataConnector
def engineer(b):
    b["SPEND_PER_TENURE"] = b["MONTHLY_SPEND"] / b["TENURE_MONTHS"]
    b["TICKETS_PER_LOGIN"] = b["SUPPORT_TICKETS"] / (b["LOGINS_LAST_30D"] + 1)
    b["IS_BASIC"] = (b["PLAN"] == "BASIC").astype(int)
    return b
t0 = time.time()
pdf = DataConnector.from_dataframe(session.table("CUSTOMER_CHURN")).to_ray_dataset() \
        .map_batches(engineer, batch_format="pandas", batch_size=50_000).to_pandas()
res["ray_data_rows"] = len(pdf); res["ray_data_s"] = round(time.time() - t0, 1)

# --- Ray Tune: 24 trials
from ray import tune
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
F = ["AGE","TENURE_MONTHS","MONTHLY_SPEND","SUPPORT_TICKETS","LOGINS_LAST_30D","SPEND_PER_TENURE","TICKETS_PER_LOGIN","IS_BASIC"]
s = pdf.sample(200_000, random_state=42)
ref = ray.put(train_test_split(s[F], s["CHURNED"], test_size=0.2, random_state=42))
def trainable(cfg):
    Xtr, Xv, ytr, yv = ray.get(ref)
    m = HistGradientBoostingClassifier(**cfg, random_state=42).fit(Xtr, ytr)
    return {"auc": roc_auc_score(yv, m.predict_proba(Xv)[:, 1])}
space = {"learning_rate": tune.loguniform(0.01, 0.3), "max_depth": tune.randint(3, 12),
         "max_leaf_nodes": tune.randint(15, 127), "l2_regularization": tune.uniform(0, 1)}
def run_tune(max_conc):
    t0 = time.time()
    r = tune.Tuner(tune.with_resources(trainable, {"CPU": 1}), param_space=space,
                   tune_config=tune.TuneConfig(metric="auc", mode="max", num_samples=24,
                                               max_concurrent_trials=max_conc)).fit()
    return round(time.time() - t0, 1), r.get_best_result().metrics["auc"]
res["tune_sequential_s"], _ = run_tune(1)
res["tune_parallel_s"], res["tune_best_auc"] = run_tune(None)
print("BENCH_JSON " + json.dumps(res))
