import sys
from snowflake.snowpark import Session
from snowflake.ml.jobs import submit_file

s = Session.builder.config("connection_name", "DEMOEU_KP").create()
s.sql("CREATE DATABASE IF NOT EXISTS ML_DEMOS").collect()
s.sql("CREATE SCHEMA IF NOT EXISTS ML_DEMOS.RAY_CUDA").collect()
s.sql("CREATE STAGE IF NOT EXISTS ML_DEMOS.RAY_CUDA.JOB_STAGE").collect()
s.use_schema("ML_DEMOS.RAY_CUDA")
base = "/Users/eoezdamarlar/Desktop/CustomerDemos/snowflake_ray_cuda_ml/bench/"
which = sys.argv[1]
if which == "ray":
    j = submit_file(base + "ray_bench.py", sys.argv[2] if len(sys.argv) > 2 else "SYSTEM_COMPUTE_POOL_CPU",
                    stage_name="JOB_STAGE", session=s)
else:
    j = submit_file(base + "cuda_bench.py", "SYSTEM_COMPUTE_POOL_GPU", stage_name="JOB_STAGE",
                    args=["200000"], pip_requirements=["umap-learn", "hdbscan"],
                    external_access_integrations=["PYPI_ACCESS_INTEGRATION"], session=s)
print("JOB", j.id)
j.wait()
print("STATUS", j.status)
print(j.get_logs()[-6000:])
