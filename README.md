# Snowflake ML: Ray + NVIDIA CUDA-X demos

These two self-contained Snowflake Workspace notebooks show how to scale Python ML in the **Snowflake ML Container Runtime**. Both use synthetic data, so they run in any account.

| Notebook | Runtime | Shows |
|---|---|---|
| [`01_ray_distributed_ml.ipynb`](01_ray_distributed_ml.ipynb) | Container Runtime (CPU or GPU), compute pool with `MAX_NODES` ≥ 4 | Connecting to Ray, `scale_cluster`, the Ray Dashboard, Ray Core tasks and actors, Ray Data from a Snowflake table (`DataConnector`), Ray Tune HPO, writing results back |
| [`02_cuda_x_gpu_acceleration.ipynb`](02_cuda_x_gpu_acceleration.ipynb) | Container Runtime **GPU**, GPU compute pool | The same pandas/sklearn/UMAP/HDBSCAN script on CPU and with `cuml.accel` + `cudf.pandas`, then GPU ETL on 20M rows and customer segmentation |

## Run it in Snowflake

1. Snowsight → **Projects » Workspaces** → **From Git repository** → `https://github.com/sfc-gh-eoezdamarlar/snowflake_ray_cuda_ml`. A public repo needs no credentials.
2. Open a notebook and connect it to a **Container Runtime** service on a suitable compute pool. For example:
   ```sql
   CREATE COMPUTE POOL IF NOT EXISTS RAY_CPU_POOL MIN_NODES=1 MAX_NODES=4 INSTANCE_FAMILY=CPU_X64_M;
   CREATE COMPUTE POOL IF NOT EXISTS CUDA_GPU_POOL MIN_NODES=1 MAX_NODES=1 INSTANCE_FAMILY=GPU_NV_S;
   ```
3. Run all cells. Objects are created in `ML_DEMOS.RAY_CUDA`. To use a different location, change `DEMO_DB` and `DEMO_SCHEMA` at the top of each notebook.

## Docs
- [Scale an application using Ray](https://docs.snowflake.com/en/developer-guide/snowflake-ml/scale-application-ray)
- [CUDA-X Libraries in Snowflake ML](https://docs.snowflake.com/en/developer-guide/snowflake-ml/nvidia-cuda-x-libraries)

## Cleanup
```sql
DROP SCHEMA IF EXISTS ML_DEMOS.RAY_CUDA;
```

Snowflake workspace (owner): `SNOWFLAKE_RAY_CUDA_ML_WS`
