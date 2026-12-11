import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")
names = {e.experiment_id: e.name for e in mlflow.search_experiments()}
runs = mlflow.search_runs(search_all_experiments=True,
                          order_by=["attributes.start_time DESC"])
runs.insert(0, "experiment", runs["experiment_id"].map(names))
runs.to_csv("D:\aprilpicturesegmentation\mlops\output\all_runs.csv", index=False)
print(len(runs), "runs from", runs["experiment"].nunique(), "experiments")