import os
import mlflow
from mlflow.deployments import get_deploy_client

gateway_uri = os.environ["MLFLOW_GATEWAY_URI"]
endpoint_name = os.getenv("CLAUDE_ENDPOINT", "claude")

client = get_deploy_client("http")
client.set_deployments_uri(gateway_uri)

try:
    response = client.predict(
        endpoint=endpoint_name,
        inputs={
            "messages": [
                {"role": "user", "content": "Reply with exactly: connected"}
            ],
            "max_tokens": 20,
        },
    )
    print("Claude is reachable through MLflow.")
    print(response)
except Exception as exc:
    print(f"Claude connectivity check failed: {exc}")