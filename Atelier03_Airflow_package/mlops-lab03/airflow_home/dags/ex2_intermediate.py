import random
from datetime import datetime, timedelta
from airflow.sdk import dag, task

@dag(
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
)
def ex2_intermediate():
    @task
    def generate_score() -> float:
        return round(random.random(), 2)

    @task.branch
    def choose_branch(score: float) -> str:
        print(f"Score is {score}")
        return "deploy" if score >= 0.7 else "retrain"

    @task
    def deploy():
        print("Deploying model!")

    @task
    def retrain():
        print("Score too low, retraining...")

    score = generate_score()
    choose_branch(score) >> [deploy(), retrain()]

ex2_intermediate()