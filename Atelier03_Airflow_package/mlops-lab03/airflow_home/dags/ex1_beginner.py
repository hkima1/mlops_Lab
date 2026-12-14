from datetime import datetime
from airflow.sdk import dag, task
from airflow.providers.standard.operators.bash import BashOperator

@dag(start_date=datetime(2026, 1, 1), schedule=None, catchup=False)
def ex1_beginner():
    start = BashOperator(task_id="start", bash_command='echo "Starting..."')

    @task
    def process():
        print("Processing data...")

    end = BashOperator(task_id="end", bash_command='echo "Done!"')

    start >> process() >> end

ex1_beginner()