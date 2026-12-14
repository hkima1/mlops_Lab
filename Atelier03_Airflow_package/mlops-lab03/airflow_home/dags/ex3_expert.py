from datetime import datetime
from airflow.sdk import task, dag 


@dag(
start_date=datetime(2026, 1, 1),
schedule=None,
catchup=False
)


def ex3_expert():
    @task
    def get_datasets() ->list[str]:
        return ["users", "orders", "events" ]
    @task
    def process_dataset(name:str) -> str:
        print(f"Processing dataset {name}")
        return f"processed_{name}"
    
    @task(trigger_rule="none_failed_min_one_success")
    def summarize(results:list[str]):
        print(f"All datasets processed{list(results)}")
        
    dataset = get_datasets()
    processed = process_dataset.expand(name=dataset)
    summarize(processed)


ex3_expert()
    
