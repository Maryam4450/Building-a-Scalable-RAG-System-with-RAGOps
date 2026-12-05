from locust import HttpUser, task, between


class RetrievalUser(HttpUser):
    wait_time = between(1, 2)

    @task
    def ask_irrelevant_question(self):
        with self.client.post("/ask", json={"question": "What is the price of Bitcoin today?"},
                              timeout=60, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
            elif not r.json().get("abstained"):
                r.failure("LLM was called")