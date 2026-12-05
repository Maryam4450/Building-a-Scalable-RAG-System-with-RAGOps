from locust import HttpUser, task, between
class RAGUser(HttpUser):
    wait_time=between(10,12)
    @task
    def ask_policy_question(self):
        self.client.post("/ask",json={"question":"What documents are required to submit a motor insurance claim?"},timeout=120)
