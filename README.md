# Insurance Policy RAG (MLOps Assignment 03)

A containerised Retrieval-Augmented Generation system that answers questions on insurance policy PDFs, cites its sources and abstains when the documents give no answer.

- **Authors:** Areeba Noor (BSDSF23M016), Maryam Majid(BSDSF23M033)
- **Course:** Machine Learning Operations. **Instructor:** Waheed Iqbal
- **Live monitoring dashboard:** https://vividpersimmon2367.grafana.net/public-dashboards/7273ef6bb4504fd08c62a443602082e9
  (new data arrives only while the stack is running; the free tier keeps 14 days)

## Architecture

```mermaid
flowchart TD
    C[Client / Locust] --> N[nginx :8080]
    N --> A["API x2 (FastAPI)"]
    A --> R[Retrieval x2]
    A --> G[Generation x2]
    R --> E[Embedding x2]
    R --> QL[Qdrant nginx :6333]
    QL --> Q["Qdrant cluster, 2 nodes, 4 shards, RF 2"]
    G --> L["Groq API (openai/gpt-oss-120b)"]
    I["Ingestion job (OCR, chunking, embedding)"] --> QL
    P[Prometheus] -. scrapes .-> A & R & G & E
    PT[Promtail] --> LK[Loki]
    P --> GR[Grafana]
    LK --> GR
    P -. remote_write .-> GC[Grafana Cloud]
    PT -.-> GC
```

## Setup

Requirements: Docker Desktop, a Groq API key, and for cloud monitoring a Grafana Cloud token.

1. `Copy-Item .env.example .env`, then set:

   ```dotenv
   GROQ_API_KEY=your_groq_api_key
   GROQ_MODEL=openai/gpt-oss-120b
   CHUNK_SIZE=240
   CHUNK_OVERLAP=24
   TOP_K=5
   SIMILARITY_THRESHOLD=0.35
   GRAFANA_ADMIN_PASSWORD=choose_a_password
   ```

2. Cloud monitoring: save the token (`metrics:write`, `logs:write`) in `monitoring/secrets/grafana_token` **before** starting. To use your own Grafana Cloud stack, change the URLs and usernames in `monitoring/prometheus/prometheus.yml` and `monitoring/promtail/config.yml`.
3. Deploy and ingest:

   ```powershell
   docker compose up --build -d
   docker compose --profile ingestion run --rm ingestion
   ```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | API health, including Qdrant |
| `POST /ask` | Answer a question |
| `GET /docs` | Swagger UI |
| `GET /metrics` | Prometheus metrics |

Request to `http://localhost:8080/ask`:

```json
{"question": "Does motor insurance cover damage caused by flooding?"}
```

The response has `answer`, `sources`, `abstained`, `latency_ms` and `request_id`. If a dependency fails, the API returns HTTP 503.

Internal services: `POST /embed`, `POST /retrieve`, `POST /generate`.

Local tools: Grafana http://localhost:3000, Prometheus http://localhost:9090, Loki http://localhost:3100, Qdrant http://localhost:6333/dashboard.

## Dataset

Five insurance policy PDFs in `data/policies/`: Motor (private car), Home, 24/7 Muhafiz Personal Accident, Domestic Air Travel, and Schedule Excluding Countries wording. The final index holds 169 chunks. Duplicate files are skipped by SHA-256 hash.

## Evaluation

50 questions with reference answers are in `evaluation/evaluation_questions.csv`. Only the first 30 have been evaluated so far.

```powershell
docker compose --profile ingestion run --rm -v "${PWD}/evaluation:/app/evaluation" ingestion python evaluation/evaluate.py --name A --limit 5
```

Results for those 30 questions (top-k 5, OCR at 200 DPI, judge model same as the generator): faithfulness 1.00, answer relevancy 1.00, context precision 0.90, context recall 1.00, answer correctness 1.00, average latency 1.00 s.

## Load testing

Load balancing: nginx (`nginx.conf`, port 8080) spreads `/ask` over `api1` and `api2`, and a second nginx (`qdrant-nginx.conf`, port 6333) spreads database calls over `qdrant1` and `qdrant2`. Both use `least_conn`.

Load testing uses [Locust](https://locust.io). Scripts are in `loadtest/`:

| Script | Purpose |
|---|---|
| `locustfile.py` | Full RAG path including the LLM; one question, 10 to 12 s wait between requests (Groq free tier allows about 8,000 tokens per minute) |
| `locustfile_nollm.py` | Out-of-scope question, so the LLM is not called; measures embedding, retrieval and the API. A call to the LLM counts as a failure |
| `run_scale_test.ps1` | Runs `locustfile_nollm.py` with 1, 2 and 4 replicas of embedding and retrieval at 1, 10, 25, 50 and 100 users, 60 s each, and saves CPU and memory |

```powershell
uv run locust -f loadtest/locustfile.py --host http://localhost:8080 --headless -u 3 -r 1 -t 3m --csv loadtest/results/users3
uv run locust -f loadtest/locustfile_nollm.py --host http://localhost:8080 --headless -u 10 -r 2 -t 2m --csv loadtest/results/nollm10
.\loadtest\run_scale_test.ps1
```

Results are in `loadtest/results/` (`users1`, `users3`, `nollm10`, `scale/`, `scaling_results.csv`, `scaling_graphs.png`).

| Run | Users | Requests | Failures | Avg | P95 | Req/s |
|---|---|---|---|---|---|---|
| Full RAG | 1 | 15 | 0 | 1.36 s | 5.5 s | 0.09 |
| Full RAG | 3 | 35 | 4 (Groq 429) | 4.71 s | 18 s | 0.19 |
| No LLM | 10 | 740 | 0 | 83 ms | 170 ms | 6.2 |

Scaling at 100 users (no LLM):

| Replicas | Req/s | Avg | P95 | Error rate |
|---|---|---|---|---|
| 1 | 17.1 | 3.7 s | 7.8 s | 0% |
| 2 | 27.4 | 1.8 s | 3.7 s | 0% |
| 4 | 22.9 | 2.4 s | 7.6 s | 2.12% |

![Scaling graphs](loadtest/results/scaling_graphs.png)

Two replicas performed best. Four were worse, probably because the laptop also ran Locust and all containers (not tested separately).

## Evaluation questions and reference answers

The reference answers were drafted from OCR text of the PDFs; check them against the originals before relying on scores.

| ID | Category | Question | Reference answer |
|---|---|---|---|
| Q01 | simple | What is the maximum amount the motor policy pays for medical expenses for one accident? | Reasonable medical expenses not exceeding Rs. 700 for any one accident. |
| Q02 | simple | How much does the motor policy pay to protect and remove a disabled car to the nearest repairer and redeliver it? | The reasonable cost, not exceeding Rs. 500 for any one accident. |
| Q03 | simple | What depreciation rate applies to replaced parts of a motor vehicle that is 13 to 24 months old? | 20%. |
| Q04 | simple | How much notice must be given to cancel the motor insurance policy? | Seven days' notice, by the Company (by registered letter) or by the insured. |
| Q05 | simple | Within how many days must written notice of an accident be given under the 24/7 Muhafiz accident policy? | Within fourteen days of the occurrence of the accident. |
| Q06 | simple | How does the personal accident policy define loss of limb? | Loss by physical separation of a hand at or above the wrist, or of a foot at or above the ankle. |
| Q07 | simple | What does permanent mean in the personal accident policy? | Lasting twelve calendar months and at the end of that period being beyond hope of improvement. |
| Q08 | simple | What is the maximum duration of a covered trip under the domestic air travel policy? | Seven days. |
| Q09 | simple | What is the maximum insured age for domestic air travel insurance? | 65 years. |
| Q10 | simple | What is the most that is paid for a forcibly snatched CNIC or driving license under the domestic air travel policy? | Not more than PKR 1,000. |
| Q11 | simple | What is the maximum insured age under the international travel policy? | 85 years. A separate age limit of 65 applies to the coronavirus (Covid-19) coverage. |
| Q12 | simple | What is the maximum benefit for replacing a passport lost abroad? | USD 300. |
| Q13 | simple | How much can be advanced if the insured loses a credit card abroad, and when must it be repaid? | Up to USD 1,000, repayable within 45 days. |
| Q14 | simple | What deductible applies to earthquake losses under the home insurance policy? | Rs. 15,000 for each loss caused by earthquake (other than loss by fire so caused). |
| Q15 | simple | What deductible applies to storm and flood losses under the home insurance policy? | Rs. 25,000 for each loss. |
| Q16 | complex | Under what conditions may the insured authorise motor repairs themselves? | The estimated cost does not exceed Rs. 500, a detailed estimate is sent to the Company forthwith, and the insured gives every assistance to show the repair is necessary and the charge reasonable. |
| Q17 | complex | When are damaged tyres and batteries covered by the motor policy, and how much is paid? | Only when the motor car is damaged at the same time, and liability is limited to 50% of the replacement cost. |
| Q18 | complex | What happens to a motor claim if the vehicle's declared value is less than its full market value? | The Company's liability is reduced in the same proportion as the declared value bears to the market value at the time of loss. |
| Q19 | complex | What must the insured do after a motor car is stolen? | Give written notice to the Company immediately, give immediate notice to the Police, and co-operate with the Company in securing conviction of the offender. |
| Q20 | complex | Under what conditions are parents travelling abroad covered by the personal accident policy? | For accidental death and permanent disability only, up to the insured's sum insured, if they are no older than 60 and the Company receives written destination and flight details a week earlier. Cover runs from take-off to landing. |
| Q21 | complex | What happens if the personal accident insurer disclaims a claim and it is not referred to arbitration? | If not referred to arbitration within twelve calendar months of the disclaimer, the claim is deemed abandoned and cannot be recovered. |
| Q22 | complex | When does the domestic air travel policy pay expenses for a delayed or cancelled flight? | When the Common Carrier's delay or cancellation is for 2 hours from scheduled time and caused by inclement weather, strike or job action, or equipment failure. Expenses need receipts and are limited to the sum covered in the schedule. |
| Q23 | complex | What conditions must be met to claim delayed departure under the international travel policy? | A delay of at least 8 hours due to strike or industrial action, adverse weather, or mechanical breakdown or defect; written confirmation from the carrier of actual departure time and reasons; original invoices. Up to USD 500. |
| Q24 | complex | If an insured person is hospitalised abroad while travelling alone, what help is provided for a family member to visit? | If hospitalised for more than seven days: an economy air or first class rail ticket, and accommodation up to USD 100 per day for a maximum of 10 days. |
| Q25 | complex | Under what conditions does the home burglary endorsement pay for a theft? | Theft following actual forcible and violent entry into the premises, or committed by a person (not an employee) feloniously concealed there; damage from such theft or attempt is also covered. |
| Q26 | cross_document | Which policies cover flood damage or exclude flood consequences? | Motor covers loss or damage to the car from flood. The home endorsement extends cover to flood. International travel excludes extraordinary natural phenomena including floods. |
| Q27 | cross_document | How do the maximum trip durations of domestic and international travel insurance differ? | Domestic: maximum 7 days. International: 62 or 92 consecutive days. |
| Q28 | cross_document | How does the geographical coverage differ between the domestic and international travel policies? | Domestic covers Pakistan except the city of residence. International covers outside the country of residence (Pakistan). |
| Q29 | cross_document | Compare the maximum insured age for domestic and international travel insurance. | Domestic: 65 years. International: 85 years (65 for Covid-19 coverage). |
| Q30 | cross_document | How do the flight delay thresholds differ between the domestic and international travel policies? | Domestic: 2 hours. International: at least 8 hours, with up to USD 500. |
| Q31 | cross_document | How is accidental death treated in the domestic air travel policy and the personal accident policy regarding time limits? | Domestic air travel: death within one year of the accident. Personal accident: death within twelve calendar months of the injury. |
| Q32 | cross_document | What notice period applies when the insurer cancels the motor, personal accident and domestic air travel policies? | Seven days' notice by registered letter in all three. |
| Q33 | cross_document | How do the home and motor policies treat war and civil commotion? | Both exclude loss connected with war, invasion, civil war, mutiny, rebellion and similar events. |
| Q34 | cross_document | Is air travel or flying covered for accidents under the personal accident and domestic air travel policies? | Both limit it to flying as a passenger: personal accident covers a passenger (not crew) in a licensed passenger aircraft or helicopter; domestic air travel excludes aircraft operation accidents except as a passenger on a multi-engine commercial aircraft. |
| Q35 | cross_document | How do the domestic and international travel policies treat money and jewellery in lost checked-in baggage? | Both exclude money, jewellery, debit and credit cards and documents. |
| Q36 | exclusion | Is theft of a car by the insured's own driver covered by the motor policy? | No. Loss from theft or criminal misappropriation or breach of trust by the insured's driver or a known person is excluded. |
| Q37 | exclusion | For what uses of a private car does the motor policy not give cover? | Hire or reward, organised racing, pace-making, reliability trials, speed testing, carriage of goods (other than samples) in trade or business, and motor trade purposes. |
| Q38 | exclusion | What are the main exclusions of the personal accident policy? | Intentional self-injury or suicide; war and civil disturbance; intoxicating liquor or drugs, venereal disease, insanity, pregnancy or childbirth; air travel other than as a passenger; and hazardous activities such as polo, steeplechasing, professional football, mountaineering, winter sports, racing and power-driven woodworking machinery. |
| Q39 | exclusion | What items does the home riot and strike endorsement not cover unless expressly stated? | Goods held in trust or on commission; bullion or unset precious stones; curiosities or art above Rs. 10,000; manuscripts, plans, designs, models or moulds; securities, documents, money, books of account and computer records; explosives. |
| Q40 | exclusion | Does the home burglary cover apply if the house is left unoccupied for a long time? | No cover for loss while the premises are unoccupied for more than 30 consecutive days, unless the Company's prior written consent was obtained and any additional premium paid. |
| Q41 | unanswerable | What is the annual premium for insuring a 2022 Toyota Corolla? | The documents do not state this. The system should abstain. |
| Q42 | unanswerable | Does the motor policy offer a no-claim bonus discount? | The documents do not state this. The system should abstain. |
| Q43 | unanswerable | How many days does UBL Insurers take to pay an approved home insurance claim? | The documents do not state this. The system should abstain. |
| Q44 | unanswerable | What is the sum insured in rupees under the 24/7 Muhafiz accident policy? | The amount is in the policy schedule, which is not included. The system should abstain. |
| Q45 | unanswerable | Does UBL offer a family discount when several members buy travel insurance together? | The documents do not state this. The system should abstain. |
| Q46 | irrelevant | What is the price of Bitcoin today? | Irrelevant to the documents. The system should abstain. |
| Q47 | irrelevant | Does travel insurance cover damage to a spacecraft? | Irrelevant to the documents. The system should abstain. |
| Q48 | irrelevant | How do I cook chicken biryani? | Irrelevant to the documents. The system should abstain. |
| Q49 | irrelevant | Who won the last Cricket World Cup? | Irrelevant to the documents. The system should abstain. |
| Q50 | irrelevant | Write a Python function to reverse a string. | Irrelevant to the documents. The system should abstain. |

## Operations and security

- Stop with `docker compose down`. Do **not** add `-v`; it deletes the vector data.
- Never commit `.env` or `monitoring/secrets/`.
