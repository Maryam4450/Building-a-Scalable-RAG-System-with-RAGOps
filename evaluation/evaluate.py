"""RAG evaluation: LLM-as-judge metrics (a Ragas equivalent). Runs inside Docker Compose."""
import argparse, csv, json, os, statistics, time
from pathlib import Path
import httpx
from groq import Groq
from app import config

HERE = Path(__file__).parent
JUDGE_MODEL = os.getenv("JUDGE_MODEL", config.GROQ_MODEL)
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
REFUSALS = ["cannot determine", "cannot answer", "can't determine", "can't answer", "unable to determine",
            "not provided", "does not contain", "do not contain", "not mentioned", "no information"]

PROMPT = """You grade a RAG system. Return only JSON with these keys:
"faithfulness": 0 to 1, share of claims in ANSWER supported by CONTEXT
"answer_relevancy": 0 to 1, how directly ANSWER addresses QUESTION
"context_recall": 0 to 1, share of facts in REFERENCE found in CONTEXT
"answer_correctness": 0 to 1, factual agreement of ANSWER with REFERENCE
"relevant_chunks": list of chunk numbers in CONTEXT that help produce REFERENCE

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}
CONTEXT:
{context}"""


def with_retries(fn, attempts=6):
    for n in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if n == attempts - 1:
                raise
            print(f"  retrying in 30s ({str(exc)[:80]})", flush=True)
            time.sleep(30)


def post(url, body):
    response = httpx.post(url, json=body, timeout=90)
    response.raise_for_status()
    return response.json()


def average_precision(relevant, total):
    found, score = 0, 0.0
    for rank in range(1, total + 1):
        if rank in relevant:
            found += 1
            score += found / rank
    return score / found if found else 0.0


def evaluate(row, top_k, judge):
    start = time.perf_counter()
    hits = with_retries(lambda: post("http://retrieval:8000/retrieve",
                                     {"question": row["question"], "top_k": top_k}))["hits"]
    used = [h for h in hits if h["score"] >= config.SIMILARITY_THRESHOLD]
    answer = "I cannot answer this from the available insurance policy documents."
    if used:
        context = "\n\n".join(f"[Source: {h['source']}, page: {h['page']}]\n{h['text']}" for h in used)
        t = time.perf_counter()
        answer = post("http://generation:8000/generate",
                      {"question": row["question"], "context": context})["answer"]
        latency = time.perf_counter() - start
    else:
        latency = time.perf_counter() - start
    result = {"id": row["id"], "category": row["category"], "question": row["question"],
              "answer": answer, "latency_s": round(latency, 2),
              "retrieved": [f"{h['source']} p{h['page']}" for h in used]}

    abstained = not used or any(r in answer.lower().replace("’", "'") for r in REFUSALS)
    result["abstained"] = abstained
    if row["category"] in ("unanswerable", "irrelevant"):
        result["abstention_correct"] = int(abstained)
        return result

    if not used:
        result.update({m: 0.0 for m in METRICS})
        return result

    numbered = "\n\n".join(f"Chunk {i}:\n{h['text']}" for i, h in enumerate(used, 1))
    prompt = PROMPT.format(question=row["question"], reference=row["reference_answer"],
                           answer=answer, context=numbered)
    reply = with_retries(lambda: judge.chat.completions.create(
        model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}]))
    grade = json.loads(reply.choices[0].message.content)
    for m in METRICS:
        if m != "context_precision":
            result[m] = float(grade[m])
    result["context_precision"] = round(average_precision(set(grade["relevant_chunks"]), len(used)), 3)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="A")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=50, help="max NEW questions this run")
    ap.add_argument("--pause", type=int, default=45, help="seconds between questions")
    args = ap.parse_args()

    with open(HERE / "evaluation_questions.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if (row.get("correction") or "").strip():
            row["reference_answer"] = row["correction"].strip()

    out = HERE / f"results_{args.name}.jsonl"
    results = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    done = {r["id"] for r in results}
    judge = Groq(api_key=config.GROQ_API_KEY, timeout=60, max_retries=2)

    todo = [r for r in rows if r["id"] not in done][:args.limit]
    for n, row in enumerate(todo, 1):
        print(f"[{n}/{len(todo)}] {row['id']} {row['question']}", flush=True)
        try:
            result = evaluate(row, args.top_k, judge)
        except Exception as exc:
            print(f"  stopped: {exc}\n  Run the same command later to resume.")
            break
        results.append(result)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        if n < len(todo):
            time.sleep(args.pause)

    summary = {"config": args.name, "top_k": args.top_k, "judge_model": JUDGE_MODEL,
               "questions_done": len(results), "questions_total": len(rows)}
    for key in METRICS + ["abstention_correct", "latency_s"]:
        values = [r[key] for r in results if key in r]
        summary[key] = round(statistics.mean(values), 3) if values else None
    (HERE / f"summary_{args.name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
