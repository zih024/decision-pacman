"""Decision latency across serving backends: prefill, decode and throughput on the same prompts.

Extends scripts/bench_prefill_decode.py (left unchanged) with an OpenAI-compatible backend (vLLM,
SGLang) and client-side streaming timings, so every backend is measured the same way:
  ttft_ms: time to the first streamed token (queueing + prefill + the first output step);
  wall_ms: time to the complete response;
  step_ms: (wall - ttft) / (tokens - 1), the cost of one decode step (needs more than one token).
Ollama's server-side prefill timing is kept as server_prefill_ms.

Prompts: ios/mac_check/bench_prompts.json (20 rendered game prompts). --unique-prefix (the default) puts a
random tag at the start of every request so no request can reuse another's prompt cache, as in the
original script. --shared-prefix keeps the system prompt and game rules identical across requests, as in
a real game, so servers with prefix caching can skip most of the prefill.

The first output token is the chosen letter; the answers of the first round with 1 output token are saved,
so backends can be checked against each other.

Usage:
  python3 repro/scripts/serve_bench.py --backend ollama --base-url http://localhost:11434 --model M \
      --label ollama-q8 --out runs/serve_ollama-q8_unique.json
  python3 repro/scripts/serve_bench.py --backend openai --base-url http://localhost:8000 --model M \
      --label vllm --shared-prefix --out runs/serve_vllm_shared.json
Standard library only.
"""
import argparse
import json
import statistics
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor


def stream_lines(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=300)
    for raw in resp:
        line = raw.decode().strip()
        if line:
            yield line


def ask(backend, base, model, prompt, n, unique):
    """One streamed request. Returns timings, the token count and the generated text."""
    if unique:
        prompt = prompt.replace("<|im_start|>system\n", f"<|im_start|>system\n[{uuid.uuid4().hex[:12]}] ", 1)
    started = time.perf_counter()
    first = None
    tokens = 0
    text = ""
    server_prefill = None
    prompt_n = None
    if backend == "ollama":
        body = {"model": model, "prompt": prompt, "raw": True, "stream": True, "keep_alive": -1,
                "options": {"num_predict": n, "temperature": 0}}
        for line in stream_lines(base + "/api/generate", body):
            chunk = json.loads(line)
            if chunk.get("response"):
                if first is None:
                    first = time.perf_counter()
                tokens += 1
                text += chunk["response"]
            if chunk.get("done"):
                server_prefill = chunk.get("prompt_eval_duration", 0) / 1e6
                prompt_n = chunk.get("prompt_eval_count")
                tokens = chunk.get("eval_count", tokens)
    else:
        body = {"model": model, "prompt": prompt, "max_tokens": n, "temperature": 0, "stream": True,
                "ignore_eos": n > 1}
        for line in stream_lines(base + "/v1/completions", body):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            piece = chunk["choices"][0].get("text", "")
            if piece:
                if first is None:
                    first = time.perf_counter()
                tokens += 1
                text += piece
    ended = time.perf_counter()
    if first is None:
        first = ended
    out = {"ttft_ms": (first - started) * 1000, "wall_ms": (ended - started) * 1000, "tokens": tokens, "text": text}
    if tokens > 1:
        out["step_ms"] = (ended - first) * 1000 / (tokens - 1)
    if server_prefill is not None:
        out["server_prefill_ms"] = server_prefill
        out["prompt_n"] = prompt_n
    return out


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summarize(rows):
    ttft = []
    wall = []
    steps = []
    prefill = []
    tokens = []
    for r in rows:
        ttft.append(r["ttft_ms"])
        wall.append(r["wall_ms"])
        tokens.append(r["tokens"])
        if "step_ms" in r:
            steps.append(r["step_ms"])
        if "server_prefill_ms" in r:
            prefill.append(r["server_prefill_ms"])
    report = {"n": len(rows), "ttft_p50": round(statistics.median(ttft), 1), "ttft_p90": round(percentile(ttft, 0.9), 1),
              "wall_p50": round(statistics.median(wall), 1), "wall_p90": round(percentile(wall, 0.9), 1),
              "tokens_p50": statistics.median(tokens)}
    if steps:
        report["step_ms_p50"] = round(statistics.median(steps), 2)
    if prefill:
        report["server_prefill_p50"] = round(statistics.median(prefill), 1)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["ollama", "openai"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True, help="name of this backend setup in the report")
    ap.add_argument("--prompts", default="ios/mac_check/bench_prompts.json")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--decode", type=int, nargs="+", default=[1, 7], help="output token counts to time")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[8, 32], help="parallel 1-token requests")
    ap.add_argument("--shared-prefix", action="store_true", help="no random tag: prompts share their prefix")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompts = []
    for p in json.load(open(args.prompts)):
        prompts.append(p["prompt"])
    base = args.base_url.rstrip("/")
    unique = not args.shared_prefix
    for _ in range(3):
        ask(args.backend, base, args.model, prompts[0], 1, unique)  # load the model and warm up

    report = {"label": args.label, "backend": args.backend, "model": args.model,
              "prefix": "shared" if args.shared_prefix else "unique"}
    answers = []
    for n in args.decode:
        rows = []
        for round_index in range(args.rounds):
            for i in range(len(prompts)):
                r = ask(args.backend, base, args.model, prompts[i], n, unique)
                rows.append(r)
                if n == 1 and round_index == 0:
                    answers.append(r["text"])
        report[f"out_{n}"] = summarize(rows)
        print(f"{args.label} {report['prefix']} | {n} output token(s): {report[f'out_{n}']}", flush=True)
    report["answers"] = answers

    for c in args.concurrency:
        work = []
        for _ in range(args.rounds * 2):
            for p in prompts:
                work.append(p)
        started = time.perf_counter()
        with ThreadPoolExecutor(c) as pool:
            rows = list(pool.map(lambda p: ask(args.backend, base, args.model, p, 1, unique), work))
        seconds = time.perf_counter() - started
        summary = summarize(rows)
        summary["decisions_per_s"] = round(len(work) / seconds, 1)
        report[f"concurrency_{c}"] = summary
        print(f"{args.label} {report['prefix']} | concurrency {c}: {summary}", flush=True)

    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()