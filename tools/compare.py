#!/usr/bin/env python3
"""Compare the answers of two running servers, e.g. the unpatched image against this repo (temperature 0, thinking off).

  python3 tools/compare.py http://127.0.0.1:8000 http://127.0.0.1:8001 [--nll]

- 60 multi-step word problems with known answers, on each server
- 28 greedy replies of 300 tokens: how many are identical, and where the rest first differ
- --nll: mean negative log-likelihood of fixed text (needs prompt_logprobs, so start both servers without speculation)
"""
import json, random, re, statistics, sys, sysconfig, urllib.request
from concurrent.futures import ThreadPoolExecutor

URLS = [u.rstrip("/") for u in sys.argv[1:] if u.startswith("http")]
MODEL = "qwen4-35b"


def post(base, path, body):
    r = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))


def ask(base, prompt, n):
    d = post(base, "/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
             "temperature": 0, "max_tokens": n, "chat_template_kwargs": {"enable_thinking": False}})
    return d["choices"][0]["message"]["content"] or ""


def problems(n=60):
    rnd, out = random.Random(11), []
    for i in range(n):
        a, b, c, d, e = (rnd.randint(*r) for r in ((12, 48), (6, 19), (2, 9), (5, 60), (2, 6)))
        kind = i % 3
        if kind == 0:
            q = (f"A shop has {a} boxes with {b} pens each. It sells {d} pens, then shares the rest equally among {e} "
                 f"shelves. How many pens are left over after sharing?")
            ans = (a * b - d) % e if a * b > d else 0
        elif kind == 1:
            q = (f"Tom saves {a} coins a week for {b} weeks, spends {d} coins, then doubles what he has left and gives away "
                 f"{c} coins. How many coins does he have?")
            ans = (a * b - d) * 2 - c
        else:
            q = (f"A bus starts with {a} people. At each of {c} stops {b} people get on and {e} get off. At the last stop "
                 f"{d % 10} more get off. How many people are on the bus?")
            ans = a + c * (b - e) - d % 10
        out.append((q + " Work it out step by step, then end with a line 'Answer: N'.", ans))
    return out


TOPICS = ["how a bicycle stays upright", "the water cycle", "why the sky is blue", "how vaccines work", "what inflation is",
          "how to make bread", "the rules of chess", "how a refrigerator works", "what a black hole is", "the history of tea"]
CODE = ["a binary search", "an LRU cache", "a JSON parser", "a Sudoku solver", "Dijkstra's algorithm", "a rate limiter",
        "a trie", "merge sort", "a CSV reader"]
GREEDY = ([f"Explain {t} in three short paragraphs." for t in TOPICS] + [f"Write {c} in Python with a short test." for c in CODE]
          + ["Count from 1 to 120.", "List the planets with one fact each.", "Translate to French: The train leaves at nine.",
             "Write a haiku about rain.", "Summarise the plot of Hamlet in five sentences.", "Give ten uses for a brick.",
             "Write a polite email asking for a refund.", "Compare SQL and NoSQL databases in a table.",
             "What is 48 times 37? Show the steps."])


def nll(base):
    import pathlib
    lib = pathlib.Path(sysconfig.get_paths()["stdlib"])
    total, count = 0.0, 0
    for f in ("argparse.py", "heapq.py", "textwrap.py", "statistics.py", "csv.py"):
        text = (lib / f).read_text()[:16000]
        d = post(base, "/v1/completions", {"model": MODEL, "prompt": text, "max_tokens": 1, "temperature": 0,
                                           "prompt_logprobs": 0})
        for tok in d["choices"][0]["prompt_logprobs"][1:]:
            total -= next(iter(tok.values()))["logprob"]
            count += 1
    return total / count, count


def run(base, prompts, n, workers=4):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda p: ask(base, p, n), prompts))


if "--nll" in sys.argv:
    for u in URLS:
        mean, count = nll(u)
        print(f"{u}: mean negative log-likelihood {mean:.4f} over {count} tokens")
    sys.exit()

probs = problems()
for u in URLS:
    got = run(u, [p for p, _ in probs], 700)
    def last(t):
        m = re.findall(r"Answer:\s*\**\s*\$?(-?[\d,]+)", t)
        return int(m[-1].replace(",", "")) if m else None
    print(f"{u}: word problems {sum(last(t) == a for t, (_, a) in zip(got, probs))}/{len(probs)} correct")
if len(URLS) == 2:
    a, b = (run(u, GREEDY, 300, workers=1) for u in URLS)
    first = [next((i for i, (x, y) in enumerate(zip(s, t)) if x != y), min(len(s), len(t))) for s, t in zip(a, b) if s != t]
    print(f"greedy replies: {sum(s == t for s, t in zip(a, b))}/{len(GREEDY)} identical; the rest first differ after a median of "
          f"{statistics.median(first) if first else 0:.0f} characters")
