"""Quick correctness check of a running server: facts, sums, thinking, a tool call, code.
python3 tools/smoke.py [BASE_URL]"""
import json, random, sys, time, urllib.request
B = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
def chat(msgs, **k):
    body = {"model": "qwen4-35b", "messages": msgs if isinstance(msgs, list) else [{"role": "user", "content": msgs}],
            "temperature": 0, "max_tokens": 1500, **k}
    t = time.time()
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(r, timeout=300))
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode()[:300]}, 0, time.time() - t
    return d["choices"][0]["message"], d["usage"]["completion_tokens"], time.time() - t
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
ok = n = 0
def check(name, good, shown=""):
    global ok, n
    n += 1; ok += bool(good); print(("pass " if good else "FAIL ") + name, "|", str(shown).replace("\n", " ")[:170])
for q, want in [("Capital of Australia? One word.", "Canberra"), ("What is 17 times 23? Number only.", "391"),
                ("Who wrote Pride and Prejudice? Name only.", "Austen"), ("Translate 'good morning' to French.", "onjour"),
                ("Is 91 prime? Answer yes or no, then the factors.", "7")]:
    m, _, _ = chat(q, **OFF); c = m.get("content") or str(m); check(q[:40], want in c, c)
rnd = random.Random(4); good = 0
for _ in range(20):
    a, b = rnd.randint(100, 999), rnd.randint(100, 999)
    m, _, _ = chat(f"{a} + {b} = ? Number only.", **OFF); good += str(a + b) in (m.get("content") or "").replace(",", "")
check("20 sums", good == 20, f"{good}/20")
m, tok, s = chat("A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. What does the ball cost?", max_tokens=4000)
check("thinking on", "0.05" in (m.get("content") or "") or "5 cents" in (m.get("content") or ""), f"{tok} tokens, {s:.1f}s, thinking={len(m.get('reasoning') or m.get('reasoning_content') or '')} chars: {m.get('content')}")
m, _, _ = chat("What's the weather in Tokyo in celsius? Use the tool.", tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}], max_tokens=3000)
tc = (m.get("tool_calls") or [{}])[0]; check("tool call", tc.get("function", {}).get("name") == "get_weather" and "Tokyo" in tc.get("function", {}).get("arguments", ""), tc or m)
m, tok, s = chat("Write a Python function that merges two sorted lists, with a short test.", **OFF)
c = m.get("content") or ""; words = c.split(); check("code, no repetition", "def " in c and len(set(words)) > len(words) * .25, f"{tok} tokens in {s:.1f}s = {tok / s:.0f} tok/s")
print(f"{ok}/{n} passed")
