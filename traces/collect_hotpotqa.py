"""
Collect real agent-workflow traces by running a ReAct agent on HotpotQA (owner: Hannah).

Each question is one workflow:
    LLM call -> tool (search / lookup on Wikipedia) -> LLM call -> tool -> ... -> finish[answer]
The prompt only grows (prompt + generated text + observation), so every step is a prefix
of the next, exactly like the synthetic traces. Only counts and timings are written, in the
format of traces/README.md, so replay/replay.py can replay the file unchanged.

What is real:   number of steps, prompt / output / observation lengths in Qwen3 tokens,
                tool latency (wall-clock time of the Wikipedia API calls in --tool wiki).
What is not:    replay rebuilds prompts from random token ids, so the replay measures
                serving behaviour, not answer accuracy (accuracy is stored as metadata).

Needs an OpenAI-compatible /v1/completions endpoint (vLLM) serving the same model that the
replay experiments use, so token counts match:

    python traces/collect_hotpotqa.py --llm_url http://127.0.0.1:8000 --n 50
    python traces/collect_hotpotqa.py --tool context --n 50     # no internet: search inside
                                                                # HotpotQA's own paragraphs
                                                                # (tool_s is then ~0, not real)

Tools (ReAct style):
    search[entity]   Wikipedia search, returns the beginning of the best-matching page
    lookup[keyword]  next sentence containing keyword in the current page
    finish[answer]   ends the workflow

--max_model_len must match vLLM's --max-model-len on BOTH devices; a workflow is cut at the
last step that fits ("truncated": true). Re-profile the backends if the trace is longer than
the current profile grid (router/profiles.py checks this).
"""
import argparse
import difflib
import json
import random
import re
import statistics
import string
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "hetero-llm-inference/0.1 (CMU 11-868 course project; trace collection)"

INSTRUCTIONS = """Answer the question by interleaving Thought, Action and Observation steps.
Thought reasons about the current situation. Action must be one of:
(1) search[entity]: searches Wikipedia and returns the first paragraph of the best match.
(2) lookup[keyword]: returns the next sentence containing keyword in the current page.
(3) finish[answer]: returns the answer and finishes. The answer should be short.
Write exactly one Thought and one Action per step.

Question: Which river flows through the capital of the country where the Eiffel Tower is located?
Thought 1: I need to find where the Eiffel Tower is, then the capital of that country, then its river.
Action 1: search[Eiffel Tower]
Observation 1: Eiffel Tower: The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.
Thought 2: The Eiffel Tower is in France, whose capital is Paris. I need the river that flows through Paris.
Action 2: search[Paris]
Observation 2: Paris: Paris is the capital and largest city of France.
Thought 3: The first paragraph does not name the river. I will look it up.
Action 3: lookup[river]
Observation 3: (Result 1 / 1) Paris is located in northern France, on the river Seine.
Thought 4: The Seine flows through Paris.
Action 4: finish[Seine]

Question: Who was born first, Ada Lovelace or Charles Babbage?
Thought 1: I need both birth dates.
Action 1: search[Ada Lovelace]
Observation 1: Ada Lovelace: Augusta Ada King, Countess of Lovelace (10 December 1815 - 27 November 1852) was an English mathematician and writer.
Thought 2: Ada Lovelace was born in 1815. Now Charles Babbage.
Action 2: search[Charles Babbage]
Observation 2: Charles Babbage: Charles Babbage (26 December 1791 - 18 October 1871) was an English polymath.
Thought 3: Babbage was born in 1791, before Lovelace (1815).
Action 3: finish[Charles Babbage]

"""

ACTION_RE = re.compile(r"Action\s*\d*\s*:\s*(search|lookup|finish)\s*\[(.*?)\]", re.I | re.S)


# ---------------------------------------------------------------- tools
def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def clip(text, n):
    if len(text) <= n:
        return text
    cut = text[:n]
    end = cut.rfind(". ")
    return (cut[:end + 1] if end > n // 2 else cut).strip() + " ..."


class Page:
    """Current page for lookup[], shared by both tool backends."""

    def __init__(self, obs_chars):
        self.obs_chars = obs_chars
        self.sentences, self.keyword, self.hits, self.next = [], None, [], 0

    def load(self, text):
        self.sentences, self.keyword = split_sentences(text), None

    def lookup(self, keyword):
        if not self.sentences:
            return "No page is open. Use search[entity] first."
        if keyword.lower() != self.keyword:
            self.keyword = keyword.lower()
            self.hits = [s for s in self.sentences if self.keyword in s.lower()]
            self.next = 0
        if self.next >= len(self.hits):
            return "No more results."
        self.next += 1
        return f"(Result {self.next} / {len(self.hits)}) {clip(self.hits[self.next - 1], self.obs_chars)}"


class WikiTool:
    """Live Wikipedia via the MediaWiki API: real tool latency."""

    def __init__(self, obs_chars, timeout_s):
        self.http = httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout_s)
        self.page = Page(obs_chars)
        self.obs_chars = obs_chars

    def _get(self, **params):
        r = self.http.get(WIKI_API, params={"format": "json", "formatversion": 2, **params})
        r.raise_for_status()
        return r.json()

    def search(self, entity):
        hits = self._get(action="query", list="search", srsearch=entity, srlimit=5)["query"]["search"]
        if not hits:
            return f"Could not find [{entity}]. Try a different search."
        title = hits[0]["title"]
        pages = self._get(action="query", prop="extracts", explaintext=1, redirects=1,
                          titles=title)["query"]["pages"]
        text = (pages[0].get("extract") or "").strip() if pages else ""
        text = re.sub(r"^\s*=+[^=\n]*=+\s*$", "", text, flags=re.M).strip()  # drop "== Section ==" lines
        if not text:
            return f"Could not find [{entity}]. Similar: {[h['title'] for h in hits[:5]]}."
        self.page.load(text)
        first = text.split("\n\n")[0].replace("\n", " ")
        return f"{title}: {clip(first, self.obs_chars)}"

    def lookup(self, keyword):
        return self.page.lookup(keyword)

    def close(self):
        self.http.close()


class ContextTool:
    """Offline fallback: search only HotpotQA's own 10 paragraphs. Tool time is ~0 (not real)."""

    def __init__(self, ex, obs_chars):
        ctx = ex["context"]
        self.paras = {t: " ".join(s) for t, s in zip(ctx["title"], ctx["sentences"])}
        self.page = Page(obs_chars)
        self.obs_chars = obs_chars

    def search(self, entity):
        titles = list(self.paras)
        lower = {t.lower(): t for t in titles}
        match = lower.get(entity.lower()) or next(
            (t for t in titles if entity.lower() in t.lower() or t.lower() in entity.lower()), None)
        if match is None:
            close = difflib.get_close_matches(entity, titles, n=1, cutoff=0.4)
            match = close[0] if close else None
        if match is None:
            return f"Could not find [{entity}]. Similar: {titles[:5]}."
        self.page.load(self.paras[match])
        return f"{match}: {clip(self.paras[match], self.obs_chars)}"

    def lookup(self, keyword):
        return self.page.lookup(keyword)

    def close(self):
        pass


# ---------------------------------------------------------------- scoring
def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------- agent
class ContextTooLong(Exception):
    pass


def complete(http, a, prompt):
    body = {"model": a.model, "prompt": prompt, "max_tokens": a.max_tokens, "temperature": 0,
            "stop": ["\nObservation", "Observation:", "\nQuestion:"]}
    r = http.post(f"{a.llm_url.rstrip('/')}/v1/completions", json=body)
    if r.status_code == 400 and "context length" in r.text.lower():
        raise ContextTooLong(r.text[:200])
    r.raise_for_status()
    d = r.json()
    return d["choices"][0]["text"], d["usage"]["prompt_tokens"], max(1, d["usage"]["completion_tokens"])


def run_question(ex, a):
    tool = WikiTool(a.obs_chars, a.tool_timeout_s) if a.tool == "wiki" else ContextTool(ex, a.obs_chars)
    http = httpx.Client(timeout=a.llm_timeout_s)
    prompt = INSTRUCTIONS + f"Question: {ex['question']}\nThought 1:"
    steps, answer, truncated, invalid, tool_errors = [], None, False, 0, 0
    try:
        for k in range(1, a.max_steps + 1):
            # vLLM rejects a prompt that does not fit; that ends the workflow as truncated
            try:
                text, n_prompt, n_out = complete(http, a, prompt)
            except ContextTooLong:
                truncated = True
                break
            if n_prompt + n_out > a.max_model_len:
                truncated = True
                break
            m = ACTION_RE.search(text)
            action, arg = (m.group(1).lower(), m.group(2).strip()) if m else (None, "")
            step = {"prompt_tokens": n_prompt, "output_tokens": n_out, "tool_s": 0.0,
                    "obs_tokens": 0, "action": action or "invalid"}
            steps.append(step)
            if action == "finish":
                answer = arg
                break
            if k == a.max_steps:
                break
            t0 = time.perf_counter()
            try:
                if action == "search":
                    obs = tool.search(arg)
                elif action == "lookup":
                    obs = tool.lookup(arg)
                else:
                    invalid += 1
                    obs = "Invalid action. Use search[entity], lookup[keyword] or finish[answer]."
            except httpx.HTTPError as e:
                tool_errors += 1
                obs = f"Tool error ({type(e).__name__}). Try again."
            step["tool_s"] = round(time.perf_counter() - t0, 4)
            # keep generated text verbatim so the context really is append-only
            if m:
                text = text[:m.end()]
            prompt += text.rstrip() + f"\nObservation {k}: {obs}\nThought {k + 1}:"
    finally:
        tool.close()
        http.close()

    # obs_tokens = growth not explained by the previous output; last step has no tool
    for cur, nxt in zip(steps, steps[1:]):
        cur["obs_tokens"] = max(0, nxt["prompt_tokens"] - cur["prompt_tokens"] - cur["output_tokens"])
    if steps:
        steps[-1]["tool_s"], steps[-1]["obs_tokens"] = 0.0, 0
    gold = ex["answer"]
    return {
        "wf_id": f"hotpot-{ex['id']}",
        "source": f"hotpotqa-{a.tool}",
        "arrival_s": 0.0,
        "question": ex["question"],
        "gold_answer": gold,
        "pred_answer": answer,
        "finished": answer is not None,
        "em": float(answer is not None and normalize(answer) == normalize(gold)),
        "f1": round(f1(answer, gold), 4) if answer is not None else 0.0,
        "type": ex.get("type"),
        "level": ex.get("level"),
        "truncated": truncated,
        "invalid_actions": invalid,
        "tool_errors": tool_errors,
        "model": a.model,
        "steps": steps,
    }


# ---------------------------------------------------------------- data + main
def load_questions(a):
    if a.data_file:
        rows = [json.loads(l) for l in open(a.data_file) if l.strip()]
    else:
        from datasets import load_dataset
        try:
            ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=a.split)
        except Exception:
            ds = load_dataset("hotpot_qa", "distractor", split=a.split, trust_remote_code=True)
        idx = random.Random(a.seed).sample(range(len(ds)), min(a.n, len(ds)))
        rows = [ds[i] for i in idx]
    if a.data_file:
        rows = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    return rows


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0


def summarize(wfs, out):
    kept = [w for w in wfs if w["steps"]]
    steps = [len(w["steps"]) for w in kept]
    gaps = [s["tool_s"] for w in kept for s in w["steps"][:-1]]
    obs = [s["obs_tokens"] for w in kept for s in w["steps"][:-1]]
    outs = [s["output_tokens"] for w in kept for s in w["steps"]]
    ctx = [w["steps"][-1]["prompt_tokens"] for w in kept]
    print(f"wrote {len(kept)} workflows -> {out}")
    print(f"finished {sum(w['finished'] for w in kept)}/{len(kept)}, "
          f"EM {statistics.mean(w['em'] for w in kept):.3f}, F1 {statistics.mean(w['f1'] for w in kept):.3f}, "
          f"truncated {sum(w['truncated'] for w in kept)}, "
          f"invalid actions {sum(w['invalid_actions'] for w in kept)}, "
          f"tool errors {sum(w['tool_errors'] for w in kept)}")
    print(f"steps per workflow: {dict(sorted(Counter(steps).items()))}  (total LLM calls {sum(steps)})")
    if gaps:
        print(f"tool_s:      mean {statistics.mean(gaps):.3f}  p50 {pct(gaps, .5):.3f}  "
              f"p90 {pct(gaps, .9):.3f}  max {max(gaps):.3f}")
        print(f"obs_tokens:  mean {statistics.mean(obs):.0f}  p50 {pct(obs, .5)}  max {max(obs)}")
    print(f"output_tokens: mean {statistics.mean(outs):.0f}  p50 {pct(outs, .5)}  max {max(outs)}")
    print(f"final prompt_tokens: p50 {pct(ctx, .5)}  max {max(ctx)}  (must fit the profile grid)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm_url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", default="traces/hotpotqa.jsonl")
    ap.add_argument("--n", type=int, default=50, help="number of questions")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--data_file", help="local JSONL with HotpotQA fields (id, question, answer, context)")
    ap.add_argument("--tool", choices=("wiki", "context"), default="wiki")
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=200, help="per LLM call")
    ap.add_argument("--max_model_len", type=int, default=16384, help="must match vLLM --max-model-len")
    ap.add_argument("--obs_chars", type=int, default=1200, help="observation length cap (characters)")
    ap.add_argument("--workers", type=int, default=4, help="questions collected in parallel")
    ap.add_argument("--llm_timeout_s", type=float, default=300)
    ap.add_argument("--tool_timeout_s", type=float, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = load_questions(a)
    t0 = time.time()
    done = 0

    def job(ex):
        nonlocal done
        wf = run_question(ex, a)
        done += 1
        print(f"[{done}/{len(rows)}] {wf['wf_id']}: {len(wf['steps'])} steps, "
              f"pred={wf['pred_answer']!r} gold={wf['gold_answer']!r}", flush=True)
        return wf

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        wfs = list(pool.map(job, rows))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for wf in wfs:
            if wf["steps"]:
                f.write(json.dumps(wf) + "\n")
    print(f"collection took {time.time() - t0:.0f}s")
    summarize(wfs, a.out)


if __name__ == "__main__":
    main()