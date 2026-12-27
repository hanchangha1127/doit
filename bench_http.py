import time, json, urllib.request, argparse


def call(endpoint, body=None):
    return json.load(
        urllib.request.urlopen(
            urllib.request.Request(
                "http://127.0.0.1:8080/" + endpoint,
                data=json.dumps(body).encode() if body else None,
                headers={"Content-Type": "application/json"},
            ),
            timeout=240,
        )
    )


parser = argparse.ArgumentParser()
parser.add_argument("--items", type=int, choices=(400, 660), default=400)
args = parser.parse_args()
words = [
    "teal",
    "green",
    "black",
    "blue",
    "red",
    "orange",
    "yellow",
    "pink",
    "brown",
    "gold",
    "gray",
    "violet",
]
prompt = (
    "\n".join("Item " + str(i) + ": " + words[i % 12] for i in range(args.items))
    + "\nWhat color is item 326? Reply with one word."
)
stats = call("api/status")
assert not stats["busy"]
t = time.perf_counter()
data = call(
    "v1/chat/completions",
    dict(
        model="doit-nano",
        max_tokens=3,
        reasoning_effort="off",
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    ),
)
s = call("api/status")
summary = {"answer": data["choices"][0]["message"]["content"], "time": time.perf_counter() - t}
summary.update(
    {
        k: s.get(k)
        for k in "prompt_tokens prefill_tps ttft prefill_gpu_average prefill_gpu_samples prefill_gpu_above80 reads read_bytes cache_slots preloaded group_savings ram_slots".split()
    }
)
summary["tile"] = s.get("tile")
summary["expert_drive"] = s.get("expert_drive")
assert summary["answer"].lower().strip(" .") == "black", summary
print(json.dumps(summary, indent=2))
