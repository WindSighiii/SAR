import json
import random
import re
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

root = Path("/data/WindSigh/qilin/SAR/data")
model = Path("/data/WindSigh/qilin/models/Qwen3-0.6B-SID-RQ512-256-128-OPQ64x2")
tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
vocab_size = json.loads((model / "config.json").read_text())["vocab_size"]
sid_re = re.compile(r"<a_\d+><b_\d+><c_\d+><d_\d+><e_\d+>")
pieces = [f"<{c}_{i}>" for c, n in zip("abcde", [512,256,128,64,64]) for i in range(n)]
lookup = dict(zip(pieces, tok.convert_tokens_to_ids(pieces)))
sid_ids = set(lookup.values())
assert len(sid_ids) == 1024 and min(sid_ids) >= 0 and max(sid_ids) < vocab_size
assert tok("".join(pieces), add_special_tokens=False)["input_ids"] == list(lookup.values())
print("vocab", len(sid_ids), min(sid_ids), max(sid_ids), vocab_size, flush=True)
rng = random.Random(115218)
groups = ["sid_alignment","recommendation_alignment","search_alignment","recommendation_sid_ranking","search_sid_ranking"]
summary = {}
tasks = Counter()
errors = []
example = None

def check(text, ids, stats, key):
    global example
    matches = sid_re.findall(text)
    assert len(matches) * 5 == len(re.findall(r"<[abcde]_\d+>", text)), "partial SID"
    expected = [lookup[p] for sid in matches for p in re.findall(r"<[^>]+>", sid)]
    positions = [i for i,t in enumerate(ids) if t in sid_ids]
    assert [ids[i] for i in positions] == expected, "token mismatch"
    for j in range(0, len(positions), 5):
        assert positions[j+4]-positions[j] == 4, "extra tokens"
    if matches and example is None:
        example = [matches[0],expected[:5]]
    stats[key] += len(matches)
    if key == "chat_sid" and positions and positions[-1] >= 1024:
        stats["sid_cut_rows"] += 1
    return len(matches)

for group in groups:
    stats = Counter()
    for path in sorted((root/group).rglob("*.jsonl")):
        stats["files"] += 1
        size = path.stat().st_size
        seen = set()
        with path.open("rb") as f:
            for attempt in range(500):
                if len(seen) == 32:
                    break
                f.seek(0 if not seen else rng.randrange(size))
                if seen:
                    f.readline()
                offset = f.tell()
                line = f.readline()
                if not line or offset in seen:
                    continue
                seen.add(offset)
                stats["rows"] += 1
                try:
                    row = json.loads(line)
                    msgs = (row["prompt"] + row["completion"] if "prompt" in row else row["messages"])
                    inference = path.name == "inference.jsonl"
                    task = row.get("task",path.stem)
                    tasks[task] += 1
                    encoded = tok.apply_chat_template(msgs, tokenize=True, enable_thinking=False, add_generation_prompt=inference, return_dict=True)
                    ids = encoded["input_ids"]
                    text = "\n".join(m["content"] for m in msgs)
                    count = check(text, ids, stats, "chat_sid")
                    stats["max_len"] = max(stats["max_len"],len(ids))
                    stats["over1024"] += int(len(ids)>1024)
                    if task in ("note_to_sid","query_to_sid","history_title_to_sid","train","test"):
                        assert sid_re.fullmatch(msgs[-1]["content"]), "bad target"
                    if task in ("sid_to_note","sid_to_query","history_sid_to_title"):
                        assert count, "missing input SID"
                    if inference:
                        assert row["labels"], "missing labels"
                        for sid in row["labels"]:
                            assert sid_re.fullmatch(sid), "bad label"
                            check(sid, tok.encode(sid,add_special_tokens=False), stats, "label_sid")
                    if "label" in row:
                        assert row["label"] == msgs[-1]["content"], "different label"
                except Exception as exc:
                    errors.append([str(path.relative_to(root)),offset,str(exc)[:150]])
        assert len(seen)==32, path
    summary[group] = dict(stats)
    print(group, dict(stats), flush=True)
print("tasks",dict(tasks),"example",example,"errors",len(errors),errors[:3])
