#!/usr/bin/env python3
"""Build recommendation/search datasets split by positive behavior label."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import pyarrow.parquet as pq
from data_process.note_text import load_notes as load_note_records
from data_process.note_text import load_tokenizer, write_note_fields
from data_process.paths import DATA_ROOT, RAW_ROOT


SYSTEM = "你是小红书的智能助手，熟悉小红书平台的内容和用户需求，能够帮助用户完成各种任务。"
BEHAVIORS = ("click", "collect", "comment", "like", "share", "all_positive")
BEHAVIOR_FIELDS = ("click", "collect", "comment", "like", "share")


def clean(value):
    if value is None:
        return ""
    value = str(value)
    return "" if value.strip().lower() in {"none", "nan", "<na>"} else value


def is_positive(item, behavior):
    if behavior == "all_positive":
        return any(float(item.get(field, 0) or 0) > 0 for field in BEHAVIOR_FIELDS)
    return float(item.get(behavior, 0) or 0) > 0


def load_sids(path):
    names = set(pq.read_schema(path).names)
    if "sid" in names:
        table = pq.read_table(path, columns=["note_idx", "sid"])
        return {
            int(idx): clean(sid)
            for idx, sid in zip(table["note_idx"].to_numpy(), table["sid"].to_pylist())
            if clean(sid)
        }
    table = pq.read_table(path, columns=["note_idx", "sid_a", "sid_b", "sid_c", "collision_slot"])
    return {
        int(idx): f"<a_{int(a)}><b_{int(b)}><c_{int(c)}><d_{int(d)}>"
        for idx, a, b, c, d in zip(
            table["note_idx"].to_numpy(), table["sid_a"].to_numpy(),
            table["sid_b"].to_numpy(), table["sid_c"].to_numpy(),
            table["collision_slot"].to_numpy()
        )
    }


def prompt_completion(user, assistant=None):
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "completion": [] if assistant is None else [{"role": "assistant", "content": assistant}],
    }


def write_json(handle, record):
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def chronological_history(history, sids):
    # Qilin stores the most recent click first. Select the window before reversing.
    return [int(i) for i in reversed((history or [])[:20]) if int(i) in sids]


def history_prompt(values, field="语义 SID"):
    return f"以下是用户交互过的笔记{field}，按时间顺序从早到晚排列：\n\n{values}"


def write_definition(path, behavior):
    path.write_text(
        json.dumps(
            {
                "label_behavior": behavior,
                "positive_rule": (
                    "any of click/collect/comment/like/share > 0"
                    if behavior == "all_positive"
                    else f"{behavior} > 0"
                ),
                "history_rule": "recent_clicked_note_idxs[:20], valid SID only, oldest to newest",
                "source_fields": list(BEHAVIOR_FIELDS),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def open_outputs(root, kind, behavior, stack):
    directory = root / kind / behavior
    directory.mkdir(parents=True, exist_ok=True)
    write_definition(directory / "label_definition.json", behavior)
    if kind.endswith("alignment"):
        handle = stack.enter_context((directory / f"{kind}.jsonl").open("w", encoding="utf-8"))
        return {"merged": handle}
    handles = {}
    for name in ("train", "test", "inference"):
        handles[name] = stack.enter_context((directory / f"{name}.jsonl").open("w", encoding="utf-8"))
    return handles


def recommendation(root, notes, sids, stack, output_root):
    align = {b: open_outputs(output_root, "recommendation_alignment", b, stack) for b in BEHAVIORS}
    rank = {b: open_outputs(output_root, "recommendation_sid_ranking", b, stack) for b in BEHAVIORS}
    paths = {
        True: RAW_ROOT / "recommendation_train" / "train-00000-of-00001.parquet",
        False: RAW_ROOT / "recommendation_test" / "train-00000-of-00001.parquet",
    }
    stats = {b: {"train_requests": 0, "train_pairs": 0, "skipped_empty_title": 0, "test_requests": 0, "test_pairs": 0, "inference_rows": 0} for b in BEHAVIORS}
    for training, path in paths.items():
        table = pq.read_table(path, columns=["recent_clicked_note_idxs", "request_idx", "rec_result_details_with_idx"])
        for history, request_idx, details in zip(
            table["recent_clicked_note_idxs"].to_pylist(), table["request_idx"].to_numpy(),
            table["rec_result_details_with_idx"].to_pylist()
        ):
            valid_history = [i for i in chronological_history(history, sids) if i in notes]
            if not valid_history:
                continue
            history_sid = ",".join(sids[i] for i in valid_history)
            history_title = ",".join(notes[i]["title_truncated"] for i in valid_history if notes[i]["title_truncated"].strip())
            for behavior in BEHAVIORS:
                targets, seen = [], set()
                for item in details or []:
                    if not is_positive(item, behavior):
                        continue
                    idx = int(item["note_idx"])
                    if idx in seen or idx not in notes or idx not in sids:
                        continue
                    seen.add(idx)
                    targets.append(idx)
                if not targets:
                    continue
                if behavior == "all_positive":
                    instruction = "请根据用户的历史记录，预测用户最可能交互的笔记"
                else:
                    instruction = "请根据用户的历史点击记录，预测用户下一步最可能点击的笔记"
                stage3_user = f"{history_prompt(history_sid)}\n\n{instruction}语义 SID。"
                if training:
                    stats[behavior]["train_requests"] += 1
                    sid_user = f"{history_prompt(history_sid)}\n\n{instruction}标题。"
                    title_user = f"{history_prompt(history_title, '标题')}\n\n{instruction}语义 SID。"
                    for target in targets:
                        title = notes[target]["title_truncated"]
                        if title.strip():
                            write_json(align[behavior]["merged"], {"task": "history_sid_to_title", **prompt_completion(sid_user, title), "request_idx": int(request_idx), "target_note_idx": target})
                        else:
                            stats[behavior]["skipped_empty_title"] += 1
                        if history_title:
                            write_json(align[behavior]["merged"], {"task": "history_title_to_sid", **prompt_completion(title_user, sids[target]), "request_idx": int(request_idx), "target_note_idx": target})
                        write_json(rank[behavior]["train"], {**prompt_completion(stage3_user, sids[target]), "request_idx": int(request_idx), "target_note_idx": target})
                        stats[behavior]["train_pairs"] += 1
                else:
                    stats[behavior]["test_requests"] += 1
                    for target in targets:
                        write_json(rank[behavior]["test"], {**prompt_completion(stage3_user, sids[target]), "request_idx": int(request_idx), "target_note_idx": target})
                        stats[behavior]["test_pairs"] += 1
                    write_json(rank[behavior]["inference"], {**prompt_completion(stage3_user), "labels": [sids[i] for i in targets], "request_idx": int(request_idx)})
                    stats[behavior]["inference_rows"] += 1
    return stats


def search(root, notes, sids, stack, output_root):
    align = {b: open_outputs(output_root, "search_alignment", b, stack) for b in BEHAVIORS}
    rank = {b: open_outputs(output_root, "search_sid_ranking", b, stack) for b in BEHAVIORS}
    stats = {b: {"train_queries": 0, "train_pairs": 0, "alignment_queries": 0, "alignment_pairs": 0, "test_queries": 0, "test_pairs": 0, "inference_rows": 0} for b in BEHAVIORS}
    alignment_table = pq.read_table(RAW_ROOT / "search_train" / "train-00000-of-00001.parquet", columns=["query", "search_idx", "search_result_details_with_idx"])
    for query, search_idx, details in zip(alignment_table["query"].to_pylist(), alignment_table["search_idx"].to_numpy(), alignment_table["search_result_details_with_idx"].to_pylist()):
        query = clean(query)
        for behavior in BEHAVIORS:
            targets, seen = [], set()
            for item in details or []:
                if not is_positive(item, behavior):
                    continue
                idx = int(item["note_idx"])
                if idx in seen or idx not in notes or idx not in sids:
                    continue
                seen.add(idx)
                targets.append(idx)
            if not targets:
                continue
            stats[behavior]["alignment_queries"] += 1
            for idx in targets:
                sid = sids[idx]
                title = notes[idx]["title_truncated"]
                write_json(align[behavior]["merged"], {"task": "query_to_sid", **prompt_completion(f"请根据以下搜索词生成最相关笔记的语义 SID。\n\n搜索词：{query}", sid), "note_idx": idx, "search_idx": int(search_idx)})
                if title.strip():
                    write_json(align[behavior]["merged"], {"task": "query_to_note", **prompt_completion(f"请根据以下搜索词生成最相关笔记的标题。\n\n搜索词：{query}", title), "note_idx": idx, "search_idx": int(search_idx)})
                write_json(align[behavior]["merged"], {"task": "sid_to_query", **prompt_completion(f"请根据以下笔记的语义 SID 生成可能的搜索词。\n\n语义 SID：{sid}", query), "note_idx": idx, "search_idx": int(search_idx)})
                if title.strip():
                    write_json(align[behavior]["merged"], {"task": "note_to_query", **prompt_completion(f"请根据以下笔记的标题生成可能的搜索词。\n\n标题：{title}", query), "note_idx": idx, "search_idx": int(search_idx)})
                stats[behavior]["alignment_pairs"] += 1

    for split, name in (("search_train", "train"), ("search_test", "test")):
        table = pq.read_table(RAW_ROOT / split / "train-00000-of-00001.parquet", columns=["query", "recent_clicked_note_idxs", "search_idx", "search_result_details_with_idx"])
        for query, history, search_idx, details in zip(table["query"].to_pylist(), table["recent_clicked_note_idxs"].to_pylist(), table["search_idx"].to_numpy(), table["search_result_details_with_idx"].to_pylist()):
            query = clean(query)
            history_text = ",".join(sids[i] for i in chronological_history(history, sids)) or "无"
            for behavior in BEHAVIORS:
                targets, seen = [], set()
                for item in details or []:
                    if not is_positive(item, behavior):
                        continue
                    idx = int(item["note_idx"])
                    if idx in seen or idx not in sids:
                        continue
                    seen.add(idx)
                    targets.append(idx)
                if not targets:
                    continue
                stats[behavior][f"{name}_queries"] += 1
                if behavior == "all_positive":
                    user = f"{history_prompt(history_text)}\n\n当前搜索词：{query}\n\n请根据用户的历史记录和当前搜索词，预测用户最可能交互的笔记语义 SID。"
                else:
                    user = f"{history_prompt(history_text)}\n\n当前搜索词：{query}\n\n请根据用户最近的点击记录和当前搜索词，预测用户最可能点击的笔记语义 SID。"
                for idx in targets:
                    write_json(rank[behavior][name], {**prompt_completion(user, sids[idx]), "search_idx": int(search_idx), "label": sids[idx]})
                    stats[behavior][f"{name}_pairs"] += 1
                if name == "test":
                    write_json(rank[behavior]["inference"], {**prompt_completion(user), "labels": [sids[i] for i in targets], "search_idx": int(search_idx)})
                    stats[behavior]["inference_rows"] += 1
    return stats


def read_note_fields(path):
    notes = {}
    columns = ["note_idx", "note_title", "title_truncated"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
        for row in batch.to_pylist():
            notes[row["note_idx"]] = {
                "title": clean(row["note_title"]),
                "title_truncated": row["title_truncated"],
            }
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--sid-file", type=Path, default=None)
    ap.add_argument("--output-root", type=Path, help="Defaults to ROOT/chronological")
    ap.add_argument("--note-fields", type=Path, help="Reuse an existing note_text_fields.parquet")
    args = ap.parse_args()
    root = args.root
    sid_file = args.sid_file or root / "note_sids_rq512_256_128_opq64x2_unbalanced_clean_v2.parquet"
    output_root = args.output_root or root / "chronological"
    output_root.mkdir(parents=True, exist_ok=True)
    sids = load_sids(sid_file)
    if args.note_fields:
        note_fields_path = args.note_fields
        notes = read_note_fields(note_fields_path)
    else:
        notes = load_note_records(root, load_tokenizer())
        note_fields_path = write_note_fields(output_root, notes)
    with ExitStack() as stack:
        recommendation_stats = recommendation(root, notes, sids, stack, output_root)
        search_stats = search(root, notes, sids, stack, output_root)
    summary = {"recommendation": recommendation_stats, "search": search_stats}
    (output_root / "behavioral_dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"note_fields": str(note_fields_path), "summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
