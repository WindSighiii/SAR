#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from data_process.paths import DATA_ROOT, RAW_ROOT


SYSTEM = "你是小红书的智能助手，熟悉小红书平台的内容和用户需求，能够帮助用户完成各种任务。"
USER_TEMPLATE = (
    "以下是用户交互过的笔记语义 SID，按时间顺序从早到晚排列：\n\n"
    "{history}\n\n"
    "当前搜索词：{query}\n\n"
    "请根据用户最近的点击记录和当前搜索词，预测用户最可能点击的笔记语义 SID。"
)


def load_sids(root):
    path = root / "note_sids_rq512_256_128_opq64x2_unbalanced_clean_v2.parquet"
    names = set(pq.read_schema(path).names)
    if "sid" in names:
        table = pq.read_table(path, columns=["note_idx", "sid"])
        return {int(idx): str(sid) for idx, sid in zip(
            table["note_idx"].to_numpy(), table["sid"].to_pylist()
        ) if sid}
    table = pq.read_table(path, columns=[
        "note_idx", "sid_a", "sid_b", "sid_c", "collision_slot"
    ])
    return {
        int(idx): f"<a_{int(a)}><b_{int(b)}><c_{int(c)}><d_{int(d)}>"
        for idx, a, b, c, d in zip(
            table["note_idx"].to_numpy(), table["sid_a"].to_numpy(),
            table["sid_b"].to_numpy(), table["sid_c"].to_numpy(),
            table["collision_slot"].to_numpy()
        )
    }


def clicked_sids(details, sids):
    result = []
    seen = set()
    for item in details or []:
        if float(item.get("click", 0) or 0) != 1:
            continue
        idx = int(item["note_idx"])
        if idx in seen or idx not in sids:
            continue
        seen.add(idx)
        result.append(sids[idx])
    return result


def history_text(history, sids):
    values = [sids[int(idx)] for idx in reversed((history or [])[:20]) if int(idx) in sids]
    return ",".join(values) if values else "无"


def prompt_completion(user, assistant=None):
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "completion": [] if assistant is None else [{"role": "assistant", "content": assistant}],
    }


def process(root, split, sids, supervised_handle=None, inference_handle=None):
    path = RAW_ROOT / split / "train-00000-of-00001.parquet"
    table = pq.read_table(path, columns=["query", "recent_clicked_note_idxs", "search_idx", "search_result_details_with_idx"])
    supervised_rows = 0
    inference_rows = 0
    queries = 0
    for query, history, search_idx, details in zip(
        table["query"].to_pylist(), table["recent_clicked_note_idxs"].to_pylist(),
        table["search_idx"].to_numpy(), table["search_result_details_with_idx"].to_pylist()
    ):
        labels = clicked_sids(details, sids)
        if not labels:
            continue
        queries += 1
        user = USER_TEMPLATE.format(history=history_text(history, sids), query="" if query is None else str(query))
        if supervised_handle is not None:
            for label in labels:
                record = {
                    **prompt_completion(user, label),
                    "search_idx": int(search_idx),
                    "label": label,
                }
                supervised_handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                supervised_rows += 1
        if inference_handle is not None:
            record = {
                **prompt_completion(user),
                "labels": labels,
                "search_idx": int(search_idx),
            }
            inference_handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            inference_rows += 1
    return queries, supervised_rows, inference_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    output = args.output_dir or root / "search_sid_ranking"
    output.mkdir(parents=True, exist_ok=True)
    sids = load_sids(root)
    with (
        (output / "train.jsonl").open("w", encoding="utf-8") as train,
        (output / "test.jsonl").open("w", encoding="utf-8") as test,
        (output / "inference.jsonl").open("w", encoding="utf-8") as inference,
    ):
        train_queries, train_rows, _ = process(root, "search_train", sids, supervised_handle=train)
        test_queries, test_rows, inference_rows = process(
            root, "search_test", sids, supervised_handle=test, inference_handle=inference
        )
    print(f"train_queries={train_queries} train_rows={train_rows}")
    print(f"test_queries={test_queries} test_rows={test_rows} inference_rows={inference_rows}")
    print(output)


if __name__ == "__main__":
    main()
