#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


SYSTEM = "你是小红书的智能助手，熟悉小红书平台的内容和用户需求，能够帮助用户完成各种任务。"
SID_USER = (
    "以下是用户最近点击的笔记语义 SID，按时间顺序排列：\n\n"
    "{history}\n\n"
    "请根据用户的历史点击记录，预测用户下一步最可能点击的笔记标题。"
)
TITLE_USER = (
    "以下是用户最近点击的笔记标题，按时间顺序排列：\n\n"
    "{history}\n\n"
    "请根据用户的历史点击记录，预测用户下一步最可能点击的笔记语义 SID。"
)


def clean(value):
    if value is None:
        return ""
    value = str(value)
    return "" if value.strip().lower() in {"none", "nan", "<na>"} else value


def load_note_data(root):
    notes = {}
    for path in sorted((root / "Qilin" / "notes").glob("*.parquet")):
        table = pq.read_table(path, columns=["note_idx", "note_title"])
        for idx, title in zip(table["note_idx"].to_numpy(), table["note_title"].to_pylist()):
            notes[int(idx)] = clean(title)
    sid_table = pq.read_table(root / "note_sids_v4.parquet", columns=[
        "note_idx", "sid_a", "sid_b", "sid_c", "collision_slot"
    ])
    sids = {
        int(idx): f"<a_{int(a)}><b_{int(b)}><c_{int(c)}><d_{int(d)}>"
        for idx, a, b, c, d in zip(
            sid_table["note_idx"].to_numpy(), sid_table["sid_a"].to_numpy(),
            sid_table["sid_b"].to_numpy(), sid_table["sid_c"].to_numpy(),
            sid_table["collision_slot"].to_numpy()
        )
    }
    return notes, sids


def messages(user, assistant):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    output = args.output_dir or root / "recommendation_alignment"
    output.mkdir(parents=True, exist_ok=True)
    titles, sids = load_note_data(root)
    source = root / "Qilin" / "recommendation_train" / "train-00000-of-00001.parquet"
    table = pq.read_table(source, columns=[
        "recent_clicked_note_idxs", "request_idx", "rec_result_details_with_idx"
    ])
    sid_path = output / "history_sid_to_title.jsonl"
    title_path = output / "history_title_to_sid.jsonl"
    sid_target_path = output / "history_sid_to_sid.jsonl"
    rows = 0
    requests = 0
    with sid_path.open("w", encoding="utf-8") as sid_out, title_path.open("w", encoding="utf-8") as title_out, sid_target_path.open("w", encoding="utf-8") as sid_target_out:
        for history, request_idx, details in zip(
            table["recent_clicked_note_idxs"].to_pylist(),
            table["request_idx"].to_numpy(),
            table["rec_result_details_with_idx"].to_pylist(),
        ):
            history = list(history or [])[-20:]
            history_sid = ",".join(sids[idx] for idx in history if idx in sids) or "无"
            history_title = ",".join(titles[idx] for idx in history if idx in titles and titles[idx]) or "无"
            targets = []
            seen = set()
            for item in details or []:
                if int(item.get("click", 0) or 0) != 1:
                    continue
                idx = int(item["note_idx"])
                if idx in seen or idx not in titles or idx not in sids:
                    continue
                seen.add(idx)
                targets.append(idx)
            if not targets:
                continue
            requests += 1
            for target_idx in targets:
                # Keep all three tasks aligned on exactly the same target pairs.
                if not titles[target_idx]:
                    continue
                sid_record = {
                    "messages": messages(SID_USER.format(history=history_sid), titles[target_idx]),
                    "request_idx": int(request_idx),
                    "target_note_idx": target_idx,
                }
                sid_out.write(json.dumps(sid_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                rows += 1
                sid_target_record = {
                    "messages": messages(
                        SID_USER.format(history=history_sid).replace(
                            "预测用户下一步最可能点击的笔记标题。",
                            "预测用户下一步最可能点击的笔记语义 SID。",
                        ),
                        sids[target_idx],
                    ),
                    "request_idx": int(request_idx),
                    "target_note_idx": target_idx,
                }
                sid_target_out.write(json.dumps(sid_target_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                title_record = {
                    "messages": messages(TITLE_USER.format(history=history_title), sids[target_idx]),
                    "request_idx": int(request_idx),
                    "target_note_idx": target_idx,
                }
                title_out.write(json.dumps(title_record, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"requests_with_clicks={requests}")
    print(f"training_pairs={rows}")
    print(sid_path)
    print(title_path)


if __name__ == "__main__":
    main()
