#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from data_process.paths import DATA_ROOT, RAW_ROOT


SYSTEM = "你是小红书的智能助手，熟悉小红书平台的内容和用户需求，能够帮助用户完成各种任务。"
SID_USER = (
    "以下是用户交互过的笔记语义 SID，按时间顺序从早到晚排列：\n\n"
    "{history}\n\n"
    "请根据用户的历史点击记录，预测用户下一步最可能点击的笔记标题。"
)
TITLE_USER = (
    "以下是用户交互过的笔记标题，按时间顺序从早到晚排列：\n\n"
    "{history}\n\n"
    "请根据用户的历史点击记录，预测用户下一步最可能点击的笔记语义 SID。"
)
STAGE3_USER = (
    "以下是用户交互过的笔记语义 SID，按时间顺序从早到晚排列：\n\n"
    "{history}\n\n"
    "请根据用户的历史点击记录，预测用户下一步最可能点击的笔记语义 SID。"
)


def clean(value):
    if value is None:
        return ""
    value = str(value)
    return "" if value.strip().lower() in {"none", "nan", "<na>"} else value


def load_sids(path):
    names = set(pq.read_schema(path).names)
    if "sid" in names:
        table = pq.read_table(path, columns=["note_idx", "sid"])
        return {int(idx): clean(sid) for idx, sid in zip(
            table["note_idx"].to_numpy(), table["sid"].to_pylist()
        ) if clean(sid)}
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


def load_note_data(root):
    notes = {}
    for path in sorted((RAW_ROOT / "notes").glob("*.parquet")):
        table = pq.read_table(path, columns=["note_idx", "note_title", "note_content"])
        for idx, title, content in zip(
            table["note_idx"].to_numpy(), table["note_title"].to_pylist(),
            table["note_content"].to_pylist()
        ):
            notes[int(idx)] = (clean(title), clean(content))
    return notes


def prompt_completion(user, assistant=None):
    return {
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "completion": [] if assistant is None else [{"role": "assistant", "content": assistant}],
    }


def valid_indices(values, notes, sids):
    return [int(idx) for idx in (values or []) if int(idx) in notes and int(idx) in sids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--ranking-output-dir", type=Path, default=None)
    ap.add_argument("--sid-file", type=Path, default=None)
    args = ap.parse_args()

    root = args.root
    output = args.output_dir or root / "recommendation_alignment"
    output.mkdir(parents=True, exist_ok=True)
    ranking_output = args.ranking_output_dir or root / "recommendation_sid_ranking"
    ranking_output.mkdir(parents=True, exist_ok=True)
    sid_file = args.sid_file or root / "note_sids_rq512_256_128_opq64x2_unbalanced_clean.parquet"
    notes = load_note_data(root)
    sids = load_sids(sid_file)

    stage2_path = output / "recommendation_alignment.jsonl"
    stage3_train_path = ranking_output / "train.jsonl"
    stage3_test_path = ranking_output / "test.jsonl"
    stage3_inference_path = ranking_output / "inference.jsonl"
    train_source = RAW_ROOT / "recommendation_train" / "train-00000-of-00001.parquet"
    test_source = RAW_ROOT / "recommendation_test" / "train-00000-of-00001.parquet"

    train_requests = train_rows = test_requests = test_rows = inference_rows = 0
    with (
        stage2_path.open("w", encoding="utf-8") as stage2,
        stage3_train_path.open("w", encoding="utf-8") as stage3_train,
        stage3_test_path.open("w", encoding="utf-8") as stage3_test,
        stage3_inference_path.open("w", encoding="utf-8") as stage3_inference,
    ):
        for source, training in ((train_source, True), (test_source, False)):
            table = pq.read_table(source, columns=[
                "recent_clicked_note_idxs", "request_idx", "rec_result_details_with_idx"
            ])
            for history, request_idx, details in zip(
                table["recent_clicked_note_idxs"].to_pylist(),
                table["request_idx"].to_numpy(),
                table["rec_result_details_with_idx"].to_pylist(),
            ):
                valid_history = valid_indices(list(reversed((history or [])[:20])), notes, sids)
                if not valid_history:
                    continue
                history_sid = ",".join(sids[idx] for idx in valid_history)
                history_title = ",".join(notes[idx][0] for idx in valid_history)
                targets = []
                seen = set()
                for item in details or []:
                    if int(item.get("click", 0) or 0) != 1:
                        continue
                    idx = int(item["note_idx"])
                    if idx in seen or idx not in notes or idx not in sids:
                        continue
                    seen.add(idx)
                    targets.append(idx)
                if not targets:
                    continue

                if training:
                    train_requests += 1
                    for target_idx in targets:
                        if notes[target_idx][0].strip():
                            stage2.write(json.dumps({
                                "task": "history_sid_to_title",
                                **prompt_completion(SID_USER.format(history=history_sid), notes[target_idx][0]),
                                "request_idx": int(request_idx),
                                "target_note_idx": target_idx,
                            }, ensure_ascii=False, separators=(",", ":")) + "\n")
                        stage2.write(json.dumps({
                            "task": "history_title_to_sid",
                            **prompt_completion(TITLE_USER.format(history=history_title), sids[target_idx]),
                            "request_idx": int(request_idx),
                            "target_note_idx": target_idx,
                        }, ensure_ascii=False, separators=(",", ":")) + "\n")
                        stage3_train.write(json.dumps({
                            **prompt_completion(STAGE3_USER.format(history=history_sid), sids[target_idx]),
                            "request_idx": int(request_idx),
                            "target_note_idx": target_idx,
                        }, ensure_ascii=False, separators=(",", ":")) + "\n")
                        train_rows += 1
                else:
                    test_requests += 1
                    for target_idx in targets:
                        stage3_test.write(json.dumps({
                            **prompt_completion(STAGE3_USER.format(history=history_sid), sids[target_idx]),
                            "request_idx": int(request_idx),
                            "target_note_idx": target_idx,
                        }, ensure_ascii=False, separators=(",", ":")) + "\n")
                        test_rows += 1
                    stage3_inference.write(json.dumps({
                        **prompt_completion(STAGE3_USER.format(history=history_sid)),
                        "labels": [sids[idx] for idx in targets],
                        "request_idx": int(request_idx),
                    }, ensure_ascii=False, separators=(",", ":")) + "\n")
                    inference_rows += 1

    print(f"train_requests={train_requests} train_pairs={train_rows}")
    print(f"test_requests={test_requests} test_pairs={test_rows} inference_rows={inference_rows}")
    print(output)


if __name__ == "__main__":
    main()
