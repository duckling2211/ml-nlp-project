"""Seed realistic Vietnamese student posts & comments across ALL available models in ModelHub."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.aspects import analyze_aspects, is_inquiry_question
from api.demo_db import DemoStore
from api.main import ModelHub

SAMPLE_POSTS = [
    ("sv_demo", "Học #Nguyễn Minh An rất cuốn, giảng bài dễ hiểu, ví dụ thực tế rõ ràng và nhiệt tình hỗ trợ sinh viên!"),
    ("sv_demo", "#Nguyễn Minh An kiến thức chuyên môn sâu rộng, chia sẻ kinh nghiệm thực chiến hay nhưng bài tập và deadline hơi nặng."),
    ("sv_demo", "#Nguyễn Minh An dạy bình thường, đúng giờ theo lịch trình môn học, slide đăng đầy đủ trên moodle."),
    ("sv_lan", "Mình thấy #Nguyễn Minh An chấm điểm hơi gắt và nói nhanh quá nên nhiều đoạn khó hiểu."),
    ("sv_lan", "Cô #Trần Thu Hà thân thiện, vui tính, sửa bài tập rất chi tiết, tài liệu đầy đủ dễ ôn thi."),
    ("sv_demo", "#Trần Thu Hà giảng hơi nhanh nhưng thái độ rất tận tâm, luôn trả lời câu hỏi của sinh viên."),
    ("sv_lan", "#Lê Hoàng Nam có nhiều kinh nghiệm nghiên cứu, kiến thức vững nhưng đọc slide hơi buồn ngủ."),
    ("sv_demo", "Mọi người cho em xin review về #Nguyễn Minh An với ạ?"),
]

SAMPLE_COMMENTS = [
    (0, "sv_lan", "Đồng ý luôn, #Nguyễn Minh An dạy hay, chấm dễ, tích cực lắm."),
    (1, "sv_demo", "Đúng rồi, bài tập đồ án của #Nguyễn Minh An hơi nhiều nhưng làm xong hiểu sâu kiến thức lắm."),
]


def _build_items(store: DemoStore, hub: ModelHub, model_ids: list[str], text: str) -> list[dict]:
    items = []
    for seg in store.extract_lecturer_segments(text):
        if is_inquiry_question(seg["raw_segment"]):
            items.append(
                {
                    "lecturer": seg["lecturer"],
                    "analyzed_text": seg["analyzed_text"],
                    "prediction_result": None,
                    "aspect_results": [],
                }
            )
            continue
        for mid in model_ids:
            pred = hub.predict_one(seg["analyzed_text"], mid, top_k=12, explain=True)
            aspects = analyze_aspects(seg["analyzed_text"], hub, mid)
            items.append(
                {
                    "lecturer": seg["lecturer"],
                    "analyzed_text": seg["analyzed_text"],
                    "prediction_result": pred,
                    "aspect_results": aspects,
                }
            )
    return items


def main() -> None:
    hub = ModelHub()
    model_ids = [
        m
        for m in ("phobert_weighted", "logreg", "linear_svm")
        if hub.model_info.get(m, {}).get("available")
    ]
    if not model_ids:
        raise RuntimeError("No available local model in ModelHub.")

    store = DemoStore()
    users = {"sv_demo": store.authenticate("sv_demo", "123456")}
    try:
        users["sv_lan"] = store.create_student("sv_lan", "123456", "Lan Anh")
    except ValueError:
        users["sv_lan"] = store.authenticate("sv_lan", "123456")

    created_ids = []
    for uname, text in SAMPLE_POSTS:
        post = store.create_post(users[uname]["id"], text, analyzed_items=_build_items(store, hub, model_ids, text))
        created_ids.append(post["id"])
    for idx, uname, c_text in SAMPLE_COMMENTS:
        store.create_comment(
            created_ids[idx], users[uname]["id"], c_text, analyzed_items=_build_items(store, hub, model_ids, c_text)
        )
    print(f"Seeded {len(SAMPLE_POSTS)} posts and {len(SAMPLE_COMMENTS)} comments across models={model_ids}.")


if __name__ == "__main__":
    main()
