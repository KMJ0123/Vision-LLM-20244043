# desk_voice.py에서 import해서 쓰는 연결 함수들
# run_dialogue(get_scene, guide_events, llm) 에 그대로 넣으면 됨
import json
import os
import time


SCENE_PATH = "src/output/scene.json"
TARGET_PATH = "src/output/target.json"
GUIDE_PATH = "src/output/guide.json"


def save_json(path, data):
    temp_path = path + ".tmp"

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

    os.replace(temp_path, path)


def load_json(path):
    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# 비전이 저장한 최신 물건 목록
def get_scene():
    scene = load_json(SCENE_PATH)

    if scene is None:
        return {"objects": []}

    return scene


# 찾을 물건을 비전에 보내고, 안내 상태가 바뀔 때마다 (상태, 방향)을 넘겨줌
def guide_events(target):
    old = load_json(GUIDE_PATH)
    last_id = old["id"] if old else None

    save_json(TARGET_PATH, {"target": target})

    while True:
        guide = load_json(GUIDE_PATH)

        if guide is not None and guide["id"] != last_id:
            last_id = guide["id"]
            yield guide["status"], guide["direction"]

            if guide["status"] == "arrived":
                save_json(TARGET_PATH, {"target": None})
                return

        time.sleep(0.1)
