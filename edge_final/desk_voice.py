import math
import re
import struct
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WHISPER = ROOT / "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = ROOT / "whisper.cpp/models/ggml-base.bin"
PIPER = ROOT / ".piper_venv/bin/python"
PIPER_MODEL = ROOT / "src/models/Piper/ko_KR-kss-medium.onnx"
GEMMA_MODEL = ROOT / "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"

MIC_DEVICE = "plughw:2,0"   # arecord -l 로 확인한 번호로 수정
# 시동어: 젯슨아
# Whisper가 "제스", "체스"처럼 조금씩 다르게 적어서, 앞 두 글자의 초성이 ㅈㅅ(ㅉㅅ, ㅊㅅ 포함)이면 시동어로 본다
WAKE_CHOSUNG = [("ㅈ", "ㅅ"), ("ㅉ", "ㅅ"), ("ㅊ", "ㅅ")]
CHOSUNG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"

# 시연에 사용할 YOLO 클래스와 한국어 이름 (vision.py와 같게)
OBJECT_NAMES = {
    "mouse": "마우스",
    "remote": "리모컨",
    "cell phone": "휴대폰",
}

# 방향은 사용자 기준이다.
DIRECTIONS = {
    "left": "왼쪽으로",
    "right": "오른쪽으로",
    "forward": "몸에서 먼 쪽으로",
    "back": "몸 쪽으로",
}

STOP_WORDS = {"종료", "종료해줘", "그만", "그만해"}
YES_WORDS = ["네", "예", "응", "맞아", "있어"]
NO_WORDS = ["아니", "없어"]
LIST_WORDS = ["목록", "다시말해", "뭐있어", "뭐가있"]


def beep():
    """녹음 시작을 알리는 짧은 삐 소리를 재생한다."""
    rate = 16000
    samples = [
        int(5000 * math.sin(2 * math.pi * 880 * i / rate))
        for i in range(rate // 7)
    ]
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    subprocess.run(
        ["aplay", "-q", "-t", "raw", "-f", "S16_LE",
         "-r", str(rate), "-c", "1"],
        input=pcm,
        check=True,
    )


def speech_to_text(seconds=5, use_beep=True):
    """한국어 한 문장을 녹음해 문자열로 반환한다. 시동어 대기 중에는 삐 소리 없이 녹음한다."""
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "input.wav"
        if use_beep:
            beep()
        subprocess.run(
            ["pasuspender", "--", "arecord", "-q", "-D", MIC_DEVICE,
             "-t", "wav", "-f", "S16_LE", "-r", "16000",
             "-c", "1", "-d", str(seconds), str(wav)],
            check=True,
        )
        result = subprocess.run(
            [str(WHISPER), "-m", str(WHISPER_MODEL), "-f", str(wav),
             "-l", "ko", "--no-timestamps"],
            capture_output=True,
            encoding="utf-8",
            check=True,
        )
    text = result.stdout.strip()
    print("[인식]", text if text else "(아무것도 못 알아들음)")
    return text


@lru_cache(maxsize=24)
def synthesize(text):
    """최근 안내 문장 24개의 WAV를 메모리에 보관한다."""
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "response.wav"
        subprocess.run(
            [str(PIPER), "-m", "piper", "-m", str(PIPER_MODEL),
             "-f", str(wav), "--", text],
            check=True,
        )
        return wav.read_bytes()


def text_to_speech(text):
    """한국어 안내를 읽고 재생이 끝나면 돌아온다."""
    print("[엣지]", text)
    subprocess.run(
        ["aplay", "-q", "-t", "wav"],
        input=synthesize(text),
        check=True,
    )


def normalize(text):
    # Whisper가 붙이는 공백, 쉼표, 마침표를 정리한다.
    return re.sub(r"[\W_]+", "", text)


def josa(word, with_final, without_final):
    """받침이 있으면 with_final(이/은), 없으면 without_final(가/는)을 붙인다."""
    code = ord(word[-1]) - 0xAC00
    if 0 <= code <= 11171 and code % 28 != 0:
        return word + with_final
    return word + without_final


def visible_items(scene):
    return {
        obj["class"]: OBJECT_NAMES[obj["class"]]
        for obj in scene.get("objects", [])
        if obj.get("class") in OBJECT_NAMES
    }


def items_text(items):
    if items:
        return f"현재 책상에는 {josa(', '.join(items.values()), '이', '가')} 있습니다."
    return "현재 책상에서 찾을 수 있는 물건이 보이지 않아요."


def chosung(char):
    """한글 한 글자의 초성을 돌려준다. 한글이 아니면 None."""
    code = ord(char) - 0xAC00
    if 0 <= code <= 11171:
        return CHOSUNG[code // 588]
    return None


def split_wake_word(text):
    """시동어로 시작하면 (True, 시동어 뒤의 말), 아니면 (False, 원래 말)."""
    text = normalize(text)

    # Whisper가 영어로 적는 경우
    if text.lower().startswith("jetson"):
        return True, text[6:].removeprefix("아").removeprefix("야")

    if len(text) >= 2 and (chosung(text[0]), chosung(text[1])) in WAKE_CHOSUNG:
        rest = text[2:]
        return True, rest.removeprefix("아").removeprefix("야").removeprefix("이")

    return False, text


def wait_for_wake_word():
    """시동어가 들릴 때까지 2초씩 계속 듣는다. 시동어 뒤에 붙은 말이 있으면 돌려준다."""
    print("시동어(젯슨아) 대기 중...")
    while True:
        heard = speech_to_text(seconds=2, use_beep=False)
        found, rest = split_wake_word(heard)
        if found:
            print("[시동어 인식됨]")
            return rest


def listen_command():
    """시동어 → 삐 → 명령. '젯슨아 리모컨 찾아줘'를 한 번에 말한 경우도 처리한다."""
    rest = wait_for_wake_word()
    if len(rest) >= 2:
        return rest
    return speech_to_text()


def ask_yes_no(question):
    """네/아니요 질문. 세 번 못 알아들으면 아니요로 처리한다."""
    for _ in range(3):
        text_to_speech(question)
        answer = normalize(speech_to_text(seconds=3))
        # '아니 맞아' 같은 경우가 있어서 부정을 먼저 확인
        if any(word in answer for word in NO_WORDS):
            return False
        if any(word in answer for word in YES_WORDS):
            return True
        question = "네 또는 아니요로 대답해 주세요."
    return False


def select_target(text, llm):
    """사용자 요청을 YOLO 클래스 한 개로 변환한다. 모르는 물건이면 None."""
    _, command = split_wake_word(text)
    if not command:
        return None

    # 명확한 물건 이름은 Gemma 없이 바로 처리한다.
    for label, name in OBJECT_NAMES.items():
        if re.fullmatch(
            re.escape(name) + r"(?:을|를)?(?:찾아줘|찾아주세요)?",
            command,
        ):
            return label

    if llm is None:
        return None

    choices = ", ".join(f"{name}={label}" for label, name in OBJECT_NAMES.items())
    response = llm.create_chat_completion(
        messages=[
            {
                "role": "system",
                "content": (
                    "사용자가 찾으려는 물건을 후보에서 하나 고르세요. "
                    "해당 물건이 없거나 요청이 모호하면 NONE을 출력하세요. "
                    "영어 클래스 이름 또는 NONE만 출력하세요."
                ),
            },
            {"role": "user", "content": f"후보: {choices}\n요청: {text}"},
        ],
        temperature=0,
        max_tokens=12,
    )
    label = (response["choices"][0]["message"].get("content") or "").strip()
    return label if label in OBJECT_NAMES else None


def speak_guidance(name, events):
    """비전이 보내는 (상태, 방향)이 바뀔 때마다 안내를 읽는다. 삐 소리는 vision.py가 낸다."""
    text_to_speech(f"{name} 찾기를 시작합니다. 한 번에 한 방향으로 움직여 주세요.")
    previous = None

    for state, direction in events:
        event = (state, direction)
        if event == previous:
            continue
        previous = event

        if state == "arrived":
            text_to_speech(f"{name}에 도달했습니다. 손을 내려서 잡아보세요.")
            return

        if state == "no_hand":
            text_to_speech("손이 인식되지 않아요. 손을 카메라 아래에 보여주세요.")
        elif state == "lost":
            text_to_speech(f"{josa(name, '이', '가')} 보이지 않아요. 잠시 멈춰 주세요.")
        elif state == "stop":
            text_to_speech("멈추세요.")
        elif state == "move" and direction in DIRECTIONS:
            text_to_speech(f"{DIRECTIONS[direction]} 천천히 움직여 주세요.")
        elif state == "wrong" and direction in DIRECTIONS:
            text_to_speech(f"그쪽 방향이 아니에요. {DIRECTIONS[direction]} 움직여 주세요.")

    text_to_speech("위치 안내가 중단되었어요. 손을 멈춰 주세요.")


def run_dialogue(get_scene, guide_events, llm=None):
    """최신 탐지 결과와 이동 이벤트를 받아 음성 대화를 진행한다.

    get_scene()은 06강의 objects[].class 형식으로 탐지 결과를 반환한다.
    guide_events(target)는 안내를 요청받을 때 최신 (상태, 방향)을 전달한다.
    """
    # vision.py가 물건 목록을 만들 때까지 최대 10초 기다린다.
    for _ in range(20):
        if visible_items(get_scene()):
            break
        time.sleep(0.5)

    items = visible_items(get_scene())
    text_to_speech("안녕하세요. 저는 물건 찾기 시스템 엣지입니다.")
    text_to_speech(items_text(items))
    text_to_speech("젯슨아라고 부른 뒤 찾으실 물건을 말씀해 주세요.")

    skip_wake = False   # 바로 앞에서 질문했으면 시동어 없이 삐 소리 후 바로 듣는다

    while True:
        if skip_wake:
            request = speech_to_text()
            skip_wake = False
        else:
            request = listen_command()
        print("[사용자]", request)

        command = normalize(request)
        if command in STOP_WORDS:
            break

        # 녹음하는 동안 물건이 치워지거나 생겼을 수 있어 매번 최신 목록을 읽는다.
        items = visible_items(get_scene())

        if any(word in command for word in LIST_WORDS):
            text_to_speech(items_text(items))
            continue

        target = select_target(request, llm)

        if target is None:
            text_to_speech("찾을 수 없는 물건이에요. " + items_text(items))
            continue

        name = OBJECT_NAMES[target]

        if target not in items:
            text_to_speech(f"{josa(name, '은', '는')} 지금 책상에 없어요. " + items_text(items))
            continue

        if not ask_yes_no(f"{josa(name, '이', '가')} 맞나요?"):
            text_to_speech("다시 말씀해 주세요.")
            skip_wake = True
            continue

        speak_guidance(name, guide_events(target))

        if ask_yes_no("더 찾으실 물건이 있나요?"):
            text_to_speech("찾으실 물건을 말씀해 주세요.")
            skip_wake = True
        else:
            break

    text_to_speech("물건 찾기를 종료합니다.")


if __name__ == "__main__":
    from llama_cpp import Llama
    from json_link import get_scene, guide_events

    llm = Llama(
        model_path=str(GEMMA_MODEL),
        n_gpu_layers=-1,
        n_ctx=2048,
        n_batch=32,
        n_ubatch=32,
        verbose=False,
    )

    run_dialogue(get_scene, guide_events, llm)
