"""12주차 실습: 말로 켜는 전등 - 노트북 쪽 프로그램

실행:  python listen.py              (XIAO 포트를 자동으로 찾음)
       python listen.py COM5         (포트를 직접 지정, 맥은 /dev/cu.usbmodem...)
       python listen.py --delay 40   (답을 40초 늦게 보냄, 노트북이 멈춘 상황 흉내)

하는 일:
  1. 보드가 보낸 녹음(WAV)을 받는다
  2. Whisper 로 받아 적는다
  3. 받아쓴 말을 답(ON, OFF ...)으로 바꿔 보드에 돌려준다 (decide 참고)

과제: decide() 에 세 명령을 추가한다 (보드 VoiceLamp.ino 의 doCommand() 도 함께)
보드가 빠지면 다시 꽂힐 때까지 기다렸다가 자동으로 다시 연결한다.
"""
import io
import sys
import time
import wave

import numpy as np
import serial
from serial.tools import list_ports

MODEL = "small"                    # check_env.py 에서 미리 받아 둔 모델
ON_WORDS = ("켜", "켰")
# Whisper 는 "불 꺼" 를 "불거", "불가", "불과" 로 적는 일이 잦음 (실측)
OFF_WORDS = ("꺼", "껐", "끄", "불거", "불가", "불과", "불까")
# 아래 단어는 화면의 '들은 말' 을 보고 필요하면 더 넣을 것
DIM_WORDS = ("어둡", "어두", "어둑", "어덥")
BLINK_WORDS = ("깜빡", "깜박", "깜빠", "깜바", "깜짝")
THREE_SEC_WORDS = ("3초", "삼초", "세초", "셋초")
XIAO_VIDS = (0x303A, 0x2886)       # Espressif, Seeed
RECEIVE_LIMIT_S = 5.0              # 녹음 한 개를 받는 데 이보다 오래 걸리면 끊긴 것
DELAY_S = 0.0                      # --delay 로 바꿈

ERR_TEXT = {
    "ERR QUIET": "소리가 너무 작음. 보드 가까이에서 다시 말하기",
    "ERR NOMIC": "마이크 값이 변하지 않음. 확장보드가 끼워져 있는지 확인",
    "ERR MEM":   "보드 메모리 부족. PSRAM 설정(OPI PSRAM) 확인",
    "ERR I2S":   "마이크 시작 실패. 보드 설정과 확장보드 확인",
}


def find_port():
    for p in list_ports.comports():
        if p.vid in XIAO_VIDS:
            return p.device
    return None


def open_port(name):
    # DTR, RTS 는 기본값(켜짐) 그대로 둔다.
    # XIAO ESP32S3 는 이 두 신호를 리셋 버튼처럼 쓰기 때문에, 끄면서 열면
    # 보드가 리셋되거나 다운로드 모드에 빠져 멈춘다 (실측).
    return serial.Serial(name, 115200, timeout=1)


def read_exact(port, n, limit_s):
    """n 바이트를 받거나, limit_s 초가 지나면 받은 만큼만 돌려준다."""
    buf = bytearray()
    t0 = time.time()
    while len(buf) < n and time.time() - t0 < limit_s:
        buf += port.read(n - len(buf))
    return bytes(buf)


def highpass(x, r=0.9):
    """y[n] = x[n] - x[n-1] + r*y[n-1]. 50Hz 아래 출렁임을 걸러냄."""
    y = np.empty_like(x)
    px, py = x[0], 0.0
    for i, v in enumerate(x):
        py = v - px + r * py
        px = v
        y[i] = py
    return y


def wav_to_float(data):
    """WAV 바이트 -> Whisper 가 받는 16kHz float32 배열 (크기를 맞춰 줌)."""
    with wave.open(io.BytesIO(data)) as w:
        if w.getframerate() != 16000 or w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError("16kHz, 16비트, 모노가 아님")
        pcm = w.readframes(w.getnframes())
    a = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    a = highpass(highpass(a))      # 낮은 웅웅거림 제거 (보드 loudness() 와 같은 거름)
    a = a[1600:]                   # 처음 0.1초는 버림 (보드와 같은 기준)
    peak = float(np.abs(a).max()) if a.size else 0.0
    if peak > 0:
        a *= 0.9 / peak            # 작게 녹음돼도 일정한 크기로
    return a


def decide(text):
    """받아쓴 말 -> 보드에 보낼 답.

    과제: 아래 세 답을 추가할 것
      "어둡게"        -> "DIM"
      "세 번 깜빡여"  -> "BLINK3"
      "3초 뒤에 꺼"   -> "OFF3S"
    Whisper 가 어떻게 적는지는 화면의 '들은 말' 을 보고 단어를 고를 것
    (예: "세 번" 이 "3번" 으로 적히기도 함)
    """
    t = "".join(ch for ch in text if ch.isalnum())   # 띄어쓰기, 마침표 제거

    # "3초 뒤에 꺼" 에도 "꺼" 가 있으므로 OFF 판정보다 먼저 검사
    if any(w in t for w in THREE_SEC_WORDS) and any(w in t for w in OFF_WORDS):
        return "OFF3S"
    if any(w in t for w in BLINK_WORDS):
        return "BLINK3"
    if any(w in t for w in DIM_WORDS):
        return "DIM"

    on = any(w in t for w in ON_WORDS)
    off = any(w in t for w in OFF_WORDS)
    if on and not off:
        return "ON"
    if off and not on:
        return "OFF"
    return "?"                     # 둘 다 없거나 둘 다 있으면 모름


def load_model():
    from faster_whisper import WhisperModel
    print(f"Whisper {MODEL} 모델을 여는 중...")
    return WhisperModel(MODEL, device="cpu", compute_type="int8")


def transcribe(model, audio):
    segments, _ = model.transcribe(audio, language="ko", beam_size=1,
                                   condition_on_previous_text=False)
    return "".join(s.text for s in segments).strip()


def serve(port, model):
    while True:
        raw = port.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue

        if line.startswith("WAV "):
            try:
                n = int(line.split()[1])
            except (IndexError, ValueError):
                print(f"  이상한 줄 무시: {line}")
                continue
            data = read_exact(port, n, RECEIVE_LIMIT_S)
            if len(data) < n:
                print(f"  전송 끊김 ({len(data)}/{n} 바이트). 답을 보내지 않음")
                continue
            with open("last.wav", "wb") as f:
                f.write(data)
            t0 = time.time()
            try:
                text = transcribe(model, wav_to_float(data))
            except Exception as e:             # 녹음이 깨져 왔을 때 프로그램이 죽지 않게
                print(f"  녹음을 읽지 못함 ({e}). ? 를 보냄")
                text = ""
            cmd = decide(text)
            print(f"  들은 말: \"{text}\"  ->  {cmd}   ({time.time() - t0:.1f}초)")
            if DELAY_S > 0:
                print(f"  (--delay) {DELAY_S:.0f}초 뒤에 답을 보냄")
                time.sleep(DELAY_S)
            port.write((cmd + "\n").encode())
        elif line in ERR_TEXT:
            print(f"  [{line}] {ERR_TEXT[line]}")
        else:
            print(f"보드: {line}")


def parse_args(argv):
    global DELAY_S
    fixed = None
    i = 0
    while i < len(argv):
        if argv[i] == "--delay":
            DELAY_S = float(argv[i + 1])
            i += 2
        else:
            fixed = argv[i]
            i += 1
    return fixed


def main():
    fixed = parse_args(sys.argv[1:])
    model = load_model()
    waiting = False
    while True:
        name = fixed or find_port()
        if not name:
            if not waiting:
                print("XIAO 를 찾는 중... (USB-C 데이터 케이블 확인)")
                waiting = True
            time.sleep(1)
            continue
        port = None
        try:
            port = open_port(name)
            waiting = False
            print(f"{name} 연결됨. BOOT 를 눌렀다 떼고, 주황 LED 가 켜진 3초 동안 말하세요. (끝내기: Ctrl+C)")
            serve(port, model)
        except (serial.SerialException, OSError) as e:
            print(f"연결 끊김: {e}")
            if "busy" in str(e).lower() or "denied" in str(e).lower() or "PermissionError" in repr(e):
                print("  다른 프로그램이 포트를 쓰는 중. Arduino 시리얼 모니터를 닫을 것")
            print("다시 연결을 기다림...")
            time.sleep(2)
        finally:
            if port is not None and port.is_open:
                port.close()                   # 닫지 않으면 윈도우에서 다시 열 때 거부됨


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n끝냄")
