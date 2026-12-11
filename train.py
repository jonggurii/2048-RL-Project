
import subprocess
import time
import os
from pathlib import Path

# ==============================
# 학습 설정
# ==============================
THREADS = 8
CHUNK_K = 100
CHUNKS = 10

ALPHA = 0.1
TRAIN_TC = False

EVAL_GAMES = 20
DEPTH = 3
# ==============================
# 파일 경로
# ==============================
BASE = Path(__file__).resolve().parent

ENGINE = BASE / "2048"
MODEL = BASE / "research_8x6patt_2stage.w"
TEMP = BASE / "research_next.w"
LOGS = BASE / "logs"

LOGS.mkdir(exist_ok=True)

assert ENGINE.exists(), "2048 엔진 컴파일 필요"


def run(args):
    args = list(map(str, args))
    print(" ".join(args), flush=True)
    subprocess.run(args, cwd=BASE, check=True)


for i in range(CHUNKS):

    start = time.time()
    exists = MODEL.exists()

    if TRAIN_TC and not exists:
        raise RuntimeError("OTD 학습 먼저 진행하세요.")

    workers = THREADS if exists else 1

    TEMP.unlink(missing_ok=True)

    print(f"\n===== 학습 {i+1}/{CHUNKS} =====")
    print(f"CPU 스레드: {workers}")
    print(f"기존 모델 존재: {exists}")

    args = [
        ENGINE,
        "-n", "8x6patt@2" if exists else "8x6patt@2=5000",
        "-@", "0,16384",
        "-t", CHUNK_K,
        "-a", 1.0 if TRAIN_TC else ALPHA,
        "-p", workers,
        "-s", str(time.time_ns()),
        "-o", TEMP
    ]

    if exists:
        args += ["-i", MODEL]

    run(args)

    if not TEMP.exists():
        raise RuntimeError("학습 파일 저장 실패")

    if TEMP.stat().st_size < 1_000_000_000:
        raise RuntimeError("가중치 파일 크기 이상")

    os.replace(TEMP, MODEL)

    elapsed = time.time() - start

    print(f"학습 시간: {elapsed / 60:.2f}분")
    print(f"추가 학습: {CHUNK_K * 1000:,}게임")
    print(f"모델 저장 완료: {MODEL}")

    # 학습 결과 평가
    print("\n===== 성능 평가 =====")

    run([
        ENGINE,
        "-n", "8x6patt@2",
        "-@", "0,16384",
        "-i", MODEL,
        "-e", f"{EVAL_GAMES}x1",
        "-d", f"{DEPTH}p",
        "-h", "32768",
        "-c", "256M",
        "-p", "1",
        "-s", "eval2027",
        "-o", LOGS / f"eval_{time.time_ns()}.x"
    ])

print("\n전체 학습 완료!")
