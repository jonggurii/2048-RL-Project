# 2048 RL 프로젝트 — 학습 실험 기록

목표: 공개 사전 학습 가중치를 사용하지 않고 2048 게임 최고 480,000점 달성.

## 기반 및 환경
- 오픈소스 TDL2048 (https://github.com/moporgic/TDL2048), revision a99f620. 원본 LICENSE.md 및 저작권 유지.
- 기존 엔진을 활용하고 가중치를 자체 학습했다. 엔진 자체를 처음부터 구현했다고 주장하지 않는다.
- Ryzen 7 5700X3D (8 cores / 16 threads), WSL Ubuntu, GCC 13.3.0, Python 3.12.3.
- 8x6 N-tuple afterstate value network, 2 stages (0, 16384), optimistic initialization 5000, OTD alpha 0.1. 1-ply training; Expectimax evaluation.

## V1 — OTD
초기 10,000게임(1 worker) + 추가 1,000,000게임(8 workers). 자체 학습 파일: research_8x6patt_2stage.w; 보존용: model_1010k_backup.w.
학습 중 확인된 최고 373,440 (최대 타일 16384). 이는 독립 평가 성적이 아니다.

최종 중간평가 20게임(3p, seed eval2027): 평균 156,831, 최고 175,364, 8192 도달 20/20.

### 고정 모델 100게임 평가 (seed eval2028)
| Depth | Mean | Max | >=2048 | >=8192 | >=16384 | Time (engine summary) |
|---|---:|---:|---:|---:|---:|---:|
| 1p | 131660 | 253608 | 99% | 77% | 1% | 0.370 s |
| 2p | 147163 | 176476 | 100% | 90% | 0% | 11.710 s |
| 3p | 152361 | 312420 | 100% | 93% | 1% | 146.130 s |

3p 최고 기록은 목표의 65.09%. 16384 도달률이 낮아 후반부 학습 개선이 필요하다. 20게임 평가와 100게임 평가는 표본 및 seed가 다르다.

## V2 — TC 실험
V1 백업을 입력으로 -a 1.0, -t 100, -p 8, seed 9e4129bf로 100,000게임 추가 학습. 출력 예정 파일 model_v2_tc.w.
제공된 로그에서 8 workers 모두 마지막 학습 구간에 도달했으며 학습 중 최고 386,968 (16384 tile). 마지막 구간별 평균은 약 150,889~155,594. 가중치 저장 성공 및 독립 평가 결과는 제공된 로그만으로 확인되지 않았다. 누적 1,110,000게임은 저장이 성공했을 때 기준이다. V2의 독립 평가가 완료되기 전에는 V1보다 일반화 성능이 좋아졌다고 결론 내리지 않는다.

## 재현
저장소 루트에서 make 실행 후 scripts/reproduce_rl.sh 사용. 기존 실험 명령을 재구성한 스크립트이며 로컬에서 실행 검증되지 않았다. 원래 로컬 train.py는 별도로 커밋해야 한다.
- bash scripts/reproduce_rl.sh init : 처음부터 10,000게임 (기존 모델이 있으면 중단)
- bash scripts/reproduce_rl.sh otd : 기존 V1에 100,000게임 추가 (10회 실행하면 1,000,000게임)
- bash scripts/reproduce_rl.sh benchmark : V1 1p/2p/3p 각 100게임
- bash scripts/reproduce_rl.sh tc : V1 백업 기반 TC 100,000게임
- bash scripts/reproduce_rl.sh eval-tc : V2 100게임 3p 평가

가중치(.w)와 실행 바이너리는 Git에 커밋하지 않는다. 별도 공유 저장소에 보관한다. raw 자료는 대화에 제공된 로그 발췌이며 전체 로컬 로그는 별도 보존해야 한다.
