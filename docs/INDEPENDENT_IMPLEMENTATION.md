# Independent Python implementation / 독립 구현

This AI-assisted implementation was added after the original V1/V2 experiments. It implements the game, N-tuple value estimation, optimistic afterstate TD(0), and Expectimax in Python using only the standard library. It does not import, compile, or invoke the TDL2048 C++ engine.

기존 V1/V2의 성능은 TDL2048 기반 자체 학습 가중치로 얻은 결과이다. 이 새 코드의 실험 결과로 소급해 주장하면 안 된다. 기존 엔진과 라이선스 및 실험 파일은 보존한다.

## Code map / 구현 위치

| Component | Function | Implementation |
| --- | --- | --- |
| Game and reward | move, spawn, legal, outcomes | exponent encoding, merge-once rules, original merge reward, random tiles |
| N-tuple | NTuple.features, NTuple.value | eight six-cell base patterns, eight D4 transforms, sparse shared weights, 64 terms per board |
| OTD | NTuple.update, episode | optimistic unseen weights, normalized semi-gradient afterstate TD(0), gamma=1, terminal target zero |
| Expectimax | choose | MAX over legal actions and expectation over every empty position, tile 2 with 90% / tile 4 with 10% |
| Checkpoint and evaluation | NTuple.save/load, main | separate checkpoint format, read-only evaluation, score mean/max/median/population SD, tile achievement rates |

The pattern coordinates follow the previously used TDL2048 8x6 pattern configuration (https://github.com/moporgic/TDL2048). The implementation logic is newly written, not a claim that the algorithms or pattern design were invented by the team. See also https://arxiv.org/abs/2111.11090 (Optimistic TD Learning for 2048).

The second stage uses the maximum tile threshold of 16384. This is an independent implementation, not bit-for-bit replication of the optimized engine. The initialization argument denotes the default value of an individual table entry: 5000 gives an untouched board value of 64 x 5000 = 320000. Repeated feature keys are counted in the normalized update so the current board value changes by alpha times the TD error.

## Run / 실행

Python 3.10+; no external packages required. Run from the repository root:

```bash
python3 -m unittest discover -s tests -v
python3 independent_2048.py train --model independent_v1.w --games 100 --seed 42
python3 independent_2048.py eval --model independent_v1.w --games 10 --depth 1 --seed 43
python3 independent_2048.py eval --model independent_v1.w --games 10 --depth 2 --seed 43
python3 independent_2048.py train --model independent_v1.w --games 100 --resume --seed 44
```

Training checkpoints are saved every 100 games and at completion; evaluation does not update weights. Use distinct seeds for additional training. The RNG state is not saved, so resume is not an exact continuation of the previous random stream. Depth 3 is available but may be very slow.

**Do not load an old TDL2048 .w file into this program.** The new .w file is gzip-compressed JSON with its own format. The same extension is used only so the existing Git ignore rule excludes large weights. Keep independent_v1.w separate from research_8x6patt_2stage.w and model_v2_tc.w. Existing models are unchanged.

## Verification / 검증

Local Python 3.13.5, five unit tests passed: merge rules, spawn distribution, optimistic TD and symmetry, Expectimax and terminal handling, training/checkpoint/read-only evaluation.

Small smoke test (not a performance benchmark):

```bash
python3 independent_2048.py train --model independent_smoke.w --games 3 --initial 5 --seed 7
python3 independent_2048.py eval --model independent_smoke.w --games 1 --depth 2 --seed 8
```

Training: 3 games, mean 2721.33, max 4028, max tile 256, 20,402 visited weights.
Evaluation: 1 game, score 15092, max tile 1024, visited weights unchanged.

These numbers only verify execution. The smoke-test initialization of 5 is different from the default 5000. The independent agent has not been trained for 1.01 million games or benchmarked against the old model. It is single-threaded and uses sparse Python dictionaries, whose memory overhead and speed can be unfavorable at large scale. TC, risk-aware search and the original C++ bitboard optimization are not included.
