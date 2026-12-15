"""Independent 2048 agent: N-tuple, optimistic afterstate TD(0), Expectimax."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile

# Board cells store exponents: 0 is empty, 1 is tile 2, etc.
PATTERNS = tuple(tuple(int(c, 16) for c in p) for p in (
    '012456', '456789', '012345', '234569',
    '01259a', '345678', '134567', '01489a'))
DIRECTIONS = ('left', 'up', 'right', 'down')
LINES = (
    tuple(tuple(4*r+c for c in range(4)) for r in range(4)),
    tuple(tuple(4*r+c for r in range(4)) for c in range(4)),
    tuple(tuple(4*r+c for c in reversed(range(4))) for r in range(4)),
    tuple(tuple(4*r+c for r in reversed(range(4))) for c in range(4)),
)


def transform(i, rotation, reflected):
    r, c = divmod(i, 4)
    if reflected:
        c = 3-c
    for _ in range(rotation):
        r, c = c, 3-r
    return 4*r+c


SYMMETRIES = tuple(tuple(tuple(transform(i, r, f) for i in p)
                         for f in (False, True) for r in range(4))
                   for p in PATTERNS)


@lru_cache(maxsize=32768)
def move(board, direction):
    """Return (afterstate, merge reward); unchanged board is illegal."""
    out, reward = list(board), 0
    for line in LINES[direction]:
        tiles = [board[i] for i in line if board[i]]
        merged, k = [], 0
        while k < len(tiles):
            v = tiles[k]
            if k+1 < len(tiles) and tiles[k+1] == v:
                v += 1
                reward += 1 << v
                k += 1
            merged.append(v)
            k += 1
        for i, v in zip(line, merged+[0]*(4-len(merged))):
            out[i] = v
    return tuple(out), reward


def legal(board):
    for a in range(4):
        after, reward = move(board, a)
        if after != board:
            yield a, after, reward


def spawn(board, rng):
    empty = [i for i, v in enumerate(board) if not v]
    if not empty:
        return board
    out = list(board)
    out[rng.choice(empty)] = 1 if rng.random() < .9 else 2
    return tuple(out)


def outcomes(board):
    empty = [i for i, v in enumerate(board) if not v]
    if not empty:
        yield 1.0, board
    for i in empty:
        for v, p in ((1, .9), (2, .1)):
            yield p/len(empty), board[:i]+(v,)+board[i+1:]


class NTuple:
    """Eight sparse six-cell tables per stage, shared over D4 symmetries."""
    def __init__(self, initial=5000.0, threshold=16384):
        if not math.isfinite(initial) or initial < 0:
            raise ValueError('initial must be finite and nonnegative')
        if threshold < 0:
            raise ValueError('threshold must be nonnegative')
        self.initial, self.threshold = initial, threshold
        self.weights = {}

    def features(self, board):
        stage = int(self.threshold > 0 and (1 << max(board)) >= self.threshold)
        return ((stage, i, *(board[j] for j in p))
                for i, group in enumerate(SYMMETRIES) for p in group)

    def value(self, board):
        return sum(self.weights.get(k, self.initial) for k in self.features(board))

    def update(self, board, target, alpha):
        """Normalized semi-gradient TD update, accounting for repeated keys."""
        counts = Counter(self.features(board))
        prediction = sum(n*self.weights.get(k, self.initial) for k, n in counts.items())
        delta = target-prediction
        scale = alpha*delta/sum(n*n for n in counts.values())
        for k, n in counts.items():
            self.weights[k] = self.weights.get(k, self.initial)+scale*n
        return delta

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.', suffix='.partial')
        os.close(fd)
        try:
            with gzip.open(tmp, 'wt', encoding='utf-8') as f:
                json.dump({'format': 'independent-ntuple-v1', 'initial': self.initial,
                           'threshold': self.threshold, 'weights': list(self.weights.items())}, f)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    @classmethod
    def load(cls, path):
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            data = json.load(f)
        if data['format'] != 'independent-ntuple-v1':
            raise ValueError('incompatible checkpoint')
        model = cls(data['initial'], data['threshold'])
        model.weights = {tuple(k): v for k, v in data['weights']}
        return model


def choose(board, model, depth=1):
    """Expectimax depth counts player moves; depth 1 is greedy afterstate TD."""
    if depth < 1:
        raise ValueError('depth must be positive')

    @lru_cache(maxsize=65536)
    def chance(after, remaining):
        if not remaining:
            return model.value(after)
        return sum(p*maximum(b, remaining) for p, b in outcomes(after))

    @lru_cache(maxsize=65536)
    def maximum(b, remaining):
        return max((r+chance(x, remaining-1) for _, x, r in legal(b)), default=0.0)

    best = None
    for a, x, r in legal(board):
        q = r+chance(x, depth-1)
        if best is None or q > best[3]:
            best = (a, x, r, q)
    # Caches must not survive a weight update.
    chance.cache_clear()
    maximum.cache_clear()
    return best


def episode(model, rng, alpha=None, depth=1):
    board = spawn(spawn((0,)*16, rng), rng)
    previous, score, moves = None, 0, 0
    while True:
        action = choose(board, model, depth)
        if action is None:
            if alpha is not None and previous is not None:
                model.update(previous, 0.0, alpha)
            return score, 1 << max(board), moves
        _, after, reward, _ = action
        if alpha is not None and previous is not None:
            # TD(0), gamma=1: reward of the NEXT action plus its afterstate value.
            model.update(previous, reward+model.value(after), alpha)
        previous = after
        score += reward
        moves += 1
        board = spawn(after, rng)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('train', 'eval'))
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--alpha', type=float, default=.1)
    p.add_argument('--initial', type=float, default=5000)
    p.add_argument('--threshold', type=int, default=16384, help='0 disables second stage')
    p.add_argument('--depth', type=int, choices=(1, 2, 3), default=1)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.games < 1 or not 0 < args.alpha <= 1:
        p.error('games must be positive and alpha in (0, 1]')
    training = args.mode == 'train'
    if training and args.depth != 1:
        p.error('training uses greedy 1-ply TD(0)')
    if training and not args.resume and args.model.exists():
        p.error('model exists; use --resume or another path')
    model = NTuple(args.initial, args.threshold) if training and not args.resume else NTuple.load(args.model)
    rng = random.Random(args.seed)
    scores, tiles, moves = [], [], 0
    for i in range(args.games):
        score, tile, steps = episode(model, rng, args.alpha if training else None, args.depth)
        scores.append(score)
        tiles.append(tile)
        moves += steps
        if training and (i+1) % 100 == 0:
            model.save(args.model)
            print(f'checkpoint {i+1}/{args.games}', flush=True)
    if training:
        model.save(args.model)
    print(json.dumps({'mode': args.mode, 'games': args.games, 'seed': args.seed,
                      'depth': args.depth, 'mean': statistics.mean(scores), 'max': max(scores),
                      'median': statistics.median(scores), 'sd': statistics.pstdev(scores),
                      'moves': moves, 'max_tile': max(tiles), 'visited_weights': len(model.weights),
                      'reach_pct': {t: 100*sum(v >= t for v in tiles)/len(tiles)
                                    for t in (512, 1024, 2048, 4096, 8192, 16384, 32768)}}))


if __name__ == '__main__':
    main()
