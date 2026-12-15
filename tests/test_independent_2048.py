import random
import tempfile
import unittest
from pathlib import Path
from independent_2048 import NTuple, choose, episode, legal, move, outcomes, transform


class AgentTests(unittest.TestCase):
    def test_merge_once(self):
        board = (1, 1, 1, 1)+(0,)*12
        after, reward = move(board, 0)
        self.assertEqual(after[:4], (2, 2, 0, 0))
        self.assertEqual(reward, 8)
        self.assertEqual(move(board, 2)[0][:4], (0, 0, 2, 2))
        self.assertEqual(move(board, 3)[0], (0,)*12+(1,)*4)
        self.assertEqual(move(board, 1)[0], board)

    def test_spawn_distribution(self):
        board = (0, 0)+(1,)*14
        events = list(outcomes(board))
        self.assertEqual(len(events), 4)
        self.assertAlmostEqual(sum(p for p, _ in events), 1)
        self.assertAlmostEqual(sum(p for p, b in events if 2 in b), .1)

    def test_optimistic_td_and_symmetry(self):
        model = NTuple(initial=5)
        board = (1, 2, 0, 3)*4
        self.assertEqual(len(list(model.features(board))), 64)
        self.assertEqual(model.value(board), 320)
        self.assertEqual(model.update(board, 120, .1), -200)
        self.assertAlmostEqual(model.value(board), 300)
        rotated = [0]*16
        for i, v in enumerate(board):
            rotated[transform(i, 1, True)] = v
        self.assertAlmostEqual(model.value(tuple(rotated)), 300)
        self.assertEqual({key[0] for key in model.features((14,)+(0,)*15)}, {1})

    def test_expectimax(self):
        class Zero:
            def value(self, board):
                return 0
        board = (1, 1, 0, 0)+(0,)*12
        result = choose(board, Zero(), 2)
        # Independently enumerate the second action after every possible spawn.
        scores = [r+sum(p*max((r2 for _, _, r2 in legal(b)), default=0)
                        for p, b in outcomes(x)) for _, x, r in legal(board)]
        self.assertAlmostEqual(result[3], max(scores))
        terminal = (1, 2, 1, 2, 2, 1, 2, 1)*2
        self.assertIsNone(choose(terminal, Zero(), 2))

    def test_training_save_and_read_only_eval(self):
        model = NTuple(initial=5)
        score, tile, moves = episode(model, random.Random(7), .1)
        self.assertGreater(score, 0)
        self.assertGreater(moves, 0)
        self.assertTrue(model.weights)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'test.w'
            model.save(path)
            loaded = NTuple.load(path)
            self.assertEqual(loaded.weights, model.weights)
            episode(loaded, random.Random(8), None)
            self.assertEqual(loaded.weights, model.weights)


if __name__ == '__main__':
    unittest.main()
