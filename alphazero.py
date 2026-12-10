import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from tqdm.auto import tqdm

from alpha_mcts import AlphaMCTS
from config import DEFAULT_GAME, create_game, get_game_config
from game_runner import human_player, play_game


def load_latest_checkpoint(model, game, saves_dir="saves"):
    prefix = f"model_{game.__repr__()}_"
    model_files = [
        path for path in Path(saves_dir).glob(f"{prefix}*.pt")
        if path.stem.removeprefix(prefix).isdigit()
    ]

    # Sort by the iteration number in model_<game>_<number>.pt.
    for path in sorted(
        model_files,
        key=lambda item: int(item.stem.removeprefix(prefix)),
        reverse=True,
    ):
        try:
            model.load_state_dict(torch.load(path, map_location=model.device))
            return path
        except Exception as error:
            print(f"Could not load {path}: {error}")
    return None


class AlphaZero:

    def __init__(self, model, optimizer, game, args):
        self.model = model
        self.optimizer = optimizer
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    state[key] = value.to(self.model.device)
        self.game = game
        self.args = args
        self.mcts = AlphaMCTS(game, args, self.model)

    def selfPlay(self):
        memory = []
        player = 1
        state = self.game.get_initial_state()

        while True:
            neutral_state = self.game.change_perspective(state, player)
            action_probs = self.mcts.search(neutral_state)
            memory.append((neutral_state, action_probs, player))
            temperature_action_probs = action_probs ** (1 / self.args["temperature"])
            # Temperature reshapes the distribution, so normalize it again.
            temperature_action_probs /= temperature_action_probs.sum()
            action = np.random.choice(self.game.action_size, p=temperature_action_probs)

            state = self.game.get_next_state(state, action, player)
            value, is_terminated = self.game.get_value_and_terminated(state, action)

            if is_terminated:
                returnMemory = []
                for hist_neutral_state, hist_action_probs, hist_player in memory:
                    hist_outcome = value if hist_player == player else self.game.get_opponent_value(value)
                    returnMemory.append((
                        self.game.get_encoded_state(hist_neutral_state),
                        hist_action_probs,
                        hist_outcome
                    ))
                return returnMemory

            player = self.game.get_opponent(player)

    def train(self, memory):
        random.shuffle(memory)
        batch_starts = range(0, len(memory), self.args["batch_size"])
        for batchIdx in tqdm(batch_starts, desc="Batches", leave=False):
            sample = memory[batchIdx:batchIdx + self.args["batch_size"]]
            state, policy_targets, value_targets = zip(*sample)
            state = torch.as_tensor(np.asarray(state), dtype=torch.float32, device=self.model.device)
            policy_targets = torch.as_tensor(
                np.asarray(policy_targets), dtype=torch.float32, device=self.model.device
            )
            # turn single numbers of value into [value]
            value_targets = torch.as_tensor(
                np.asarray(value_targets), dtype=torch.float32, device=self.model.device
            ).reshape(-1, 1)

            out_policy, out_value = self.model(state)
            policy_loss = F.cross_entropy(out_policy, policy_targets)
            value_loss = F.mse_loss(out_value, value_targets)
            loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def learn(self):
        os.makedirs("saves", exist_ok=True)
        for iteration in tqdm(range(self.args["num_iterations"]), desc="Iterations"):
            memory = []

            self.model.eval()
            for start in tqdm(
                range(0, self.args["num_selfPlay_iterations"], self.args["num_parallel_games"]),
                desc="Self-play",
                leave=False,
            ):
                parallel_games = min(
                    self.args["num_parallel_games"],
                    self.args["num_selfPlay_iterations"] - start,
                )
                memory += self.selfPlayParallel(parallel_games)

            self.model.train()
            for epoch in tqdm(range(self.args["num_epochs"]), desc="Training", leave=False):
                self.train(memory)

            torch.save(self.model.state_dict(), f"saves/model_{self.game.__repr__()}_{iteration}.pt")
            torch.save(self.optimizer.state_dict(), f"saves/optimizer_{self.game.__repr__()}_{iteration}.pt")

    def selfPlayParallel(self, num_parallel_games=None):
        return_memory = []
        player = 1
        if num_parallel_games is None:
            num_parallel_games = self.args["num_parallel_games"]
        spGames = [SPG(self.game) for _ in range(num_parallel_games)]

        while len(spGames) > 0:
            states = np.stack([spg.state for spg in spGames])
            neutral_states = self.game.change_perspective(states, player)

            self.mcts.searchParallel(neutral_states, spGames)

            for i in range(len(spGames))[::-1]:
                spg = spGames[i]
                action_probs = np.zeros(self.game.action_size)
                for child in spg.root.children:
                    action_probs[child.action_taken] = child.visit_count
                action_probs /= np.sum(action_probs)

                spg.memory.append((spg.root.state, action_probs, player))

                temperature_action_probs = action_probs ** (1 / self.args["temperature"])
                # Temperature reshapes the distribution, so normalize it again.
                temperature_action_probs /= temperature_action_probs.sum()
                action = np.random.choice(self.game.action_size, p=temperature_action_probs)

                spg.state = self.game.get_next_state(spg.state, action, player)
                value, is_terminated = self.game.get_value_and_terminated(spg.state, action)

                if is_terminated:
                    for hist_neutral_state, hist_action_probs, hist_player in spg.memory:
                        hist_outcome = value if hist_player == player else self.game.get_opponent_value(value)
                        return_memory.append((
                            self.game.get_encoded_state(hist_neutral_state),
                            hist_action_probs,
                            hist_outcome
                        ))
                    del spGames[i]

            player = self.game.get_opponent(player)

        return return_memory


class SPG:

    def __init__(self, game):
        self.state = game.get_initial_state()
        self.memory = []
        self.root = None
        self.node = None


if __name__ == '__main__':
    from model import ResNet

    game = create_game(DEFAULT_GAME)
    config = get_game_config(game)
    model = ResNet(game, **config["model"])
    print(f"Model device: {model.device}")
    optimizer = torch.optim.Adam(model.parameters(), **config["optimizer"])

    alphazero = AlphaZero(model, optimizer, game, config["args"])
    checkpoint = load_latest_checkpoint(alphazero.model, alphazero.game)
    if checkpoint is None:
        print("No readable model checkpoint found. Starting training.")
        alphazero.learn()
    else:
        print(f"Loaded {checkpoint}. You are player 1 (X).")
        alphazero.model.eval()

        def model_player(game, state, player):
            neutral_state = game.change_perspective(state, player)
            return int(np.argmax(alphazero.mcts.search(neutral_state)))

        play_game(
            game,
            {1: human_player, -1: model_player},
            {1: "You", -1: "The model"},
        )

