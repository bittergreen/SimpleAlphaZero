import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from tqdm.auto import tqdm

from alpha_mcts import AlphaMCTS


def load_latest_checkpoint(model, device, saves_dir="saves"):
    model_files = [
        path for path in Path(saves_dir).glob("model_*.pt")
        if path.stem[6:].isdigit()
    ]

    # Sort by the iteration number in model_<number>.pt.
    for path in sorted(model_files, key=lambda item: int(item.stem[6:]), reverse=True):
        try:
            model.load_state_dict(torch.load(path, map_location=device))
            return path
        except Exception as error:
            print(f"Could not load {path}: {error}")
    return None


def play_game(alphazero, game):
    state = game.get_initial_state()
    player = 1
    alphazero.model.eval()

    while True:
        print(state)
        valid_moves = game.get_valid_moves(state)

        if player == 1:
            print(f"Available actions: {np.flatnonzero(valid_moves).tolist()}")
            try:
                action = int(input("Your move (0-8): "))
            except ValueError:
                print("Enter an action number.")
                continue
            if action < 0 or action >= game.action_size or not valid_moves[action]:
                print("That move is not available.")
                continue
        else:
            # Present the board from the model's point of view before searching.
            neutral_state = game.change_perspective(state, player)
            action = int(np.argmax(alphazero.mcts.search(neutral_state)))
            print(f"Model chooses action {action}.")

        state = game.get_next_state(state, action, player)
        value, is_terminated = game.get_value_and_terminated(state, action)
        if is_terminated:
            print(state)
            print(("You win!" if player == 1 else "The model wins.") if value else "Draw.")
            return
        player = game.get_opponent(player)


class AlphaZero:

    def __init__(self, model, optimizer, game, args):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.model = model.to(self.device)
        self.optimizer = optimizer
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    state[key] = value.to(self.device)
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

            state = self.game.get_next_state(neutral_state, action, player)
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
            state = torch.as_tensor(np.asarray(state), dtype=torch.float32, device=self.device)
            policy_targets = torch.as_tensor(
                np.asarray(policy_targets), dtype=torch.float32, device=self.device
            )
            # turn single numbers of value into [value]
            value_targets = torch.as_tensor(
                np.asarray(value_targets), dtype=torch.float32, device=self.device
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
            for _ in tqdm(
                range(self.args["num_selfPlay_iterations"]),
                desc="Self-play",
                leave=False,
            ):
                memory += self.selfPlay()

            self.model.train()
            for epoch in tqdm(range(self.args["num_epochs"]), desc="Training", leave=False):
                self.train(memory)

            torch.save(self.model.state_dict(), f"saves/model_{iteration}.pt")
            torch.save(self.optimizer.state_dict(), f"saves/optimizer_{iteration}.pt")


if __name__ == '__main__':
    from game import TicTacToe
    from model import ResNet

    tictactoe = TicTacToe()
    model = ResNet(tictactoe, 4, 64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

    args = {
        "C": 2,
        "num_searches": 60,
        "num_iterations": 3,
        "num_selfPlay_iterations": 500,
        "num_epochs": 4,
        "batch_size": 64,
        "temperature": 1.25,
        "dirichlet_epsilon": 0.25,
        "dirichlet_alpha": 0.3,
    }

    alphazero = AlphaZero(model, optimizer, tictactoe, args)
    checkpoint = load_latest_checkpoint(alphazero.model, alphazero.device)
    if checkpoint is None:
        print("No readable model checkpoint found. Starting training.")
        alphazero.learn()
    else:
        print(f"Loaded {checkpoint}. You are player 1 (X).")
        play_game(alphazero, tictactoe)

