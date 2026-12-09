from abc import ABC, abstractmethod

import numpy as np


class Game(ABC):
    """Common interface and shared behavior for two-player board games.

    Concrete games expose ``row_count``, ``column_count``, and ``action_size``
    attributes in addition to implementing the abstract methods below.
    States and actions are represented in the format expected by that game.
    """

    @abstractmethod
    def __repr__(self) -> str:
        """Return the stable game name used by configuration and model files."""

    @abstractmethod
    def get_initial_state(self):
        """Return a new initial state."""

    @abstractmethod
    def get_next_state(self, state, action: int, player: int):
        """Apply an action for ``player`` and return the resulting state."""

    @abstractmethod
    def get_valid_moves(self, state):
        """Return a mask indicating which actions are legal in ``state``."""

    @abstractmethod
    def check_win(self, state, action):
        """Return whether the last action won the game."""

    @abstractmethod
    def get_encoded_state(self, state):
        """Encode a game state for the neural network."""

    def get_value_and_terminated(self, state, action):
        if self.check_win(state, action):
            return 1, True
        if np.sum(self.get_valid_moves(state)) == 0:
            return 0, True
        return 0, False

    def get_opponent(self, player):
        return -player

    def get_opponent_value(self, value):
        return -value

    def change_perspective(self, state, player=-1):
        return state * player


class TicTacToe(Game):

    def __init__(self):
        self.row_count = 3
        self.column_count = 3
        self.action_size = self.row_count * self.column_count

    def __repr__(self):
        return "tictactoe"

    def get_initial_state(self):
        return np.zeros([self.row_count, self.column_count])

    def get_next_state(self, state, action: int, player: int):
        row = action // self.column_count
        column = action % self.row_count
        state[row, column] = player
        return state

    def get_valid_moves(self, state):
        return (state.reshape(-1) == 0).astype(np.uint8)

    def check_win(self, state, action):
        # deal with root node
        if action is None:
            return False

        row = action // self.column_count
        column = action % self.row_count
        player = state[row, column]

        return (
            np.sum(state[row, :]) == player * self.column_count
            or np.sum(state[:, column]) == player * self.row_count
            or np.sum(np.diag(state)) == player * self.row_count
            or np.sum(np.diag(np.flip(state, axis=0))) == player * self.row_count
        )

    def get_encoded_state(self, state):
        encoded_state = np.stack(
            (state == -1, state == 0, state == 1)
        ).astype(np.float32)
        return encoded_state


class ConnectFour(Game):

    def __init__(self):
        self.row_count = 6
        self.column_count = 7
        self.action_size = self.column_count
        self.in_a_row = 4

    def __repr__(self):
        return "connectfour"

    def get_initial_state(self):
        return np.zeros([self.row_count, self.column_count])

    def get_next_state(self, state, action: int, player: int):
        row = np.max(np.where(state[:, action] == 0))
        state[row, action] = player
        return state

    def get_valid_moves(self, state):
        return (state[0] == 0).astype(np.uint8)

    def check_win(self, state, action):
        # deal with root node
        if action == None:
            return False

        row = np.min(np.where(state[:, action] != 0))
        column = action
        player = state[row][column]

        def count(offset_row, offset_column):
            for i in range(1, self.in_a_row):
                r = row + offset_row * i
                c = action + offset_column * i
                if (
                        r < 0
                        or r >= self.row_count
                        or c < 0
                        or c >= self.column_count
                        or state[r][c] != player
                ):
                    return i - 1
            return self.in_a_row - 1

        return (
                count(1, 0) >= self.in_a_row - 1  # vertical
                or (count(0, 1) + count(0, -1)) >= self.in_a_row - 1  # horizontal
                or (count(1, 1) + count(-1, -1)) >= self.in_a_row - 1  # top left diagonal
                or (count(1, -1) + count(-1, 1)) >= self.in_a_row - 1  # top right diagonal
        )

    def get_encoded_state(self, state):
        encoded_state = np.stack(
            (state == -1, state == 0, state == 1)
        ).astype(np.float32)
        return encoded_state


if __name__ == '__main__':
    from game_runner import human_player, play_game

    # game = TicTacToe()
    game = ConnectFour()
    play_game(game, {1: human_player, -1: human_player})
