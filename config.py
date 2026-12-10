from copy import deepcopy

from game import ConnectFour, TicTacToe


DEFAULT_GAME = "tictactoe"

GAME_FACTORIES = {
    "tictactoe": TicTacToe,
    "connectfour": ConnectFour,
}

GAME_CONFIGS = {
    "tictactoe": {
        "model": {
            "num_resBlocks": 4,
            "num_hidden": 64,
        },
        "optimizer": {
            "lr": 0.001,
            "weight_decay": 0.0001,
        },
        "args": {
            "C": 2,
            "num_searches": 60,
            "num_iterations": 3,
            "num_parallel_games": 30,
            "num_selfPlay_iterations": 500,
            "num_epochs": 4,
            "batch_size": 64,
            "temperature": 1.25,
            "dirichlet_epsilon": 0.25,
            "dirichlet_alpha": 0.3,
        },
    },
    "connectfour": {
        "model": {
            "num_resBlocks": 9,
            "num_hidden": 128,
        },
        "optimizer": {
            "lr": 0.001,
            "weight_decay": 0.0001,
        },
        "args": {
            "C": 2,
            "num_searches": 600,
            "num_iterations": 8,
            "num_parallel_games": 100,
            "num_selfPlay_iterations": 500,
            "num_epochs": 4,
            "batch_size": 128,
            "temperature": 1.25,
            "dirichlet_epsilon": 0.25,
            "dirichlet_alpha": 0.3,
        },
    },
}


def create_game(game_name):
    try:
        game_factory = GAME_FACTORIES[game_name]
    except KeyError as error:
        choices = ", ".join(GAME_FACTORIES)
        raise ValueError(f"Unknown game {game_name!r}. Choose from: {choices}") from error
    return game_factory()


def get_game_config(game):
    game_name = game.__repr__()
    try:
        return deepcopy(GAME_CONFIGS[game_name])
    except KeyError as error:
        raise ValueError(f"No configuration found for game {game_name!r}.") from error
