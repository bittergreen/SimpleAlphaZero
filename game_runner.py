import numpy as np


def human_player(game, state, player):
    valid_moves = game.get_valid_moves(state)
    print(f"Available actions: {np.flatnonzero(valid_moves).tolist()}")

    while True:
        try:
            action = int(input(f"Player {player}, choose an action: "))
        except ValueError:
            print("Enter an action number.")
            continue

        if 0 <= action < game.action_size and valid_moves[action]:
            return action
        print("That move is not available.")


def play_game(game, players, player_names=None):
    names = player_names or {1: "Player 1", -1: "Player -1"}
    state = game.get_initial_state()
    player = 1

    while True:
        print(state)
        action = players[player](game, state.copy(), player)
        valid_moves = game.get_valid_moves(state)
        if not 0 <= action < game.action_size or not valid_moves[action]:
            raise ValueError(f"Player {player} selected an invalid action: {action}")

        state = game.get_next_state(state, action, player)
        value, is_terminated = game.get_value_and_terminated(state, action)
        if is_terminated:
            print(state)
            if value:
                print(f"{names[player]} wins.")
                return player
            print("Draw.")
            return None

        player = game.get_opponent(player)
