import math
import numpy as np


class Node:

    def __init__(self, game, args, state, parent=None, action_taken=None):
        self.game = game
        self.args = args
        self.state = state
        self.parent = parent
        self.action_taken = action_taken

        self.children = []
        self.expandable_moves = game.get_valid_moves(state)

        self.visit_count = 0
        self.value_sum = 0

    def is_fully_expanded(self):
        return np.sum(self.expandable_moves) == 0 and len(self.children) > 0

    def select(self):
        best_ucb = -np.inf
        selected_node = None
        for child in self.children:
            ucb = self.get_ucb(child)
            if ucb > best_ucb:
                selected_node = child
                best_ucb = ucb
        return selected_node

    def get_ucb(self, child):
        q_value = 1 - ((child.value_sum / child.visit_count) + 1) / 2
        return q_value + self.args["C"] * math.sqrt(math.log(self.visit_count) / child.visit_count)

    def expand(self):
        chosen_action = np.random.choice(np.where(self.expandable_moves == 1)[0])
        self.expandable_moves[chosen_action] = 0
        child_state = self.state.copy()
        child_state = self.game.get_next_state(child_state, chosen_action, 1)
        child_state = self.game.change_perspective(child_state)

        expanded_node = Node(self.game, self.args, child_state, parent=self, action_taken=chosen_action)
        self.children.append(expanded_node)

        return expanded_node

    def simulate(self):
        value, is_terminated = self.game.get_value_and_terminated(self.state, self.action_taken)
        value = self.game.get_opponent_value(value)
        if is_terminated:
            return value

        rollout_state = self.state.copy()
        rollout_player = 1
        while True:
            valid_moves = self.game.get_valid_moves(rollout_state)
            action = np.random.choice(np.where(valid_moves == 1)[0])
            rollout_state = self.game.get_next_state(rollout_state, action, rollout_player)
            value, is_terminated = self.game.get_value_and_terminated(rollout_state, action)
            if is_terminated:
                if rollout_player == -1:
                    value = self.game.get_opponent_value(value)
                return value
            rollout_player = self.game.get_opponent(rollout_player)

    def backpropagate(self, value):
        self.value_sum += value
        self.visit_count += 1

        value = self.game.get_opponent_value(value)
        if self.parent is not None:
            self.parent.backpropagate(value)


class MCTS:

    def __init__(self, game, args):
        self.game = game
        self.args = args

    def search(self, state):
        root = Node(self.game, self.args, state)

        for search in range(self.args["num_searches"]):
            node = root
            # selection
            while node.is_fully_expanded():
                node = node.select()
            value, is_terminated = self.game.get_value_and_terminated(node.state, node.action_taken)
            # if the game is terminated already, we're actually doing 1 more step,
            # so we should be getting value of the opponent as the true value here.
            value = self.game.get_opponent_value(value)

            if not is_terminated:
                # expansion
                node = node.expand()
                # simulation
                value = node.simulate()

            # backpropagation
            node.backpropagate(value)

        action_probs = np.zeros(self.game.action_size)
        for child in root.children:
            action_probs[child.action_taken] = child.visit_count
        action_probs /= np.sum(action_probs)

        return action_probs


if __name__ == '__main__':
    from game import TicTacToe

    tictactoe = TicTacToe()
    player = 1

    args = {
        "C": 1.41,
        "num_searches": 1000
    }
    mcts = MCTS(tictactoe, args)

    state = tictactoe.get_initial_state()

    while True:
        print(state)

        if player == 1:
            valid_moves = tictactoe.get_valid_moves(state)
            print("valid moves: ", [i for i in range(tictactoe.action_size) if valid_moves[i] == 1])
            action = int(input(f"{player}: "))

            if valid_moves[action] != 1:
                print("Move not valid!")
                continue

        else:
            neutral_state = tictactoe.change_perspective(state, player)
            mcts_probs = mcts.search(neutral_state)
            action = np.argmax(mcts_probs)

        state = tictactoe.get_next_state(state, action, player)

        value, is_terminated = tictactoe.get_value_and_terminated(state, action)
        if is_terminated:
            print(state)
            if value:
                print(player, "won")
            else:
                print("draw")
            break

        player = tictactoe.get_opponent(player)