import math
import numpy as np
import torch


class AlphaNode:

    def __init__(self, game, args, state, parent=None, action_taken=None, prior=0, visit_count=0):
        self.game = game
        self.args = args
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.prior = prior

        self.children = []

        self.visit_count = visit_count
        self.value_sum = 0

    def is_fully_expanded(self):
        return len(self.children) > 0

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
        if child.visit_count == 0:
            q_value = 0
        else:
            q_value = 1 - ((child.value_sum / child.visit_count) + 1) / 2
        return q_value + self.args["C"] * (math.sqrt(self.visit_count) / (child.visit_count + 1)) * child.prior

    def expand(self, policy):
        for chosen_action, prob in enumerate(policy):
            if prob > 0:
                child_state = self.state.copy()
                child_state = self.game.get_next_state(child_state, chosen_action, 1)
                child_state = self.game.change_perspective(child_state)

                expanded_node = AlphaNode(self.game, self.args, child_state, self, chosen_action, prior=prob)
                self.children.append(expanded_node)

        return expanded_node

    def backpropagate(self, value):
        self.value_sum += value
        self.visit_count += 1

        value = self.game.get_opponent_value(value)
        if self.parent is not None:
            self.parent.backpropagate(value)


class AlphaMCTS:

    def __init__(self, game, args, model):
        self.game = game
        self.args = args
        self.model = model
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def search(self, state):
        root = AlphaNode(self.game, self.args, state, visit_count=1)

        # add noise at root before the loop starts
        policy, _ = self.model(
            torch.as_tensor(
                self.game.get_encoded_state(state),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
        )
        policy = torch.softmax(policy, 1).squeeze(0).cpu().detach().numpy()

        # add random noise to policy
        policy = ((1 - self.args["dirichlet_epsilon"]) * policy + self.args["dirichlet_epsilon"] *
                  np.random.dirichlet([self.args["dirichlet_alpha"]] * self.game.action_size))

        valid_moves = self.game.get_valid_moves(state)
        policy *= valid_moves  # filter out illegal moves
        policy /= np.sum(policy)

        root.expand(policy)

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
                policy, value = self.model(
                    torch.as_tensor(
                        self.game.get_encoded_state(node.state),
                        dtype=torch.float32,
                        device=self.device,
                    ).unsqueeze(0)
                )
                policy = torch.softmax(policy, 1).squeeze(0).cpu().detach().numpy()
                valid_moves = self.game.get_valid_moves(node.state)
                policy *= valid_moves  # filter out illegal moves
                policy /= np.sum(policy)

                value = value.item()

                # expansion
                node = node.expand(policy)  # simulation part is removed here, since we'll use the value from the nn

            # backpropagation
            node.backpropagate(value)

        action_probs = np.zeros(self.game.action_size)
        for child in root.children:
            action_probs[child.action_taken] = child.visit_count
        action_probs /= np.sum(action_probs)

        return action_probs


if __name__ == '__main__':
    from game import TicTacToe
    from model import ResNet

    tictactoe = TicTacToe()
    player = 1

    args = {
        "C": 2,
        "num_searches": 1000,
        "dirichlet_epsilon": 0.25,
        "dirichlet_alpha": 0.3,
    }
    model = ResNet(tictactoe, 4, 64)
    mcts = AlphaMCTS(tictactoe, args, model)

    state = tictactoe.get_initial_state()

    while True:
        print(state)

        if player == 1:
            possible_moves = tictactoe.get_valid_moves(state)
            print("valid moves: ", [i for i in range(tictactoe.action_size) if possible_moves[i] == 1])
            action = int(input(f"{player}: "))

            if possible_moves[action] != 1:
                print("Move not valid!")
                continue

        else:
            neutral_state = tictactoe.change_perspective(state, player)
            mcts_probs = mcts.search(neutral_state)
            action = np.argmax(mcts_probs)

        state = tictactoe.get_next_state(state, action, player)

        cur_value, cur_is_terminated = tictactoe.get_value_and_terminated(state, action)
        if cur_is_terminated:
            print(state)
            if cur_value:
                print(player, "won")
            else:
                print("draw")
            break

        player = tictactoe.get_opponent(player)
