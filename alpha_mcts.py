import math
import numpy as np
import torch
from game_runner import human_player, play_game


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

    @torch.no_grad()
    def search(self, state):
        root = AlphaNode(self.game, self.args, state, visit_count=1)

        # add noise at root before the loop starts
        policy, _ = self.model(
            torch.as_tensor(
                self.game.get_encoded_state(state),
                dtype=torch.float32,
                device=self.model.device,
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
                        device=self.model.device,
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

    @torch.no_grad()
    def searchParallel(self, states, spGames):
        # add noise at root before the loop starts
        policy, _ = self.model(
            torch.as_tensor(
                self.game.get_encoded_state(states),
                dtype=torch.float32,
                device=self.model.device,
            )
        )
        policy = torch.softmax(policy, 1).cpu().detach().numpy()

        # add random noise to policy
        policy = (1 - self.args["dirichlet_epsilon"]) * policy + self.args["dirichlet_epsilon"] \
                 * np.random.dirichlet([self.args["dirichlet_alpha"]] * self.game.action_size, size=policy.shape[0])

        # initialize all parallel self-play games with roots and first expansions
        for i, spg in enumerate(spGames):
            spg_policy = policy[i]
            valid_moves = self.game.get_valid_moves(states[i])
            spg_policy *= valid_moves  # filter out illegal moves
            spg_policy /= np.sum(spg_policy)
            spg.root = AlphaNode(self.game, self.args, states[i], visit_count=1)
            spg.root.expand(spg_policy)

        for search in range(self.args["num_searches"]):

            for spg in spGames:
                spg.node = None  # spg.node is used to track the selected nodes of this round for each self-play game
                node = spg.root
                # selection
                while node.is_fully_expanded():
                    node = node.select()
                value, is_terminated = self.game.get_value_and_terminated(node.state, node.action_taken)
                # if the game is terminated already, we're actually doing 1 more step,
                # so we should be getting value of the opponent as the true value here.
                value = self.game.get_opponent_value(value)

                if is_terminated:
                    node.backpropagate(value)
                else:
                    spg.node = node

            expandable_spGames = [i for i in range(len(spGames)) if spGames[i].node is not None]

            if len(expandable_spGames) > 0:
                states = np.stack([spGames[i].node.state for i in expandable_spGames])

                policy, value = self.model(
                    torch.as_tensor(
                        self.game.get_encoded_state(states),
                        dtype=torch.float32,
                        device=self.model.device,
                    )
                )
                policy = torch.softmax(policy, 1).detach().cpu().numpy()
                value = value.squeeze(-1).detach().cpu().numpy()

                for i, mappingIdx in enumerate(expandable_spGames):
                    node = spGames[mappingIdx].node
                    spg_policy, spg_value = policy[i], value[i]
                    valid_moves = self.game.get_valid_moves(node.state)
                    spg_policy *= valid_moves  # filter out illegal moves
                    spg_policy /= np.sum(spg_policy)
                    # expansion
                    node = node.expand(spg_policy)
                    # backpropagation
                    node.backpropagate(spg_value)


if __name__ == '__main__':
    from config import DEFAULT_GAME, create_game, get_game_config
    from model import ResNet

    game = create_game(DEFAULT_GAME)
    config = get_game_config(game)
    model = ResNet(game, **config["model"])
    args = config["args"]
    mcts = AlphaMCTS(game, args, model)


    def mcts_player(game, state, player):
        neutral_state = game.change_perspective(state, player)
        return int(np.argmax(mcts.search(neutral_state)))


    play_game(game, {1: human_player, -1: mcts_player})
