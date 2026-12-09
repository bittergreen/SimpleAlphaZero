import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ResNet(nn.Module):

    def __init__(self, game, num_resBlocks, num_hidden, device=None):
        super().__init__()
        self.startBlock = nn.Sequential(
            nn.Conv2d(3, num_hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_hidden),
            nn.ReLU()
        )
        self.backbone = nn.ModuleList(
            [ResBlock(num_hidden) for i in range(num_resBlocks)]
        )

        self.policyHead = nn.Sequential(
            nn.Conv2d(num_hidden, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * game.row_count * game.column_count, game.action_size)
        )

        self.valueHead = nn.Sequential(
            nn.Conv2d(num_hidden, 3, kernel_size=3, padding=1),
            nn.BatchNorm2d(3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3 * game.row_count * game.column_count, 1),
            nn.Tanh()
        )
        self.to(device or get_device())

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, x):
        x = self.startBlock(x)
        for block in self.backbone:
            x = block(x)
        policy = self.policyHead(x)
        value = self.valueHead(x)
        return policy, value


class ResBlock(nn.Module):

    def __init__(self, num_hidden):
        super().__init__()
        self.conv1 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_hidden)
        self.conv2 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_hidden)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x += residual
        x = F.relu(x)
        return x


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from pathlib import Path
    from config import DEFAULT_GAME, create_game, get_game_config

    game = create_game(DEFAULT_GAME)
    config = get_game_config(game)
    state = game.get_initial_state()

    model = ResNet(game, **config["model"])
    game_name = game.__repr__()
    checkpoint_prefix = f"model_{game_name}_"
    checkpoint = max(
        (
            path for path in Path("saves").glob(f"{checkpoint_prefix}*.pt")
            if path.stem.removeprefix(checkpoint_prefix).isdigit()
        ),
        key=lambda path: int(path.stem.removeprefix(checkpoint_prefix)),
        default=None,
    )
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location=model.device))
        print(f"Loaded {checkpoint} on {model.device}.")
    else:
        print("No checkpoint found, using a new ResNet.")

    # Encode one sample position and inspect the model's value and policy.
    tensor_state = torch.as_tensor(
        game.get_encoded_state(state), dtype=torch.float32, device=model.device
    ).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        policy_logits, value = model(tensor_state)
        policy = torch.softmax(policy_logits, dim=1).squeeze(0).cpu().numpy()

    print("State:")
    print(state)
    print("Value:", value.item())
    print("Policy logits:", policy_logits.squeeze(0).cpu().numpy())
    print("Policy probabilities:", policy)

    plt.bar(range(game.action_size), policy)
    plt.xlabel("Action")
    plt.ylabel("Probability")
    plt.title(f"Policy distribution for {checkpoint.name if checkpoint else 'new ResNet'}")
    plt.show()
