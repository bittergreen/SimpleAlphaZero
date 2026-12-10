# SimpleAlphaZero

A small AlphaZero implementation built with PyTorch. It supports Tic-Tac-Toe and Connect Four. The program generates training data through self-play and selects moves with a neural network and Monte Carlo tree search (MCTS).

## Requirements

- Python 3.10 or newer
- PyTorch
- NumPy
- tqdm

Install the dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

On macOS, check whether PyTorch can access Apple GPU acceleration:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

At startup, the program also prints the device used by the model, for example `Model device: mps`.

## Run

Run the program from the project root:

```bash
python alphazero.py
```

The default game is set by `DEFAULT_GAME` in `config.py` and is currently Tic-Tac-Toe. To use Connect Four, change it to:

```python
DEFAULT_GAME = "connectfour"
```

On the first run, if `saves/` contains no readable model checkpoint, the program starts training and saves the model and optimizer state after each iteration. On a later run, if a checkpoint is found, the program loads it and starts a human-versus-model game. The human plays as `1` (X in Tic-Tac-Toe), and the model plays as `-1`. Enter one of the legal action numbers shown on each turn.

Training iterations, self-play games, MCTS searches, and model sizes are configured in `GAME_CONFIGS` in `config.py`. Checkpoints in `saves/` are separated by game name.

## Main files

- `alphazero.py`: training, self-play, and checkpoint loading
- `alpha_mcts.py`: MCTS guided by neural-network policy and value predictions
- `model.py`: ResNet with policy and value heads
- `game.py`: Tic-Tac-Toe and Connect Four rules and state encoding
- `game_runner.py`: command-line human-versus-model games
- `mcts.py`: basic MCTS without a neural network
