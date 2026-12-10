# SimpleAlphaZero

一个用 PyTorch 实现的简易 AlphaZero 项目，包含井字棋和 Connect Four。程序通过自我对弈生成训练数据，用神经网络和蒙特卡洛树搜索（MCTS）选择动作。

## 环境

- Python 3.10 或更新版本
- PyTorch
- NumPy
- tqdm

在项目根目录安装依赖：

```bash
python -m pip install -r requirements.txt
```

macOS 上可以检查 PyTorch 是否检测到 Apple GPU：

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

启动时程序也会打印模型实际使用的设备，例如 `Model device: mps`。

## 运行

在项目根目录运行：

```bash
python alphazero.py
```

默认游戏在 `config.py` 的 `DEFAULT_GAME` 中设置，目前是井字棋。要切换到 Connect Four，将其改为：

```python
DEFAULT_GAME = "connectfour"
```

首次运行且 `saves/` 下没有可读取的模型时，程序会开始训练，并在每轮训练后保存模型和优化器状态。训练结束后再次运行，如果找到模型 checkpoint，程序会加载模型并开始人机对弈。玩家执 `1`（井字棋中为 X），模型执 `-1`。每回合输入屏幕显示的合法动作编号即可。

训练轮数、自我对弈局数、MCTS 搜索次数和模型大小等设置都在 `config.py` 的 `GAME_CONFIGS` 中。`saves/` 下的 checkpoint 按游戏名称区分。

## 主要文件

- `alphazero.py`：训练流程、自我对弈和 checkpoint 加载
- `alpha_mcts.py`：结合神经网络策略和值的 MCTS
- `model.py`：策略头和值头组成的 ResNet
- `game.py`：井字棋和 Connect Four 的规则及状态编码
- `game_runner.py`：命令行人机对弈
- `mcts.py`：不使用神经网络的基础 MCTS 实现
