import argparse

def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Training options for the PyTAG Love Letter PPO experiments.")

    parser.add_argument("--seed", type=int,default=None,help="Random seed. If omitted, the environment generates one.",)
    parser.add_argument("--n_players",type=int,choices=[2, 3, 4],default=2,help="Number of Love Letter players.",)
    parser.add_argument("--device",type=str,default=None,help="PyTorch device, e.g. cuda or cpu. Default: auto-select.",)
    parser.add_argument("--steps",type=int,default=4000,help="Target learner steps per PPO update.",)
    parser.add_argument("--epochs",type=int,default=4,help="Number of PPO epochs per update.",)
    parser.add_argument("--minibatch",type=int,default=500,help="PPO minibatch size.",)
    parser.add_argument("--log_every",type=int,default=10,help="Logging interval for the checkpoint-pool training script.",)
    parser.add_argument("--gap",type=float,default=0.1,help=("Target BR gap_win threshold used by custom self-play. ""BR training is extended while gap_win <= this value."),)
    parser.add_argument("--save",type=str,default="",help="Optional path for saving an additional final checkpoint.",)

    return parser

def parse_args(argv=None):
    return _build_argparser().parse_args(argv)
