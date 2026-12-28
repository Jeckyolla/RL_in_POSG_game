import argparse

def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="trainer for Love Letter (legal-softmax).")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n_players", type=int, default=2)
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--updates", type=int, default=250)
    p.add_argument("--br_updates", type=int, default=250)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=50)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=500)

    p.add_argument("--gap", action="store_true", help="Evaluate the gap between shared and best-response policies.",)
    p.add_argument("--br_training", action="store_true", help="Train the best response policy.")
    p.add_argument("--shared_training", action="store_true", help="Train the shared policy.")
    return p

def parse_args(argv=None):
    return _build_argparser().parse_args(argv)