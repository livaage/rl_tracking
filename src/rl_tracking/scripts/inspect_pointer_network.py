from __future__ import annotations

import argparse
from rl_tracking.models.pointer_network import PointerNetwork, SimplePointerNetwork


def main():
    parser = argparse.ArgumentParser(description="Print pointer network architecture.")
    parser.add_argument("--state-dim", type=int, default=32)
    parser.add_argument("--hit-dim", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--variant", choices=["attention", "simple"], default="attention")
    args = parser.parse_args()

    if args.variant == "simple":
        model = SimplePointerNetwork(state_dim=args.state_dim, hit_dim=args.hit_dim, hidden_dim=args.hidden_dim)
    else:
        model = PointerNetwork(state_dim=args.state_dim, hit_dim=args.hit_dim, hidden_dim=args.hidden_dim)
    print(model)


if __name__ == "__main__":
    main()

