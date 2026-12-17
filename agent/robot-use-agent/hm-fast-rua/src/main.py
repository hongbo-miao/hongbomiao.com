import argparse
import logging
import time
from pathlib import Path

from shared.services.expert_policy import ExpertPolicy
from shared.services.mlx_policy import FAST_RUA_4B, MlxPolicy
from shared.services.run_episode import run_episode
from shared.services.simulator import Simulator
from shared.types.policy import Policy

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast-RUA's model controls a MuJoCo robot by writing Python cells.",
    )
    parser.add_argument(
        "--policy",
        choices=("mlx", "expert"),
        default="mlx",
        help="mlx: Fast-RUA's checkpoint locally; expert: scripted baseline",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--model", default=FAST_RUA_4B, help="Hugging Face id")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    args = parser.parse_args()

    policy: Policy
    if args.policy == "expert":
        policy = ExpertPolicy()
    else:
        policy = MlxPolicy(args.model, args.temperature, args.top_p, args.seed)

    run_dir = (
        args.output_dir.resolve() / f"{args.policy}-seed{args.seed}-{int(time.time())}"
    )
    simulator = Simulator(seed=args.seed, max_steps=args.max_steps)
    try:
        result = run_episode(simulator, policy, run_dir, max_turns=args.max_turns)
    finally:
        simulator.close()
    logger.info(
        f"success={result['success']} end={result['end']} steps={result['steps_used']}/{result['max_steps']} "
        f"turns={result['turns']} median_decision_s={result['median_decision_s']}",
    )
    logger.info(f"Records: {run_dir}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main()
