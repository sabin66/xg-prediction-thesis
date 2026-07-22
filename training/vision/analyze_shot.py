"""Command-line entry point for complete single-frame xG analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.app.services.errors import AnalysisError, IssueCode
from api.app.services.shot_analyzer import build_default_analyzer


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a shot frame and calculate its xG probability."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--goal-side", choices=("left", "right"), required=True)
    parser.add_argument("--minute", type=int, required=True)
    parser.add_argument("--second", type=int, required=True)
    parser.add_argument("--body-part", required=True)
    parser.add_argument("--shot-type", required=True)
    parser.add_argument("--technique", required=True)
    parser.add_argument("--play-pattern", required=True)
    parser.add_argument(
        "--under-pressure",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, e.g. cpu or 0 for the first CUDA device.",
    )
    parser.add_argument("--ball-confidence", type=float, default=0.15)
    parser.add_argument("--low-ball-confidence", type=float, default=0.25)
    parser.add_argument("--ball-image-size", type=int, default=1280)
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    metadata = {
        "goal_side": arguments.goal_side,
        "minute": arguments.minute,
        "second": arguments.second,
        "shot_body_part": arguments.body_part,
        "shot_type": arguments.shot_type,
        "shot_technique": arguments.technique,
        "play_pattern": arguments.play_pattern,
        "under_pressure": arguments.under_pressure,
    }

    try:
        analyzer = build_default_analyzer(
            device=arguments.device,
            ball_confidence=arguments.ball_confidence,
            low_ball_confidence=arguments.low_ball_confidence,
            ball_image_size=arguments.ball_image_size,
        )
        result = analyzer.analyze(arguments.image, metadata)
        exit_code = 0
    except AnalysisError as exc:
        result = exc.to_result()
        exit_code = 2
    except Exception as exc:
        result = AnalysisError(
            IssueCode.PREDICTION_FAILED,
            "Unexpected failure during shot analysis.",
            details={"cause": str(exc)},
        ).to_result()
        exit_code = 3

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
