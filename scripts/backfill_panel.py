from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from digitization_ecoml.common import ROOT
from digitization_ecoml.supplement import make_plan, run_collection


if __name__ == "__main__":
    parser = ArgumentParser(description="按研究面板实际缺口补采单股年度档案")
    parser.add_argument("--plan", action="store_true", help="只计算待补采请求数")
    args = parser.parse_args()
    run_collection(ROOT, make_plan(ROOT), plan_only=args.plan)
