from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from digitization_ecoml.panel import build_panel


def main():
    parser = ArgumentParser(description="构建 2015–2023 年 A 股企业年度研究面板")
    parser.add_argument("--raw-dir", type=Path, help="原始工作簿及压缩包所在目录")
    parser.add_argument("--quant-root", type=Path, help="QuantData 位置")
    parser.add_argument("--quant-project", type=Path, help="Quant 代码位置")
    args = parser.parse_args()
    result = build_panel(raw_dir=args.raw_dir, quant_root=args.quant_root, quant_project=args.quant_project)
    print(f"正式面板 {result['rows']:,} 行，{result['firms']:,} 家公司，{result['fields']} 列")


if __name__ == "__main__":
    main()
