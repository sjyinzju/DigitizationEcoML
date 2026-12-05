from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from digitization_ecoml.common import ROOT, contracts
from digitization_ecoml.validation import validate_dataset


if __name__ == "__main__":
    result = validate_dataset(ROOT / "Data", *contracts())
    print(f"通过验收。{result['years']} 个财年，{result['rows']:,} 行，{result['firms']:,} 家公司，{result['fields']} 列。")
    print(f"DuckDB 与 pandas 读取一致。scikit-learn 成功选择 {result['sklearn_rows']:,} 行、{result['sklearn_features']} 项特征。")
