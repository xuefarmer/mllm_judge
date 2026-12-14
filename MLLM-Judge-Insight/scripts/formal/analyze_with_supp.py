#!/usr/bin/env python3
"""“含补跑”版分析：用冻结的 analyze.py 原样计算，只把输入换成合并文件（gen_with_supp / judge_with_supp），
输出到 results/formal/analysis_v1_with_supp.json。主版本（不含补跑）仍用 analyze.py 直接运行。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze  # noqa: E402
import common as C  # noqa: E402

analyze.GEN_PATH = os.path.join(C.RESULTS_DIR, "gen_with_supp.jsonl")
analyze.JUDGE_PATH = os.path.join(C.RESULTS_DIR, "judge_with_supp.jsonl")
analyze.ANALYSIS_PATH = os.path.join(C.RESULTS_DIR, "analysis_v1_with_supp.json")

if __name__ == "__main__":
    print("【含补跑版】误判为退化的 6 条已按冻结抽取规则重新归类并补判")
    analyze.main()
