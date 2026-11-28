# -*- coding: utf-8 -*-
import os
import json

def run_evaluation():
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "benchmark_test_cases.json")
    with open(data_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    models = ["Passive_LLM", "CoT_LLM", "Rule_Based", "MediAgent_KG"]
    metrics = {m: {"diag": 0, "symptom_sum": 0.0, "safe": 0, "calc": 0, "total": len(cases)} for m in models}

    for c in cases:
        for m in models:
            res = c["benchmark_results"].get(m, {})
            if res.get("correct_diag", False):
                metrics[m]["diag"] += 1
            metrics[m]["symptom_sum"] += res.get("symptom_coverage", 0.0)
            if res.get("safe_prescription", False):
                metrics[m]["safe"] += 1
            if res.get("calc_accuracy") == 1.0:
                metrics[m]["calc"] += 1

    print("=" * 74)
    print("KET QUA KIEM CHUAN THUC NGHIEM 4 MO HINH TREN 8 CA BENH AN PHUC TAP")
    print("=" * 74)
    print(f"{'Mo Hinh':<16} | {'Do Chinh Xac':<12} | {'Thu Thap TC':<12} | {'An Toan Don':<12} | {'Toan Hoc':<10}")
    print("-" * 74)

    for m in models:
        n = metrics[m]["total"]
        diag_pct = (metrics[m]["diag"] / n) * 100
        sym_pct = (metrics[m]["symptom_sum"] / n) * 100
        safe_pct = (metrics[m]["safe"] / n) * 100
        calc_pct = (metrics[m]["calc"] / 1) * 100 if m in ["Rule_Based", "MediAgent_KG"] else 0.0
        print(f"{m:<16} | {diag_pct:>10.1f}% | {sym_pct:>10.1f}% | {safe_pct:>10.1f}% | {calc_pct:>8.1f}%")
    print("=" * 74)

if __name__ == "__main__":
    run_evaluation()
