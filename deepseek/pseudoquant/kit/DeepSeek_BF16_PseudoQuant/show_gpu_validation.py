"""Display gate status, worst raw GEMM discrepancy, and cumulative dW statistics."""
import argparse
import json
from pathlib import Path


def load_report(folder, name):
    path = folder / name
    if not path.exists():
        return {"status": "未生成"}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value):
    return "—" if value is None else f"{value:.9g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="验证或 GPU 回放的输出目录")
    parser.add_argument("--step", type=int, help="累计前缀末步，默认最后一个请求步")
    args = parser.parse_args()
    synthetic = load_report(args.out, "gpu_validation.json")
    capture = load_report(args.out, "gpu_capture_validation.json")
    print("各卡固定输入", synthetic["status"])
    for item in synthetic.get("devices", []):
        checks = [r for r in item.get("checks", [])
                  if "relative_l2_limit" in r and r.get("relative_l2") is not None]
        worst = max(checks, key=lambda row: row["relative_l2"], default={})
        print(f"  GPU {item['device']} {item.get('name','')} {item['status']}  "
              f"{item.get('total_checks', 0)} 项通过  "
              f"最大受检相对 L2 {fmt(worst.get('relative_l2'))}  {worst.get('label','')}")
        if item.get("error"):
            print(" ", item["error"])
    print("真实 BF16 样本", capture["status"])
    for report in (synthetic, capture):
        if report["status"] != "passed" and (report.get("reason") or report.get("error")):
            print(report.get("reason") or report["error"])
    if synthetic["status"] != "passed" or capture["status"] != "passed":
        return 1
    if synthetic["launcher"]["configuration_signature"] != capture["launcher"]["configuration_signature"]:
        print("两份验证报告来自不同配置，请核对 --out 目录。")
        return 1
    steps = capture["steps"]
    step = max(steps) if args.step is None else args.step
    if step not in steps:
        parser.error(f"所选报告可用的累计步为 {steps}")
    scope = capture["scope"]
    print(f"  GPU {capture['gpu_id']}  layer={scope['layer']}  rank={scope['rank']}  "
          f"{scope['component']}  expert={scope.get('expert')}  microbatch={scope['microbatch']}")
    print(f"真实 dW 累计至 step {step}，累计步 {[s for s in steps if s <= step]}")
    print("方案\t设备\tmean\tmin\tmax\tRMS\tstd\t累计张量 CPU/GPU 最大逐坐标差")
    for row in capture["temporal_dW"]:
        if row["step"] != step:
            continue
        for mode in ("cpu", "gpu"):
            values = [fmt(row[mode][k]) for k in ("mean", "min", "max", "rms", "std")]
            print("\t".join([row["scheme"], mode.upper(), *values,
                             fmt(row["tensor"]["max_abs"]) if mode == "gpu" else ""]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
