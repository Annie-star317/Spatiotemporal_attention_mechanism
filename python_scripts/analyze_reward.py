import json
import argparse
from pathlib import Path

import numpy as np


def find_return_all(obj, key="return_all"):
    """
    递归寻找 JSON 中名为 return_all 的数组。
    即使 return_all 不在 JSON 最外层也可以找到。
    """
    if isinstance(obj, dict):
        if key in obj and isinstance(obj[key], list):
            return obj[key]

        for value in obj.values():
            result = find_return_all(value, key)
            if result is not None:
                return result

    elif isinstance(obj, list):
        for item in obj:
            result = find_return_all(item, key)
            if result is not None:
                return result

    return None


def moving_average(data, window):
    """
    滑动平均
    """
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


def detect_convergence(
    rewards,
    window=None,
    tail_fraction=0.2,
    rel_tolerance=0.10,
    std_factor=2.0,
    required_ratio=0.90
):
    """
    自动检测奖励收敛点。

    方法：
    1. 对 reward 做滑动平均；
    2. 使用最后 tail_fraction 的数据估计最终稳定水平；
    3. 根据最终均值和波动确定稳定区间；
    4. 从前向后寻找：
       - 当前滑动平均已经进入稳定区间
       - 后续至少 required_ratio 比例的数据仍处于稳定区间
    """

    rewards = np.asarray(rewards, dtype=float)

    n = len(rewards)

    if n < 10:
        raise ValueError("return_all 数据太少，无法可靠判断收敛。")

    # ----------------------------------------------------
    # 自动确定滑动窗口
    # ----------------------------------------------------
    if window is None:
        # 默认取总周期数的 5%
        # 最小 10，最大 50
        window = int(n * 0.05)
        window = max(10, window)
        window = min(50, window)

    if window >= n:
        window = max(2, n // 5)

    # ----------------------------------------------------
    # 滑动平均
    # ----------------------------------------------------
    smooth = moving_average(rewards, window)

    m = len(smooth)

    # ----------------------------------------------------
    # 取最后一部分作为“最终稳定状态”
    # ----------------------------------------------------
    tail_len = max(10, int(m * tail_fraction))
    tail = smooth[-tail_len:]

    final_mean = np.mean(tail)
    final_std = np.std(tail)

    # ----------------------------------------------------
    # 整条曲线的大致范围
    # 使用 5% / 95% 分位数，避免极端异常值影响
    # ----------------------------------------------------
    p5 = np.percentile(smooth, 5)
    p95 = np.percentile(smooth, 95)

    reward_range = p95 - p5

    # ----------------------------------------------------
    # 收敛允许误差
    #
    # 两个标准：
    # 1. 整体奖励范围的一定比例
    # 2. 最终稳定区间自身的波动
    #
    # 取较大的一个，避免条件过严
    # ----------------------------------------------------
    tolerance = max(
        rel_tolerance * reward_range,
        std_factor * final_std,
        1e-8
    )

    lower = final_mean - tolerance
    upper = final_mean + tolerance

    # 是否位于最终稳定区域
    stable = (smooth >= lower) & (smooth <= upper)

    # ----------------------------------------------------
    # 寻找最早的收敛点
    # ----------------------------------------------------
    convergence_smooth_index = None

    # 至少还需要有一定长度的数据，
    # 防止最后几个周期被误判为“收敛”
    min_remaining = max(window, 10)

    for i in range(m):

        remaining = m - i

        if remaining < min_remaining:
            break

        # 后续数据中位于稳定区域的比例
        future_stable_ratio = np.mean(stable[i:])

        # 要求当前位置已经稳定
        # 并且后面绝大多数数据持续稳定
        if stable[i] and future_stable_ratio >= required_ratio:

            # 再检查紧接着的一段数据
            confirm_len = min(window, remaining)

            local_ratio = np.mean(stable[i:i + confirm_len])

            if local_ratio >= required_ratio:
                convergence_smooth_index = i
                break

    # ----------------------------------------------------
    # 如果始终找不到，则认为没有明显收敛
    # ----------------------------------------------------
    if convergence_smooth_index is None:
        return {
            "converged": False,
            "window": window,
            "final_level": final_mean,
            "tolerance": tolerance
        }

    # ----------------------------------------------------
    # 滑动平均第 i 个值对应：
    #
    # rewards[i : i + window]
    #
    # 为了保守起见，使用该窗口结束的位置作为收敛周期
    # ----------------------------------------------------
    convergence_index = convergence_smooth_index + window - 1

    # Python index -> 周期编号
    # 第一个周期按照 1 计算
    convergence_period = convergence_index + 1

    # ----------------------------------------------------
    # 从收敛周期一直统计到最后
    # ----------------------------------------------------
    converged_rewards = rewards[convergence_index:]

    mean = np.mean(converged_rewards)

    # 总体方差
    variance = np.var(converged_rewards, ddof=0)

    # 总体标准差
    std = np.std(converged_rewards, ddof=0)

    return {
        "converged": True,
        "window": window,
        "convergence_period": convergence_period,
        "convergence_index": convergence_index,
        "count": len(converged_rewards),
        "mean": mean,
        "variance": variance,
        "std": std,
        "mean_std": f"{mean:.4f} ± {std:.4f}",
        "final_level": final_mean,
        "tolerance": tolerance
    }


def process_json(file_path, args):
    """
    处理单个 JSON 文件
    """

    file_path = Path(file_path)

    print("=" * 70)
    print(f"JSON 文件: {file_path.name}")
    print("=" * 70)

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

    except Exception as e:
        print(f"[错误] JSON 文件读取失败: {e}")
        print()
        return

    rewards = find_return_all(data, args.key)

    if rewards is None:
        print(f"[错误] 没有找到数组: {args.key}")
        print()
        return

    try:
        rewards = np.asarray(rewards, dtype=float)
    except Exception:
        print(f"[错误] {args.key} 中存在非数字数据")
        print()
        return

    print(f"奖励数组名称: {args.key}")
    print(f"总周期数: {len(rewards)}")

    try:
        result = detect_convergence(
            rewards,
            window=args.window,
            tail_fraction=args.tail_fraction,
            rel_tolerance=args.tolerance,
            std_factor=args.std_factor,
            required_ratio=args.stable_ratio
        )

    except Exception as e:
        print(f"[错误] 收敛检测失败: {e}")
        print()
        return

    print(f"滑动平均窗口: {result['window']}")

    if not result["converged"]:
        print("收敛检测结果: 未检测到明显收敛")
        print(
            f"最终稳定水平约为: "
            f"{result['final_level']:.4f}"
        )
        print()
        return

    print()
    print(f"开始收敛周期: 第 {result['convergence_period']} 周期")
    print(
        f"统计区间: "
        f"第 {result['convergence_period']} 周期 "
        f"-> 第 {len(rewards)} 周期"
    )
    print(f"统计周期数: {result['count']}")

    print()
    print(f"平均奖励: {result['mean']:.4f}")
    print(f"奖励方差: {result['variance']:.4f}")
    print(f"奖励标准差: {result['std']:.4f}")

    print()
    print(f"最终结果: {result['mean_std']}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="批量分析 JSON 中 return_all 奖励曲线的收敛情况"
    )

    parser.add_argument(
        "files",
        nargs="*",
        help="一个或多个 JSON 文件"
    )

    parser.add_argument(
        "--key",
        default="return_all",
        help="奖励数组名称，默认 return_all"
    )

    parser.add_argument(
        "--window",
        type=int,
        default=None,
        help="滑动平均窗口。默认自动选择"
    )

    parser.add_argument(
        "--tail-fraction",
        type=float,
        default=0.20,
        help="最后多少比例的数据作为最终稳定区间，默认 0.20"
    )

    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.10,
        help="允许波动占总体 reward 范围的比例，默认 0.10"
    )

    parser.add_argument(
        "--std-factor",
        type=float,
        default=2.0,
        help="允许最终稳定区间多少倍标准差，默认 2.0"
    )

    parser.add_argument(
        "--stable-ratio",
        type=float,
        default=0.90,
        help="收敛后需要有多少比例数据保持稳定，默认 0.90"
    )

    args = parser.parse_args()

    # 如果命令行没有输入文件，就弹出文件选择框
    if not args.files:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()

        args.files = filedialog.askopenfilenames(
            title="请选择一个或多个 JSON 文件",
            filetypes=[
                ("JSON 文件", "*.json"),
                ("所有文件", "*.*")
            ]
        )

        root.destroy()

        if not args.files:
            print("未选择任何 JSON 文件。")
            return

    print()
    print("Reward 收敛自动分析")
    print()

    for file_path in args.files:
        process_json(file_path, args)


if __name__ == "__main__":
    main()