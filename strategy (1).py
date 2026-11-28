import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 中文字体设置（Windows 自带微软雅黑），避免图上中文乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def dual_ma_signal(df, short_window=10, long_window=30):
    """
    双均线策略信号生成函数。
    输入：包含 'close_stock' 列的 DataFrame（按日期升序，前复权收盘价）
    输出：原 DataFrame 新增 ma_short、ma_long、signal、position 四列
    参数说明：5/20 为初始参数；数据修复（前复权）后，在样本内(2020-2023)做网格搜索，
    按"样本内夏普比率最高"选定为 10/30（详见 param_search_results.csv 与 README）。
    """
    df = df.copy()

    # ---------- 第1步：计算均线（注意：列名改为 close_stock） ----------
    df["ma_short"] = df["close_stock"].rolling(window=short_window).mean()
    df["ma_long"] = df["close_stock"].rolling(window=long_window).mean()

    # ---------- 第2步：逐日判断金叉/死叉 ----------
    df["signal"] = 0
    for i in range(1, len(df)):
        # 如果均线还没算出来（前几行是空值），跳过
        if pd.isna(df["ma_short"].iloc[i]) or pd.isna(df["ma_long"].iloc[i]):
            continue
        # 金叉：今天短均线在上，昨天短均线在下
        if (df["ma_short"].iloc[i] > df["ma_long"].iloc[i]) and \
           (df["ma_short"].iloc[i - 1] <= df["ma_long"].iloc[i - 1]):
            df.loc[df.index[i], "signal"] = 1
        # 死叉：今天短均线在下，昨天短均线在上
        elif (df["ma_short"].iloc[i] < df["ma_long"].iloc[i]) and \
             (df["ma_short"].iloc[i - 1] >= df["ma_long"].iloc[i - 1]):
            df.loc[df.index[i], "signal"] = -1

    # ---------- 第3步：把信号转成持仓状态 ----------
    df["position"] = 0
    current = 0
    for i in range(len(df)):
        if df["signal"].iloc[i] == 1:
            current = 1
        elif df["signal"].iloc[i] == -1:
            current = 0
        df.loc[df.index[i], "position"] = current

    # ---------- 第4步：持仓滞后一天（防未来函数） ----------
    df["position"] = df["position"].shift(1).fillna(0).astype(int)

    return df


# =====================================================================
# 以下为回测引擎与结果输出（数据接入见 data_loader(1).py，产出 clean_data_v2.csv）
# =====================================================================

DATA_FILE = "clean_data_v2.csv"   # 数据层产出的清洗对齐数据
TRADING_DAYS = 252                # 年化折算用的年交易日数
IN_SAMPLE_END = "2023-12-31"      # 样本内截止日（含）：之前调参，之后做样本外检验


def load_data(path=DATA_FILE):
    """
    数据接入模块：读取 data_loader(1).py（或队友）产出的 CSV，按日期升序排列。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"未找到 {path}，请先运行 data_loader(1).py 生成，"
            f"或把队友发的同名文件放到本目录后再运行。"
        )
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def run_backtest(df):
    """
    回测引擎：
    - 按收盘价成交：当日收益直接用数据里的 return_stock（与数据约定一致，
      若改用开盘价成交则需在本函数内用 open_stock 重算收益）；
    - position 已在信号模块滞后一天，当天用的是前一天收盘形成的信号，不含未来函数；
    - 当日策略收益 = 当日持仓 × 股票日收益，连乘得到策略净值；
    - 策略/基准净值统一重新归一化到 1.0 起算，便于同图对比。
    """
    df = df.copy()
    df["ret_strategy"] = df["position"] * df["return_stock"]
    df["nav_strategy"] = (1.0 + df["ret_strategy"]).cumprod()
    df["nav_strategy"] = df["nav_strategy"] / df["nav_strategy"].iloc[0]
    df["nav_benchmark"] = df["nav_index"] / df["nav_index"].iloc[0]   # 沪深300基准
    df["nav_buyhold"] = df["nav_stock"] / df["nav_stock"].iloc[0]     # 买入持有药明康德（参考）
    return df


def compute_metrics(df):
    """
    指标模块：累计收益率、年化收益率、最大回撤、夏普比率。
    年化按 252 个交易日折算，无风险利率取 0。
    返回以曲线名称为行、指标为列的 DataFrame（小数形式，便于再加工）。
    """
    series = {
        "双均线策略": (df["nav_strategy"], df["ret_strategy"]),
        "沪深300基准": (df["nav_benchmark"], df["return_index"]),
        "买入持有药明康德": (df["nav_buyhold"], df["return_stock"]),
    }
    rows = {}
    n = len(df)
    for name, (nav, ret) in series.items():
        total = nav.iloc[-1] - 1.0                                  # 累计收益率
        annual = (1.0 + total) ** (TRADING_DAYS / n) - 1.0          # 年化收益率
        max_dd = (nav / nav.cummax() - 1.0).min()                   # 最大回撤
        sharpe = ret.mean() / ret.std() * np.sqrt(TRADING_DAYS)     # 夏普比率
        rows[name] = [total, annual, max_dd, sharpe]
    return pd.DataFrame(rows, index=["累计收益率", "年化收益率", "最大回撤", "夏普比率"]).T


def split_in_out(df, split_date=IN_SAMPLE_END):
    """
    样本内/样本外切分：按 split_date 把数据切成两段（前段调参、后段检验），
    每段净值各自重新归一化到 1.0 起算，之后可直接复用 compute_metrics 分段算指标。
    """
    pieces = {}
    for label, part in (("样本内(2020-2023)", df[df["date"] <= split_date]),
                        ("样本外(2024-2025)", df[df["date"] > split_date])):
        p = part.copy()
        for col in ["nav_strategy", "nav_benchmark", "nav_buyhold"]:
            p[col] = p[col] / p[col].iloc[0]     # 段内重新归一化，起点=1.0
        pieces[label] = p
    return pieces


def plot_nav(df, path="nav_curve.png"):
    """
    展示模块：归一化净值曲线（策略与基准均从 1.0 起算），
    并在策略曲线上标注关键买卖点：金叉买点（红▲）、死叉卖点（绿▼）。
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df["date"], df["nav_strategy"], label="双均线策略(10/30)",
            linewidth=1.8, color="#d62728")
    ax.plot(df["date"], df["nav_benchmark"], label="沪深300基准",
            linewidth=1.3, linestyle="--", color="#1f77b4")
    ax.plot(df["date"], df["nav_buyhold"], label="买入持有药明康德",
            linewidth=1.0, color="#7f7f7f", alpha=0.75)

    buy = df[df["signal"] == 1]
    sell = df[df["signal"] == -1]
    ax.scatter(buy["date"], buy["nav_strategy"], marker="^", s=45,
               color="red", zorder=5, label=f"金叉买点({len(buy)}次)")
    ax.scatter(sell["date"], sell["nav_strategy"], marker="v", s=45,
               color="green", zorder=5, label=f"死叉卖点({len(sell)}次)")

    # 标注样本内/样本外切分点（左=样本内调参段，右=样本外检验段）
    split_ts = pd.Timestamp(IN_SAMPLE_END)
    ax.axvline(split_ts, color="black", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.annotate("←样本内 | 样本外→", xy=(split_ts, 1.0),
                xytext=(6, 10), textcoords="offset points", fontsize=9, color="black")

    ax.set_title("药明康德双均线策略 vs 沪深300 归一化净值曲线（2020-2025）")
    ax.set_xlabel("日期")
    ax.set_ylabel("归一化净值（起点=1.0）")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"净值曲线图已保存为 {path}")


if __name__ == "__main__":
    # ---------- 1. 数据接入 ----------
    df = load_data()
    print(f"读取 {DATA_FILE} 成功：{len(df)} 个交易日 "
          f"{df['date'].min().date()} ~ {df['date'].max().date()}")

    # ---------- 2. 策略信号（10/30 由样本内网格搜索选出，见 param_search_results.csv）----------
    df = dual_ma_signal(df, short_window=10, long_window=30)

    # ---------- 3. 回测 ----------
    df = run_backtest(df)

    # ---------- 4. 结果输出：指标表 + 超额收益 ----------
    metrics = compute_metrics(df)
    show = metrics.copy()
    for col in ["累计收益率", "年化收益率", "最大回撤"]:
        show[col] = show[col].map(lambda x: f"{x:.2%}")
    show["夏普比率"] = show["夏普比率"].map(lambda x: f"{x:.2f}")
    print("\n===== 回测指标对比（2020-2025）=====")
    print(show.to_string())

    excess_total = metrics.loc["双均线策略", "累计收益率"] - metrics.loc["沪深300基准", "累计收益率"]
    excess_annual = metrics.loc["双均线策略", "年化收益率"] - metrics.loc["沪深300基准", "年化收益率"]
    print(f"\n策略相对沪深300的超额收益：累计 {excess_total:.2%}，年化 {excess_annual:.2%}")

    metrics.to_csv("backtest_metrics.csv", encoding="utf-8-sig")
    print("指标表已保存为 backtest_metrics.csv")

    # ---------- 5. 结果输出：样本内/样本外分段报告 ----------
    print(f"\n===== 样本内/样本外分段对比（切分日 {IN_SAMPLE_END}）=====")
    seg_frames = []
    for label, part in split_in_out(df).items():
        seg = compute_metrics(part)
        show_seg = seg.copy()
        for col in ["累计收益率", "年化收益率", "最大回撤"]:
            show_seg[col] = show_seg[col].map(lambda x: f"{x:.2%}")
        show_seg["夏普比率"] = show_seg["夏普比率"].map(lambda x: f"{x:.2f}")
        print(f"\n----- {label}（{len(part)} 个交易日，"
              f"{part['date'].min().date()} ~ {part['date'].max().date()}）-----")
        print(show_seg.to_string())
        excess_seg = seg.loc["双均线策略", "累计收益率"] - seg.loc["沪深300基准", "累计收益率"]
        print(f"该段策略相对沪深300的超额收益：{excess_seg:.2%}")
        seg.insert(0, "阶段", label)
        seg_frames.append(seg)
    pd.concat(seg_frames).to_csv("backtest_metrics_in_out.csv", encoding="utf-8-sig")
    print("\n分段指标表已保存为 backtest_metrics_in_out.csv")

    # ---------- 6. 结果输出：净值曲线图 ----------
    plot_nav(df)