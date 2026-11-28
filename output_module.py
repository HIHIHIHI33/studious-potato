import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ==========================================
# 1. 数据导入模块
# ==========================================
print("正在读取数据...")
df = pd.read_csv('clean_data_v2.csv')
df['date'] = pd.to_datetime(df['date'])

try:
    metrics_df = pd.read_csv('backtest_metrics.csv', index_col=0)
    print("成功读取指标文件！")
except FileNotFoundError:
    print("未找到 backtest_metrics.csv，请确保前面的同学已经生成了该文件。")

# ==========================================
# 2. 计算策略净值序列
# ==========================================
df['MA10'] = df['close_stock'].rolling(window=10).mean()
df['MA30'] = df['close_stock'].rolling(window=30).mean()

df['signal'] = np.where(df['MA10'] > df['MA30'], 1, 0)
df['position'] = df['signal'].shift(1).fillna(0)

df['return_strategy'] = df['position'] * df['return_stock']
df['nav_strategy'] = (1 + df['return_strategy']).cumprod()

df['nav_strategy'] = df['nav_strategy'] / df['nav_strategy'].iloc[0]
df['nav_stock'] = df['nav_stock'] / df['nav_stock'].iloc[0]
df['nav_index'] = df['nav_index'] / df['nav_index'].iloc[0]

# ==========================================
# 3. 结果输出模块：绘制高级净值曲线图
# ==========================================
print("正在绘制净值曲线图...")

# 设置中文字体（Windows 保持 SimHei；Mac 请改成 'Arial Unicode MS'）
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False 

fig, ax = plt.subplots(figsize=(14, 8))

ax.plot(df['date'], df['nav_strategy'], label='双均线策略(10/30)', color='red', linewidth=2)
ax.plot(df['date'], df['nav_index'], label='沪深300基准', color='blue', linestyle='--', linewidth=1.5)
ax.plot(df['date'], df['nav_stock'], label='买入持有药明康德', color='gray', alpha=0.7, linewidth=1.5)

buy_signals = df[(df['position'] == 1) & (df['position'].shift(1) == 0)]
sell_signals = df[(df['position'] == 0) & (df['position'].shift(1) == 1)]

ax.scatter(buy_signals['date'], buy_signals['nav_strategy'], marker='^', color='red', s=80, label='金叉买点', zorder=5)
ax.scatter(sell_signals['date'], sell_signals['nav_strategy'], marker='v', color='green', s=80, label='死叉卖点', zorder=5)

split_date = pd.to_datetime('2024-01-02')
ax.axvline(x=split_date, color='black', linestyle=':', linewidth=1.5)
ax.text(split_date, 0.1, ' 样本内 | 样本外', rotation=90, verticalalignment='bottom', fontsize=12)

ax.set_title('药明康德双均线策略 vs 沪深300 归一化净值曲线 (2020-2025)', fontsize=16)
ax.set_xlabel('日期', fontsize=12)
ax.set_ylabel('归一化净值 (起点=1.0)', fontsize=12)
ax.legend(loc='upper left', fontsize=12)
ax.grid(True, alpha=0.3)

ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.xaxis.set_major_locator(mdates.YearLocator())

plt.tight_layout()
plt.savefig('nav_curve_final.png', dpi=300) 
print("图片已保存为 nav_curve_final.png")

# ==========================================
# 4. 结果输出模块：导出 Markdown 指标表
# ==========================================
print("\n========== 回测指标汇总表 ==========")
formatted_df = metrics_df.copy()
for col in ['累计收益率', '年化收益率', '最大回撤']:
    if col in formatted_df.columns:
        formatted_df[col] = formatted_df[col].apply(lambda x: f"{x * 100:.2f}%")

if '夏普比率' in formatted_df.columns:
    formatted_df['夏普比率'] = formatted_df['夏普比率'].apply(lambda x: f"{x:.2f}")

print(formatted_df.to_markdown())
ax.text(split_date, 0.1, ' 样本内 | 样本外', rotation=90, verticalalignment='bottom', fontsize=12)