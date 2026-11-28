import akshare as ak
import pandas as pd
import time

# 【数据修复说明 2026-11-23】
# 原版直接用新浪"不复权"价格，除权除息日会出现假跳变，被 pct_change 误算成暴涨暴跌：
#   2020-06-04  10转4派息除权，不复权收盘 112.68 -> 81.40，假"跌幅" -27.76%
#   2021-06-08  10转2派息除权，不复权收盘 175.84 -> 145.00，假"跌幅" -17.54%
#   另有 2022-06-09 / 2023-06-14 / 2024-06-26 / 2025-05-21 / 2025-09-26 五次现金分红缺口
# A股主板单日涨跌停只有 ±10%，-27.76% 不可能是真实行情。
# 【修复】股价统一改用新浪"前复权(qfq)"接口，成交量不变（已验证 qfq 只调价不调量），
# 指数无除权除息问题，维持原样。修复后 |return_stock| 全部 <= 10%，符合涨跌停约束。

print("1. 正在下载药明康德原始数据（前复权，含开高低收和成交量）...")
time.sleep(2)  # 暂停2秒防卡

# 【已修正】新浪接口 + adjust="qfq" 前复权，消除除权除息缺口
df_stock_raw = ak.stock_zh_a_hist_sina(symbol="sh603259", adjust="qfq")
print("下载成功！原始数据前5行：")
print(df_stock_raw.head())

print("\n2. 正在清洗股票数据...")
# 转换日期格式（防止报错）
df_stock_raw['date'] = pd.to_datetime(df_stock_raw['date'])

# 截取 2020-01-01 到 2025-12-31的数据
df_stock_raw = df_stock_raw[(df_stock_raw['date'] >= '2020-01-01') & (df_stock_raw['date'] <= '2025-12-31')]

# 提取需要的列，并统一改名，加个 _stock 后缀（qfq 下 volume 与不复权完全一致）
stock_df = df_stock_raw[['date', 'open', 'high', 'low', 'close', 'volume']].rename(columns={'open': 'open_stock','high': 'high_stock','low': 'low_stock','close': 'close_stock','volume': 'volume_stock'})

# 按日期升序排序，重置索引
stock_df = stock_df.sort_values('date').reset_index(drop=True)
print("股票数据清洗完毕！当前行数：", len(stock_df))

print("\n3. 正在下载沪深300基准数据...")
time.sleep(2)

# 【已修正】使用最新的新浪指数接口（指数不需要复权）
df_index_raw = ak.index_zh_daily_sina(symbol="sh000300")
df_index_raw['date'] = pd.to_datetime(df_index_raw['date'])

# 提取日期和收盘价，并改名
index_df = df_index_raw[['date', 'close']].rename(columns={'close': 'close_index'})

# 【关键】截取指数的时间和股票一致，否则合并会出错
index_df = index_df[(index_df['date'] >= '2020-01-01') & (index_df['date'] <= '2025-12-31')]

print("正在拼装对齐数据（内连接）...")
# 合并对齐
merged_df = pd.merge(stock_df, index_df, on='date', how='inner')
print("对齐完毕！数据总行数：", len(merged_df))

print("\n4. 正在计算收益率和归一化净值...")

# 计算日收益率（基于前复权收盘价，跨除权日也正确）
merged_df['return_stock'] = merged_df['close_stock'].pct_change()
merged_df['return_index'] = merged_df['close_index'].pct_change()

# 计算归一化净值（以1.0为起点）
merged_df['nav_stock'] = merged_df['close_stock'] / merged_df['close_stock'].iloc[0]
merged_df['nav_index'] = merged_df['close_index'] / merged_df['close_index'].iloc[0]

# 删除第一行的空值(NaN)
merged_df = merged_df.dropna().reset_index(drop=True)

# 【自检】涨跌停约束：主板单日收益率不应超过 ±10%（留一点数据源舍入余量）
bad = merged_df[merged_df['return_stock'].abs() > 0.101]
if len(bad):
    raise ValueError(f"发现超过±10%的可疑收益率，除权修复可能未生效：\n{bad}")
print(f"涨跌停自检通过：|return_stock| 最大 {merged_df['return_stock'].abs().max():.4%}")

print("最终数据前5行：")
print(merged_df.head())

# 保存文件
merged_df.to_csv("clean_data_v2.csv", index=False)
print("\n最终文件已保存为 clean_data_v2.csv（前复权口径）！")
