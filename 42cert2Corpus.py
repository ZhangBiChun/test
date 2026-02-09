import csv
import pandas as pd
import numpy as np
import os
import glob
from tqdm import tqdm

12345
# --- 配置 ---
LOG_DIR = r'data/r4.2'
INSIDER_DIR = r'data/insider'
OUT_DIR = r'data'
TRAIN_FILE = os.path.join(OUT_DIR, 'THNS24_2010.csv')
TEST_FILE = os.path.join(OUT_DIR, 'THNS24_2011.csv')

ACT_DICT = {'logon': 1, 'logoff': 2, 'http': 3, 'email': 4, 'file': 5, 'connect': 6, 'disconnect': 7}

# def time_convet(timestr, action):
#     try:
#         time_list = timestr.split(":")
#         offset = 60 * int(time_list[0]) + int(time_list[1])
#         return (action - 1) * 1440 + offset + 1
#     except: return None

def time_convet(timestr, action):
    try:
        time_list = timestr.split(":")
        # 1. 提取小时 (0-23)
        hour = int(time_list[0]) 
        # 2. 按照论文基线公式计算：(行为-1) * 24 + 小时 + 1
        # 这样总 Token 范围是 1 到 168
        return (action - 1) * 24 + hour + 1
    except: 
        return None

def main():
    # 1. 提取恶意“用户+日期”黑名单
    print("正在构建恶意行为黑名单...")
    anomaly_keys = set()
    insider_files = glob.glob(os.path.join(INSIDER_DIR, "r4.2-*.csv"))
    for fpath in insider_files:
        with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) > 3:
                    # 恶意汇总表索引：row[2]是日期(01/02/2010), row[3]是用户
                    date_day = row[2].split(" ")[0]
                    anomaly_keys.add((row[3], date_day))
    print(f"识别到 {len(anomaly_keys)} 个恶意 [用户-日期] 组合")

    # 2. 遍历大库，提取全量数据
    data_map = {} # key: (user, date), value: [tokens]
    normal_logs = [os.path.join(LOG_DIR, f) for f in ['logon.csv', 'http.csv', 'email.csv', 'file.csv', 'device.csv']]
    
    print("正在从大库提取完整行为序列...")
    for fpath in normal_logs:
        fname = os.path.basename(fpath).lower()
        with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            next(reader) # 跳过表头
            for row in tqdm(reader, desc=f"读取 {fname}"):
                try:
                    # 原始大库索引：row[1]是日期, row[2]是用户, row[4]是细节
                    date_parts = row[1].split(" ")
                    date_day, date_time, user = date_parts[0], date_parts[1], row[2]
                    
                    if 'logon' in fname: act = 'logon' if 'Logon' in row[4] else 'logoff'
                    elif 'device' in fname: act = 'connect' if 'Connect' in row[4] else 'disconnect'
                    elif 'http' in fname: act = 'http'
                    elif 'email' in fname: act = 'email'
                    elif 'file' in fname: act = 'file'
                    else: continue

                    token = time_convet(date_time, ACT_DICT.get(act, 3))
                    if token:
                        key = (user, date_day)
                        if key not in data_map: data_map[key] = []
                        data_map[key].append(str(token))
                except: continue

    # 3. 标记标签并分类
    print("正在合并标签并切分数据集...")
    train_rows, test_rows = [], []
    anomaly_pool, normal_pool = [], []

    for (user, date), tokens in data_map.items():
        label = 1 if (user, date) in anomaly_keys else 0
        record = [label, date] + tokens
        if label == 1: anomaly_pool.append(record)
        else: normal_pool.append(record)

    # 4. 采样与切分 (2010训练, 2011测试)
    # 保持 10:1 采样
    target_normal_count = len(anomaly_pool) * 10
    if len(normal_pool) > target_normal_count:
        indices = np.random.choice(len(normal_pool), target_normal_count, replace=False)
        normal_pool = [normal_pool[i] for i in indices]

    for row in (anomaly_pool + normal_pool):
        date_str = row[1]
        final_row = [row[0]] + row[2:] # 移除日期列，保留 Label+Tokens
        if '2010' in date_str: train_rows.append(final_row)
        elif '2011' in date_str: test_rows.append(final_row)

    # 5. 保存
    pd.DataFrame(train_rows).to_csv(TRAIN_FILE, index=False, header=False)
    pd.DataFrame(test_rows).to_csv(TEST_FILE, index=False, header=False)
    print(f"完成！训练集: {len(train_rows)} 条, 测试集: {len(test_rows)} 条")

if __name__ == "__main__":
    main()