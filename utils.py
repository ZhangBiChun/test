import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset,RandomSampler,SequentialSampler,DataLoader
from keras.preprocessing.sequence import pad_sequences
from keras.datasets import imdb
import numpy as np
import csv
import matplotlib.pyplot as plt
from sklearn import svm, datasets
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
import gensim
from gensim.models import Word2Vec
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn import metrics
import os
import random


# 权重初始化，默认xavier
def init_network(model, method='xavier', exclude='embedding', seed=123):
    for name, w in model.named_parameters():
        if exclude not in name:
            if 'weight' in name:
                if method == 'xavier':
                    nn.init.xavier_normal_(w)
                elif method == 'kaiming':
                    nn.init.kaiming_normal_(w)
                else:
                    nn.init.normal_(w)
            elif 'bias' in name:
                nn.init.constant_(w, 0)
            else:
                pass

#锁定随机种子，保证实验结果
def seed_everything(seed=1234):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


#加载数据
def load_certData(train_path, test_path):
    def read_csv_data(path):
        x, y = [], []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if not row: continue
                # 第一列是标签 (0 或 1)
                y.append(int(row[0]))
                # 后面是行为 Token 序列，过滤掉空字段并处理可能的浮点数字符串
                line = [int(float(i)) for i in row[1:] if i.strip() != '']
                x.append(line)
        return x, y

    train_x, train_y = read_csv_data(train_path)
    test_x, test_y = read_csv_data(test_path)
    return (train_x, train_y), (test_x, test_y)
#构建数据加载器
def build_dataloader(train_path,test_path,max_len=65,batch_size=256):
    MAX_LEN = max_len  # 65覆盖max length 97%的数据
    BATCH_SIZE = batch_size

    # 借助Keras加载imdb数据集
    (x_train, y_train), (x_test, y_test) = load_certData(train_path,test_path)
    print(x_test)
    x_train = pad_sequences(x_train, maxlen=MAX_LEN, padding="post", truncating="post")
    x_test = pad_sequences(x_test, maxlen=MAX_LEN, padding="post", truncating="post")
    print(x_train.shape, x_test.shape)

    # 转化为TensorDataset
    train_data = TensorDataset(torch.LongTensor(x_train), torch.LongTensor(y_train))
    test_data = TensorDataset(torch.LongTensor(x_test), torch.LongTensor(y_test))

    # 转化为 DataLoader
    train_sampler = RandomSampler(train_data)
    train_loader = DataLoader(train_data, sampler=train_sampler, batch_size=BATCH_SIZE)

    test_sampler = SequentialSampler(test_data)
    test_loader = DataLoader(test_data, sampler=test_sampler, batch_size=BATCH_SIZE)
    # 1. 加载数据
    (x_train_raw, y_train), (x_test_raw, y_test) = load_certData(train_path, test_path)
    
    # 2. 计算所有数据中的最大 Token 编号 (对齐论文时间语义表征)
    # 必须在 Padding 之前计算原始序列中的最大值
    all_tokens = [t for seq in x_train_raw + x_test_raw for t in seq]
    max_token = max(all_tokens) if all_tokens else 0
    # 必须返回 3 个值
    return train_loader, test_loader, max_token



def train(model, DEVICE, train_loader, optimizer, epoch):
    model.train()
    # 核心修改：手动指定类别权重。
    # 既然正常样本(0)是恶意样本(1)的10倍，我们就给类别1设置10倍的惩罚权重。
    weights = torch.tensor([1.0, 10.0]).to(DEVICE)
    
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        y_ = model(x)
        
        # 修改点：使用带权重的交叉熵
        loss = F.cross_entropy(y_, y, weight=weights) 
        
        loss.backward()
        optimizer.step()
        if (batch_idx + 1) % 10 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(x), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))

def test(model, DEVICE, test_loader):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            y_ = model(x)
            pred = y_.max(1, keepdim=True)[1]
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    
    # 计算 F1 分数 (指定 pos_label=1 针对异常类)
    f1 = f1_score(all_labels, all_preds, average='binary')
    acc = metrics.accuracy_score(all_labels, all_preds)
    print(f'\nTest set: Acc: {acc:.4f}, F1: {f1:.4f}')
    return f1 # 改为返回 f1

def testfinal(model, DEVICE, test_loader):  # 测试模型
    pre_list = []
    y_list = []

    model.eval()
    criterion = nn.CrossEntropyLoss(reduction='sum')  # 累加loss
    test_loss = 0.0
    acc = 0
    for batch_idx, (x, y) in enumerate(test_loader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.no_grad():
            y_ = model(x)
        test_loss += criterion(y_, y)
        pred = y_.max(-1, keepdim=True)[1]  # .max() 2输出，分别为最大值和最大值的index
        acc += pred.eq(y.view_as(pred)).sum().item()  # 记得加item()
       # for i in y.cuda().data.cpu().numpy():
       #     y_list.append(i)
       # for i in pred.cuda().data.cpu().numpy():
       #     pre_list.append(i)
        
        for i in y.cpu().data.numpy():
            y_list.append(i)
        for i in pred.cpu().data.numpy():
            pre_list.append(i)
    #############P,R,F1#####################
    print(classification_report(y_list, pre_list, labels=None,
                                target_names=None, sample_weight=None, digits=2))
    #############混淆矩阵####################
    confusion = metrics.confusion_matrix(y_list, pre_list)
    print(confusion)
    test_loss /= len(test_loader.dataset)
    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)'.format(
        test_loss, acc, len(test_loader.dataset),
        100. * acc / len(test_loader.dataset)))
    return acc / len(test_loader.dataset)