


import numpy as np
from os import path
import os
import time
import torch
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset,RandomSampler,SequentialSampler,DataLoader
import numpy as np
from sklearn import svm, datasets
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from sklearn import metrics
from sklearn.metrics import f1_score
from importlib import import_module
import argparse
import csv
import random

# import sys
# #sys.path.append('add absolute path')
from utils import *


if __name__=='__main__':
    trainFile=r'data\THNS24_2010.csv'
    testFile=r'data\THNS24_2011.csv'
    model_name = "BiLSTM_Att"   # TextCNN, RCNN, BiLSTM_Att, Transformer,
    num_epoch=20
    SAVE_PATH = r'save_model\/' +model_name+ '.pth'  # 定义模型保存路径
    ###############锁定系统路径########################
    os.chdir(os.path.split(os.path.realpath(__file__))[0])
    print(os.getcwd())
    seed_everything()
    ###################DataLoader##############

    
    train_loader, test_loader, max_token = build_dataloader(trainFile, testFile, 128, 64)
    ########################load Config########################

    x = import_module('model.' + model_name)
    config = x.Config()
    if not torch.cuda.is_available() or torch.version.cuda is None:
        config.device = torch.device("cpu")
    print(model_name+" Config loaded")
    #########################load Model###########################
    
    config.n_vocab = int(max_token) + 5 

    model = x.Model(config).to(config.device) 
    print("Model loaded")
    print(model)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    ########################train############################


            # run.py 改进建议
    best_f1 = 0.0
    last_improve = 0  # 记录上一次 F1 提升的轮次
    patience = 5      # 论文设定的耐受度

    for epoch in range(1, num_epoch + 1):
        train(model, config.device, train_loader, optimizer, epoch)
        current_f1 = test(model, config.device, test_loader)
        
        if current_f1 > best_f1:
            best_f1 = current_f1
            torch.save(model.state_dict(), SAVE_PATH)
            last_improve = epoch  # 只要有提升，就重置计时器
            print(f">>> Best F1 improved! Model saved: {best_f1:.4f}")
        
        # Early Stopping 逻辑
        if epoch - last_improve > patience:
            print(f"--- No improvement for {patience} epochs. Early Stopping at Epoch {epoch} ---")
            break
    ########################test############################
    best_model = x.Model(config).to(config.device)
    best_model.load_state_dict(torch.load(SAVE_PATH))
    testfinal(best_model, config.device,test_loader)

