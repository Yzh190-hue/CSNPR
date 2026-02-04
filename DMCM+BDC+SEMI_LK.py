import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import Sampler
import numpy as np
import os
import math
import argparse
import scipy as sp
import scipy.stats
import pickle
import random
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn import metrics
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn import preprocessing
from sklearn.neighbors import KNeighborsClassifier
from matplotlib import pyplot
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import time
import utils
import utils_2
from bdc_module import BDC
import models

# import spectral
# np.random.seed(1337)

parser = argparse.ArgumentParser(description="Few Shot Visual Recognition")
parser.add_argument("-f", "--feature_dim", type=int, default=160)
parser.add_argument("-c", "--src_input_dim", type=int, default=128)
parser.add_argument("-d", "--tar_input_dim", type=int, default=270)  # PaviaU=103；salinas=204
parser.add_argument("-n", "--n_dim", type=int, default=100)
parser.add_argument("-w", "--class_num", type=int, default=9)
parser.add_argument("-s", "--shot_num_per_class", type=int, default=1)
parser.add_argument("-b", "--query_num_per_class", type=int, default=19)
parser.add_argument("-e", "--episode", type=int, default=10000)
parser.add_argument("-t", "--test_episode", type=int, default=600)
parser.add_argument("-l", "--learning_rate", type=float, default=0.001)
parser.add_argument("-g", "--gpu", type=int, default=0)
parser.add_argument("-u", "--hidden_unit", type=int, default=10)
# target
parser.add_argument("-m", "--test_class_num", type=int, default=9)
parser.add_argument("-z", "--test_lsample_num_per_class", type=int, default=5, help='5 4 3 2 1')

args = parser.parse_args(args=[])

# Hyper Parameters
FEATURE_DIM = args.feature_dim
SRC_INPUT_DIMENSION = args.src_input_dim
TAR_INPUT_DIMENSION = args.tar_input_dim
N_DIMENSION = args.n_dim
CLASS_NUM = args.class_num
SHOT_NUM_PER_CLASS = args.shot_num_per_class
QUERY_NUM_PER_CLASS = args.query_num_per_class
EPISODE = args.episode
TEST_EPISODE = args.test_episode
LEARNING_RATE = args.learning_rate
GPU = args.gpu
HIDDEN_UNIT = args.hidden_unit

# Hyper Parameters in target domain data set
TEST_CLASS_NUM = args.test_class_num  # the number of class
TEST_LSAMPLE_NUM_PER_CLASS = args.test_lsample_num_per_class  # the number of labeled samples per class 5 4 3 2 1

utils.same_seeds(0)

def _init_():
    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')
    if not os.path.exists('classificationMap'):
        os.makedirs('classificationMap')


_init_()  # 创建文件

# load source domain data set
with open(os.path.join('F:/JSTAR/DataSet/CH',  'Chikusei_imdb_128.pickle'), 'rb') as handle:
# with open(os.path.join('F:/JSTAR/DataSet/CH',  'Chikusei_imdb_128_5.pickle'), 'rb') as handle:
    source_imdb = pickle.load(handle)
print(source_imdb.keys())  # dict_keys(['data', 'Labels', 'set'])
print(source_imdb['Labels'])  # (42776,)

# process source domain data set
data_train = source_imdb['data']  # (42776, 9, 9, 103)
labels_train = source_imdb['Labels']  # (42776,)
print(data_train.shape)
print(labels_train.shape)
keys_all_train = sorted(list(set(labels_train)))  # class [0,...,8]
print(keys_all_train)  # [0, 1, 2, 3, 4, 5, 6, 7, 8]
label_encoder_train = {}
for i in range(len(keys_all_train)):
    label_encoder_train[keys_all_train[i]] = i
print(label_encoder_train)

train_set = {}
for class_, path in zip(labels_train, data_train):
    if label_encoder_train[class_] not in train_set:
        train_set[label_encoder_train[class_]] = []
    train_set[label_encoder_train[class_]].append(path)
print(train_set.keys())
data = train_set
del train_set
del keys_all_train
del label_encoder_train

print("Num classes for source domain datasets: " + str(len(data)))  # 9
print(data.keys())  # dict_keys([1, 2, 5, 0, 7, 3, 6, 8, 4])
data = utils.sanity_check(data)  # 200 labels samples per class
print("Num classes of the number of class larger than 200: " + str(len(data)))  # 9

for class_ in data:
    for i in range(len(data[class_])):
        image_transpose = np.transpose(data[class_][i], (2, 0, 1))  # （9,9,103）-> (103,9,9)
        data[class_][i] = image_transpose

# source few-shot classification data
metatrain_data = data
print(len(metatrain_data.keys()), metatrain_data.keys())
del data

# source domain adaptation data
print(source_imdb['data'].shape)  # (42776, 9, 9, 103)
source_imdb['data'] = source_imdb['data'].transpose((1, 2, 3, 0))  #
print(source_imdb['data'].shape)  # (9, 9, 103, 42776)
print(source_imdb['Labels'].shape)  # (42776,)
source_dataset = utils.matcifar(source_imdb, train=True, d=3, medicinal=0)
source_loader = torch.utils.data.DataLoader(source_dataset, batch_size=128, shuffle=True, num_workers=0)
del source_dataset, source_imdb


## target domain data set
# load target domain data set
def load_data_ip(image_file, label_file):
    image_data = sio.loadmat(image_file)
    label_data = sio.loadmat(label_file)
    data_all = image_data['WHU_Hi_LongKou']
    label = label_data['WHU_Hi_LongKou_gt_sampled']
    gt = label.reshape(np.prod(label.shape[:2]), )  # (207400,)

    data = data_all.reshape(np.prod(data_all.shape[:2]), np.prod(data_all.shape[2:]))  # (207400,103)
    print(data.shape)  #
    data_scaler = preprocessing.scale(data)
    data_scaler = data_scaler.reshape(data_all.shape[0], data_all.shape[1], data_all.shape[2])  # (610,340,103)

    return data_scaler, gt

test_data = 'F:/JSTAR/DataSet/LK/WHU_Hi_LongKou.mat'
test_label = 'F:/JSTAR/DataSet/LK/WHU_Hi_LongKou_gt_sampled.mat'
Data_Band_Scaler, GroundTruth = load_data_ip(test_data, test_label)

# get train_loader and test_loader
def get_train_test_loader(Data_Band_Scaler, GroundTruth, class_num, shot_num_per_class):
    print(Data_Band_Scaler.shape)  # (145, 145, 220)
    [nRow, nColumn, nBand] = Data_Band_Scaler.shape

    '''label start'''
    num_class = int(np.max(GroundTruth))
    data_band_scaler = utils.flip(Data_Band_Scaler)  # (435,435,220)
    gt1 = GroundTruth.reshape(550, 400)
    groundtruth = utils.flip(gt1)  # (435,435)
    del Data_Band_Scaler
    del GroundTruth

    HalfWidth = 4
    G = groundtruth[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth]  # (153,153)
    data = data_band_scaler[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth,:]  # (153,153,220)

    [Row, Column] = np.nonzero(G)  # (10249,) (10249,)
    # print(Row)
    del data_band_scaler
    del groundtruth

    nSample = np.size(Row)  # 10249
    print('number of sample', nSample)

    # Sampling samples
    train = {}
    test = {}
    da_train = {}  # Data Augmentation
    m = int(np.max(G))  # 9
    nlabeled = TEST_LSAMPLE_NUM_PER_CLASS
    print('labeled number per class:', nlabeled)
    print((200 - nlabeled) / nlabeled + 1)
    print(math.ceil((200 - nlabeled) / nlabeled) + 1)

    for i in range(m):
        indices = [j for j, x in enumerate(Row.ravel().tolist()) if G[Row[j], Column[j]] == i + 1]
        np.random.shuffle(indices)
        nb_val = shot_num_per_class
        train[i] = indices[:nb_val]
        da_train[i] = []
        for j in range(math.ceil((200 - nlabeled) / nlabeled) + 1):
            da_train[i] += indices[:nb_val]
        test[i] = indices[nb_val:]

    train_indices = []
    test_indices = []
    da_train_indices = []
    for i in range(m):
        train_indices += train[i]
        test_indices += test[i]
        da_train_indices += da_train[i]
    np.random.shuffle(test_indices)

    print('the number of train_indices:', len(train_indices))  # 16*5;520
    print('the number of test_indices:', len(test_indices))  # 10169;9729
    print('the number of train_indices after data argumentation:', len(da_train_indices))  # 520
    print('labeled sample indices:', train_indices)

    nTrain = len(train_indices)
    nTest = len(test_indices)
    da_nTrain = len(da_train_indices)

    imdb = {}
    imdb['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTrain + nTest],
                            dtype=np.float32)  # (9,9,100,n)
    imdb['Labels'] = np.zeros([nTrain + nTest], dtype=np.int64)
    imdb['set'] = np.zeros([nTrain + nTest], dtype=np.int64)

    RandPerm = train_indices + test_indices

    RandPerm = np.array(RandPerm)

    for iSample in range(nTrain + nTest):
        imdb['data'][:, :, :, iSample] = data[
                                         Row[RandPerm[iSample]] - HalfWidth:  Row[RandPerm[iSample]] + HalfWidth + 1,
                                         Column[RandPerm[iSample]] - HalfWidth: Column[RandPerm[iSample]] + HalfWidth + 1,:]
        imdb['Labels'][iSample] = G[Row[RandPerm[iSample]], Column[RandPerm[iSample]]].astype(np.int64)

    imdb['Labels'] = imdb['Labels'] - 1  # 1-16 0-15
    imdb['set'] = np.hstack((np.ones([nTrain]), 3 * np.ones([nTest]))).astype(np.int64)
    print('Data is OK.')

    train_dataset = utils.matcifar_indices(imdb, train=True, d=3, medicinal=0, train_indices= train_indices, test_indices=test_indices)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=class_num * shot_num_per_class, shuffle=False,num_workers=0)
    del train_dataset

    test_dataset = utils.matcifar_indices(imdb, train=False, d=3, medicinal=0,train_indices= train_indices, test_indices=test_indices)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=0)
    del test_dataset
    del imdb

    # Data Augmentation for target domain for training
    imdb_da_train = {}
    imdb_da_train['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, da_nTrain],
                                     dtype=np.float32)  # (9,9,100,n)
    imdb_da_train['Labels'] = np.zeros([da_nTrain], dtype=np.int64)
    imdb_da_train['set'] = np.zeros([da_nTrain], dtype=np.int64)

    da_RandPerm = np.array(da_train_indices)
    for iSample in range(da_nTrain):  # radiation_noise，flip_augmentation
        imdb_da_train['data'][:, :, :, iSample] = utils.flip_augmentation(
            data[Row[da_RandPerm[iSample]] - HalfWidth:  Row[da_RandPerm[iSample]] + HalfWidth + 1,
            Column[da_RandPerm[iSample]] - HalfWidth: Column[da_RandPerm[iSample]] + HalfWidth + 1, :])
        imdb_da_train['Labels'][iSample] = G[Row[da_RandPerm[iSample]], Column[da_RandPerm[iSample]]].astype(np.int64)

    imdb_da_train['Labels'] = imdb_da_train['Labels'] - 1  # 1-16 0-15
    imdb_da_train['set'] = np.ones([da_nTrain]).astype(np.int64)
    print('ok')

    return train_loader, test_loader, imdb_da_train, G, RandPerm, Row, Column, nTrain

def get_target_dataset(Data_Band_Scaler, GroundTruth, class_num, shot_num_per_class):
    train_loader, test_loader, imdb_da_train, G, RandPerm, Row, Column, nTrain = get_train_test_loader(
        Data_Band_Scaler=Data_Band_Scaler, GroundTruth=GroundTruth, \
        class_num=class_num, shot_num_per_class=shot_num_per_class)  # 9 classes and 5 labeled samples per class
    train_datas, train_labels, train_indices = train_loader.__iter__().next()
    print('train labels:', train_labels)  # 80
    print('size of train datas:',
          train_datas.shape)  # size of train datas:torch.Size([80, 220, 9, 9]); torch.Size([45, 103, 9, 9])

    print(imdb_da_train.keys())  # dict_keys(['data', 'Labels', 'set'])
    print(imdb_da_train['data'].shape)  # (9, 9, 220, 3200); (9, 9, 100, 225)
    print(imdb_da_train['Labels'].shape)  # (3200,)
    del Data_Band_Scaler, GroundTruth

    # target data with data augmentation
    target_da_datas = np.transpose(imdb_da_train['data'],
                                   (3, 2, 0, 1))  # (3200, 220, 9, 9);(9,9,100, 1800)->(1800, 100, 9, 9)
    print(target_da_datas.shape)  # (3200, 220, 9, 9)
    target_da_labels = imdb_da_train['Labels']  # (3200,);(1800,)
    print('target data augmentation label:', target_da_labels)

    # metatrain data for few-shot classification
    target_da_train_set = {}
    for class_, path in zip(target_da_labels, target_da_datas):
        if class_ not in target_da_train_set:
            target_da_train_set[class_] = []
        target_da_train_set[class_].append(path)
    target_da_metatrain_data = target_da_train_set
    print(target_da_metatrain_data.keys())

    # target domain : batch samples for domian adaptation
    print(imdb_da_train['data'].shape)  # (9, 9, 220, 3200);(9, 9, 100, 225)
    print(imdb_da_train['Labels'].shape)  # (3200,)
    target_dataset = utils.matcifar(imdb_da_train, train=True, d=3, medicinal=0)
    target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=128, shuffle=True, num_workers=0)
    del target_dataset

    return train_loader, test_loader, target_da_metatrain_data, target_loader, G, RandPerm, Row, Column, nTrain

def update_train_loader(Data_Band_Scaler, G,tra_indices,tes_indices,selected_indices):
    print(Data_Band_Scaler.shape)  # (145, 145, 200)
    [nRow, nColumn, nBand] = Data_Band_Scaler.shape

    data_band_scaler = utils.flip(Data_Band_Scaler)
    '''label start'''
    del Data_Band_Scaler

    HalfWidth = 4
    data = data_band_scaler[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth,:]  # (153,153,220)
    [Row, Column] = np.nonzero(G)  # (10249,) (10249,)
    del data_band_scaler
    # Sampling samples
    train = {}
    test = {}
    da_train = {}  # Data Augmentation
    m = int(np.max(G))  # 9

    keys = tra_indices.keys()
    # 初始化一个一维数组用于存储结果
    nlabeled = np.zeros(len(keys))
    cir_num = np.zeros(len(keys))
    # 计算每个键对应的长度和
    for i, key in enumerate(keys):
        len_tra = len(tra_indices[key])
        len_selected = len(selected_indices[key])
        nlabeled[i] = len_tra + len_selected
        cir_num[i] = math.ceil((200 - nlabeled[i]) / nlabeled[i]) + 1
    #cir_num = math.ceil((200 - len(tra_indices[key])) / len(tra_indices[key])) + 1
    print('labeled number per class:', nlabeled)
    #print(cir_num)


    for i in range(m):
        # 对于每个类别 i，获取对应的样本索引 indices 并随机打乱。
        train[i] = tra_indices[i] + selected_indices[i]
        da_train[i] = []
        train_shuff = train[i]
        random.shuffle(train_shuff)
        for j in range(int(cir_num[i])):
            da_train[i] += train_shuff
            # da_train[i] += train[i]
        test[i] = tes_indices[i]

    train_indices = []
    new_train_labels = []
    test_indices = []
    da_train_indices = []
    new_da_train_labels = []

    # 将各类别的训练、测试和数据增强样本索引合并到相应的列表中，并随机打乱测试样本索引
    for i in range(m):
        train_indices += train[i]
        for num in range (len(train[i])):
            new_train_labels.append(i)
        test_indices += test[i]
        da_train_indices += da_train[i]
        for num in range (len(da_train[i])):
            new_da_train_labels.append(i)

    # print('the number of train_indices:', len(train_indices))  # 16*5;520
    # print('the number of test_indices:', len(test_indices))  # 10169;9729
    # print('the number of train_indices after data argumentation:', len(da_train_indices))  # 520
    # print('labeled sample indices:', train_indices)

    nTrain = len(train_indices)
    nTest = len(test_indices)
    da_nTrain = len(da_train_indices)

    new_train_labels = np.array(new_train_labels)
    new_train_labels = new_train_labels.astype(np.int64)
    new_da_train_labels = np.array(new_da_train_labels)
    new_da_train_labels = new_da_train_labels.astype(np.int64)

    imdb = {}
    imdb['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTrain + nTest],
                            dtype=np.float32)  # (9,9,100,n)
    imdb['Labels'] = np.zeros([nTrain + nTest], dtype=np.int64)
    imdb['set'] = np.zeros([nTrain + nTest], dtype=np.int64)

    RandPerm = train_indices + test_indices

    RandPerm = np.array(RandPerm)
    # 遍历所有样本索引，将对应的样本数据和标签存入 imdb，标签从1-16转换为0-15，设置训练集和测试集标识
    for iSample in range(nTrain + nTest):
        imdb['data'][:, :, :, iSample] = data[
                                         Row[RandPerm[iSample]] - HalfWidth:  Row[RandPerm[iSample]] + HalfWidth + 1,
                                         Column[RandPerm[iSample]] - HalfWidth: Column[RandPerm[iSample]] + HalfWidth + 1,:]
        imdb['Labels'][iSample] = G[Row[RandPerm[iSample]], Column[RandPerm[iSample]]].astype(np.int64)
        # if iSample < nTrain:
        #     imdb['Labels'][iSample] = new_train_labels[iSample]
        # else:
        #     imdb['Labels'][iSample] = G[Row[RandPerm[iSample]], Column[RandPerm[iSample]]].astype(np.int64) - 1

    imdb['Labels'] = imdb['Labels'] - 1  # 1-16 0-15
    imdb['set'] = np.hstack((np.ones([nTrain]), 3 * np.ones([nTest]))).astype(np.int64)
    #print('Data is OK.')

    train_dataset = utils.matcifar_indices(imdb, train=True, d=3, medicinal=0, train_indices=train_indices,test_indices=test_indices)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=nTrain, shuffle=False,num_workers=0)
    del train_dataset

    test_dataset = utils.matcifar_indices(imdb, train=False, d=3, medicinal=0, train_indices=train_indices,test_indices=test_indices)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=0)
    del test_dataset
    del imdb

    # Data Augmentation for target domain for training
    imdb_da_train = {}
    imdb_da_train['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, da_nTrain],
                                     dtype=np.float32)  # (9,9,100,n)
    #imdb_da_train['Labels'] = new_da_train_labels
    imdb_da_train['Labels'] = np.zeros([da_nTrain], dtype=np.int64)
    imdb_da_train['set'] = np.zeros([da_nTrain], dtype=np.int64)

    da_RandPerm = np.array(da_train_indices)
    for iSample in range(da_nTrain):  # radiation_noise，flip_augmentation
        imdb_da_train['data'][:, :, :, iSample] = utils.flip_augmentation(
            data[Row[da_RandPerm[iSample]] - HalfWidth:  Row[da_RandPerm[iSample]] + HalfWidth + 1,
            Column[da_RandPerm[iSample]] - HalfWidth: Column[da_RandPerm[iSample]] + HalfWidth + 1, :])
        imdb_da_train['Labels'][iSample] = G[Row[da_RandPerm[iSample]], Column[da_RandPerm[iSample]]].astype(np.int64)

    imdb_da_train['Labels'] = imdb_da_train['Labels'] - 1  # 1-16 0-15
    imdb_da_train['set'] = np.ones([da_nTrain]).astype(np.int64)
    #print('ok')

    return train_loader, test_loader, imdb_da_train
    #return train_loader

def update_target_dataset(Data_Band_Scaler,G,tra_indices,tes_indices,selected_indices):
    train_loader, test_loader, imdb_da_train = update_train_loader(Data_Band_Scaler, G,tra_indices, tes_indices,selected_indices)  # 9 classes and 5 labeled samples per class
    train_datas, train_labels,train_indices = train_loader.__iter__().next()
    print('train labels:', train_labels)  # 80
    #print('size of train datas:',train_datas.shape)  # size of train datas:torch.Size([80, 220, 9, 9]); torch.Size([45, 103, 9, 9])

    # print(imdb_da_train.keys())  # dict_keys(['data', 'Labels', 'set'])
    # print(imdb_da_train['data'].shape)  # (9, 9, 220, 3200); (9, 9, 100, 225)
    # print(imdb_da_train['Labels'].shape)  # (3200,)
    del Data_Band_Scaler, G

    # target data with data augmentation
    target_da_datas = np.transpose(imdb_da_train['data'],(3, 2, 0, 1))  # (3200, 220, 9, 9);(9,9,100, 1800)->(1800, 100, 9, 9)
    print(target_da_datas.shape)  # (3200, 220, 9, 9)
    target_da_labels = imdb_da_train['Labels']  # (3200,);(1800,)
    #print('target data augmentation label:', target_da_labels)

    # metatrain data for few-shot classification
    # 将元训练集按类划分
    target_da_train_set = {}
    for class_, path in zip(target_da_labels, target_da_datas):
        if class_ not in target_da_train_set:
            target_da_train_set[class_] = []
        target_da_train_set[class_].append(path)
    target_da_metatrain_data = target_da_train_set
    #print(target_da_metatrain_data.keys())
    #
    # target domain : batch samples for domian adaptation
    # print(imdb_da_train['data'].shape)  # (9, 9, 220, 3200);(9, 9, 100, 225)
    # print(imdb_da_train['Labels'].shape)  # (3200,)
    target_dataset = utils.matcifar(imdb_da_train, train=True, d=3, medicinal=0)
    target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=128, shuffle=True, num_workers=0)
    del target_dataset

    return train_loader, target_da_metatrain_data, target_loader


# model
def conv3x3x3(in_channels, out_channels, kernel_size=(51, 3, 3), stride=1, padding=0):
    layer = nn.Sequential(
        nn.Conv3d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                  padding=padding, bias=False),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=False)
    )
    return layer

class Mapping(nn.Module):
    def __init__(self, in_dimension, out_dimension):
        super(Mapping, self).__init__()
        self.preconv = nn.Conv2d(in_dimension, out_dimension, 1, 1, bias=False)
        self.preconv_bn = nn.BatchNorm2d(out_dimension)

    def forward(self, x):
        x = self.preconv(x)
        x = self.preconv_bn(x)
        return x

class Channel_Att(nn.Module):
    def __init__(self, channels, t=16):
        super(Channel_Att, self).__init__()
        self.channels = channels

        self.bn2 = nn.BatchNorm3d(self.channels, affine=True)

    def forward(self, x):
        residual = x

        x = self.bn2(x)
        weight_bn = self.bn2.weight.data.abs() / torch.sum(self.bn2.weight.data.abs())
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        x = torch.mul(weight_bn, x)
        x = x.permute(0, 4, 1, 2, 3).contiguous()

        x = torch.sigmoid(x) * residual  #

        return x

class Att(nn.Module):
    def __init__(self, channels, out_channels=None, no_spatial=True):
        super(Att, self).__init__()
        self.Channel_Att = Channel_Att(channels)

    def forward(self, x):
        x_out1 = self.Channel_Att(x)

        return x_out1

class GhostModule3D(nn.Module):
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, relu=True):
        super(GhostModule3D, self).__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)

        self.primary_conv = nn.Sequential(
            nn.Conv3d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm3d(init_channels),
            nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )

        self.cheap_operation = nn.Sequential(
            nn.Conv3d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False),
            nn.BatchNorm3d(new_channels),
            nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.oup, :, :]

class HyperCLR(nn.Module):
    def __init__(self):
        # 调用Module的初始化
        super(HyperCLR, self).__init__()
        # self.channel=channel
        # self.output_units=output_units
        # self.windowSize=windowSize
        self.conv1 = conv3x3x3(in_channels=1, out_channels=8, kernel_size=(3, 3, 3), stride=1, padding=1)
        self.ghost_cheaper3d_1 = GhostModule3D(inp=8, oup=16, relu=True)
        self.conv11 = nn.Conv3d(in_channels=8, out_channels=16, kernel_size=(1, 1, 1), stride=1, padding=0)
        self.bn1 = nn.BatchNorm3d(num_features=16)
        self.Att1 = Att(16)

        # self.AP1 = nn.AvgPool3d(3, stride=2)
        self.AP1 = nn.AvgPool3d(kernel_size=(4, 1, 1))

        self.conv2 = conv3x3x3(in_channels=16, out_channels=16, kernel_size=(1, 1, 1), stride=1, padding=0)
        self.ghost_cheaper3d_2 = GhostModule3D(inp=16, oup=32, relu=True)
        self.conv21 = nn.Conv3d(in_channels=16, out_channels=32, kernel_size=(1, 1, 1), stride=1, padding=0)
        self.bn2 = nn.BatchNorm3d(num_features=32)
        self.Att2 = Att(32)

        self.AP2 = nn.AvgPool3d(kernel_size=(4, 1, 1))

        # self.conv3 = conv3x3x3(in_channels=32,out_channels=32,kernel_size=(1,1,1),stride=1,padding=0)
        # self.ghost_cheaper3d_3 = GhostModule3D(inp=32,oup=64,relu=True)
        # self.conv31 = nn.Conv3d(in_channels=32, out_channels=64, kernel_size=(1,1,1), stride=1,padding=0)
        # self.bn3 = nn.BatchNorm3d(num_features=64)
        # self.Att3 = Att(64)

        # self.AP3 = nn.AvgPool3d(kernel_size=(3,2,2))

        self.projector = nn.Sequential(
            # nn.Linear(256, 128),
            # nn.ReLU(),
            nn.Linear(128, 32),
        )
        # self.fc=nn.Linear(256,128)
        # self.relu1=nn.ReLU()
        self.fc2 = nn.Sequential(
            nn.Linear(528, 64),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(64, 16)
        )

        self.target_mapping = Mapping(TAR_INPUT_DIMENSION, N_DIMENSION)
        self.source_mapping = Mapping(SRC_INPUT_DIMENSION, N_DIMENSION)  # 128->100

        self.dcov = BDC(is_vec=True, input_dim=[192,9,9], dimension_reduction=32)
        self.dropout = nn.Dropout()

    def forward(self, x, domain='source'):
        if domain == 'target':
            x = self.target_mapping(x)  # (45, 100,9,9)
        elif domain == 'source':
            x = self.source_mapping(x)  # (45, 100,9,9)
        x = x.unsqueeze(1)
        x0 = self.conv1(x)  # (-1,8,18,13,13)
        # x1 = self.Ar1(x0)
        x1 = self.ghost_cheaper3d_1(x0)
        x1 = self.Att1(x1)
        x12 = self.conv11(x0)
        x12 = self.bn1(x12)
        x13 = x1 + x12

        AP1 = self.AP1(x13)

        x2 = self.conv2(AP1)
        # x21 = self.Ar2(x2)
        x21 = self.ghost_cheaper3d_2(x2)
        x21 = self.Att2(x21)
        x22 = self.conv21(x2)
        x22 = self.bn2(x22)
        x23 = x22 + x21

        AP2 = self.AP2(x23)
        AP3 = AP2.reshape([AP2.shape[0], -1,AP2.shape[3],AP2.shape[4]])
        # AP3 = x23.reshape([x23.shape[0], -1, x23.shape[3], x23.shape[4]])
        BDC = self.dcov(AP3)
        BDC = self.dropout(BDC)

        #L = AP2.reshape([AP2.shape[0], -1])
        L = BDC.reshape([BDC.shape[0], -1])

        # h = self.projector(L)
        # c=self.fc(L)
        # c=self.relu1(c)
        z = self.fc2(L)

        return L, z

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.xavier_uniform_(m.weight, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        m.bias.data.zero_()
    elif classname.find('Linear') != -1:

        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            m.bias.data = torch.ones(m.bias.data.size())

crossEntropy = nn.CrossEntropyLoss().cuda()
domain_criterion = nn.BCEWithLogitsLoss().cuda()

def euclidean_metric(a, b):
    n = a.shape[0]
    m = b.shape[0]
    a = a.unsqueeze(1).expand(n, m, -1)
    b = b.unsqueeze(0).expand(n, m, -1)
    logits = -((a - b) ** 2).sum(dim=2)
    return logits

def euclidean_metric_test(a, b_dict):
    n = a.shape[0]
    logits_list = []
    # 遍历字典 b 中的每个键值对
    for label, b in b_dict.items():
        m = b.shape[0]
        # 扩展 a 和 b 以便进行广播
        a_expanded = a.unsqueeze(1).expand(n, m, -1)
        b_expanded = b.unsqueeze(0).expand(n, m, -1)
        # 计算欧几里得距离
        logits = -((a_expanded - b_expanded) ** 2).sum(dim=2)
        # 将计算结果添加到列表中
        logits_list.append(logits)
    # 将所有 logits 拼接成一个矩阵
    logits_matrix = torch.cat(logits_list, dim=1)

    return logits_matrix

def build_class_reps_and_covariance_estimates(context_features, context_labels):
    class_representations = {}
    class_precision_matrices = {}
    task_covariance_estimate = estimate_cov(context_features)
    for c in torch.unique(context_labels):
        # filter out feature vectors which have class c
        class_mask = torch.eq(context_labels, c)
        class_mask_indices = torch.nonzero(class_mask)
        class_features = torch.index_select(context_features, 0, torch.reshape(class_mask_indices, (-1,)).cuda())
        # mean pooling examples to form class means
        class_rep = mean_pooling(class_features)
        # updating the class representations dictionary with the mean pooled representation
        class_representations[c.item()] = class_rep
        """
        Calculating the mixing ratio lambda_k_tau for regularizing the class level estimate with the task level estimate."
        Then using this ratio, to mix the two estimate; further regularizing with the identity matrix to assure invertability, and then
        inverting the resulting matrix, to obtain the regularized precision matrix. This tensor is then saved in the corresponding
        dictionary for use later in infering of the query data points.
        """
        lambda_k_tau = (class_features.size(0) / (class_features.size(0) + 1))
        class_precision_matrices[c.item()] = torch.inverse(
            (lambda_k_tau * estimate_cov(class_features)) + ((1 - lambda_k_tau) * task_covariance_estimate) \
            + torch.eye(class_features.size(1), class_features.size(1)).cuda(0))
    return class_representations, class_precision_matrices

def mean_pooling(x):
    return torch.mean(x, dim=0, keepdim=True)

def estimate_cov(examples, rowvar=False, inplace=False):
    if examples.dim() > 2:
        raise ValueError('m has more than 2 dimensions')
    if examples.dim() < 2:
        examples = examples.view(1, -1)
    if not rowvar and examples.size(0) != 1:
        examples = examples.t()
    factor = 1.0 / (examples.size(1) - 1)
    if inplace:
        examples -= torch.mean(examples, dim=1, keepdim=True)
    else:
        examples = examples - torch.mean(examples, dim=1, keepdim=True)
    examples_t = examples.t()
    return factor * examples.matmul(examples_t).squeeze()

def MD_distance(support_feature, support_labels, query_features):
    NUM_SAMPLES = 1
    class_representations, class_precision_matrices = build_class_reps_and_covariance_estimates(support_feature,
                                                                                                support_labels)

    class_means = torch.stack(list(class_representations.values())).squeeze(1)
    class_precision_matrices = torch.stack(list(class_precision_matrices.values()))

    # grabbing the number of classes and query examples for easier use later in the function
    number_of_classes = class_means.size(0)
    number_of_targets = query_features.size(0)

    repeated_target = query_features.repeat(1, number_of_classes).view(-1, class_means.size(1))
    repeated_class_means = class_means.repeat(number_of_targets, 1)
    repeated_difference = (repeated_class_means - repeated_target)
    repeated_difference = repeated_difference.view(number_of_targets, number_of_classes,
                                                   repeated_difference.size(1)).permute(1, 0, 2)
    first_half = torch.matmul(repeated_difference, class_precision_matrices)
    sample_logits = torch.mul(first_half, repeated_difference).sum(dim=2).transpose(1, 0) * -1

    # return split_first_dim_linear(sample_logits, [NUM_SAMPLES, query_features.shape[0]])
    return sample_logits

def MD_distance_test1(support_feature, support_labels, query_features):
    NUM_SAMPLES = 1
    class_representations, class_precision_matrices = build_class_reps_and_covariance_estimates(support_feature,
                                                                                                support_labels)

    class_means = torch.stack(list(class_representations.values())).squeeze(1)
    class_precision_matrices = torch.stack(list(class_precision_matrices.values()))

    # grabbing the number of classes and query examples for easier use later in the function
    number_of_classes = class_means.size(0)
    number_of_targets = query_features.size(0)

    repeated_target = query_features.repeat(1, number_of_classes).view(-1, class_means.size(1))
    repeated_class_means = class_means.repeat(number_of_targets, 1)
    repeated_difference = (repeated_class_means - repeated_target)
    repeated_difference = repeated_difference.view(number_of_targets, number_of_classes,
                                                   repeated_difference.size(1)).permute(1, 0, 2)
    first_half = torch.matmul(repeated_difference, class_precision_matrices)
    sample_logits = torch.mul(first_half, repeated_difference).sum(dim=2).transpose(1, 0) * -1

    # return split_first_dim_linear(sample_logits, [NUM_SAMPLES, query_features.shape[0]])
    return sample_logits, class_representations, class_precision_matrices

def MD_distance_test2(query_features, class_representations, class_precision_matrices):
    # class_representations, class_precision_matrices = build_class_reps_and_covariance_estimates(support_feature, support_labels)
    #
    class_means = torch.stack(list(class_representations.values())).squeeze(1)
    # class_precision_matrices = torch.stack(list(class_precision_matrices.values()))
    #
    # # grabbing the number of classes and query examples for easier use later in the function
    number_of_classes = class_means.size(0)
    number_of_targets = query_features.size(0)

    repeated_target = query_features.repeat(1, number_of_classes).view(-1, query_features.size(1))
    repeated_class_means = class_means.repeat(number_of_targets, 1)
    repeated_difference = (repeated_class_means - repeated_target)
    repeated_difference = repeated_difference.view(number_of_targets, number_of_classes,
                                                   repeated_difference.size(1)).permute(1, 0, 2)
    first_half = torch.matmul(repeated_difference, class_precision_matrices)
    sample_logits = torch.mul(first_half, repeated_difference).sum(dim=2).transpose(1, 0) * -1

    return sample_logits

class MMD_loss(nn.Module):
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5):
        super(MMD_loss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None
        self.kernel_type = kernel_type

    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0 - total1) ** 2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i)
                          for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp)
                      for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def linear_mmd2(self, f_of_X, f_of_Y):
        loss = 0.0
        delta = f_of_X.float().mean(0) - f_of_Y.float().mean(0)
        loss = delta.dot(delta.T)
        return loss

    def forward(self, source, target):
        if self.kernel_type == 'linear':
            return self.linear_mmd2(source, target)
        elif self.kernel_type == 'rbf':
            batch_size = int(source.size()[0])
            kernels = self.guassian_kernel(
                source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
            with torch.no_grad():
                XX = torch.mean(kernels[:batch_size, :batch_size])
                YY = torch.mean(kernels[batch_size:, batch_size:])
                XY = torch.mean(kernels[:batch_size, batch_size:])
                YX = torch.mean(kernels[batch_size:, :batch_size])
                loss = torch.mean(XX + YY - XY - YX)
            torch.cuda.empty_cache()
            return loss

Adapt_loss = MMD_loss()
# run 10 times
nDataSet = 10
acc = np.zeros([nDataSet, 1])
A = np.zeros([nDataSet, CLASS_NUM])
k = np.zeros([nDataSet, 1])
best_predict_all = []
best_acc_all = 0.0
best_G, best_RandPerm, best_Row, best_Column, best_nTrain = None, None, None, None, None
PATCH = 9

seeds = [1330, 1220, 1336, 1337, 1224, 1236, 1226, 1235, 1233, 1229]
thord = [0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65,0.65, 0.65]
file_name_2 = r"txt/LK/BDC+SEMI_decord_{}shot,thord={}.txt".format(TEST_LSAMPLE_NUM_PER_CLASS,thord[0])
#seeds = [1220, 1330, 1336, 1337, 1224, 1236, 1226, 1235, 1233, 1229]
for iDataSet in range(nDataSet):
    # load target domain data for training and testing
    np.random.seed(seeds[iDataSet])
    train_loader, test_loader, target_da_metatrain_data, target_loader, G, RandPerm, Row, Column, nTrain = get_target_dataset(
        Data_Band_Scaler=Data_Band_Scaler, GroundTruth=GroundTruth, class_num=TEST_CLASS_NUM,
        shot_num_per_class=TEST_LSAMPLE_NUM_PER_CLASS)
    # model
    feature_encoder = HyperCLR()
    feature_encoder.apply(weights_init)
    feature_encoder.cuda()
    feature_encoder.train()
    # optimizer
    feature_encoder_optim = torch.optim.Adam(feature_encoder.parameters(), lr=args.learning_rate)

    print("Training...")

    last_accuracy = 0.0
    best_episdoe = 0
    train_loss = []
    test_acc = []
    running_D_loss, running_F_loss = 0.0, 0.0
    running_label_loss = 0
    total_hit, total_num = 0.0, 0.0
    test_acc_list = []

    source_iter = iter(source_loader)
    target_iter = iter(target_loader)
    len_dataloader = min(len(source_loader), len(target_loader))
    num_compare = [30000, 30000, 30000, 30000, 30000, 30000, 30000, 30000, 30000]
    update_count = 0
    train_start = time.time()
    for episode in range(10000):  # EPISODE = 10000
        # get domain adaptation data from  source domain and target domain
        try:
            source_data, source_label = source_iter.next()
        except Exception as err:
            source_iter = iter(source_loader)
            source_data, source_label = source_iter.next()

        try:
            target_data, target_label = target_iter.next()
        except Exception as err:
            target_iter = iter(target_loader)
            target_data, target_label = target_iter.next()

        # source domain few-shot + domain adaptation
        if episode % 2 == 0:
            '''Few-shot claification for source domain data set'''
            # get few-shot classification samples
            task = utils.Task(metatrain_data, CLASS_NUM, SHOT_NUM_PER_CLASS, QUERY_NUM_PER_CLASS)  # 16， 1，19
            support_dataloader = utils.get_HBKC_data_loader(task, num_per_class=SHOT_NUM_PER_CLASS, split="train",
                                                            shuffle=False)
            query_dataloader = utils.get_HBKC_data_loader(task, num_per_class=QUERY_NUM_PER_CLASS, split="test",
                                                          shuffle=True)

            # sample datas
            supports, support_labels = support_dataloader.__iter__().next()  # (5, 100, 9, 9)
            querys, query_labels = query_dataloader.__iter__().next()  # (75,100,9,9)

            # calculate features
            support_features, support_outputs = feature_encoder(supports.cuda())  # torch.Size([409, 32, 7, 3, 3])
            query_features, query_outputs = feature_encoder(querys.cuda())  # torch.Size([409, 32, 7, 3, 3])
            target_features, target_outputs = feature_encoder(target_data.cuda(),domain='target')  # torch.Size([409, 32, 7, 3, 3])

            # Prototype network
            if SHOT_NUM_PER_CLASS > 1:
                support_proto = support_features.reshape(CLASS_NUM, SHOT_NUM_PER_CLASS, -1).mean(dim=1)  # (9, 160)
            else:
                support_proto = support_features

            # fsl_loss
            # logits = euclidean_metric(query_features, support_proto)
            logits = MD_distance(support_features, support_labels, query_features)

            f_loss = crossEntropy(logits, query_labels.long().cuda())

            logits2 = MD_distance(support_features, support_labels, support_features)
            f_loss2 = crossEntropy(logits2, support_labels.long().cuda())

            '''domain adaptation'''

            outputs_sou = torch.cat((support_outputs, query_outputs), dim=0)
            outputs_tar = target_outputs

            domain_loss = Adapt_loss(outputs_sou, outputs_tar)


            loss = f_loss + f_loss2 + domain_loss  # 0.01

            # Update parameters
            feature_encoder.zero_grad()

            loss.backward()
            feature_encoder_optim.step()

            total_hit += torch.sum(torch.argmax(logits, dim=1).cpu() == query_labels).item()
            total_num += querys.shape[0]
        # target domain few-shot + domain adaptation
        else:
            '''Few-shot classification for target domain data set'''
            # get few-shot classification samples
            task = utils.Task(target_da_metatrain_data, TEST_CLASS_NUM, SHOT_NUM_PER_CLASS,
                              QUERY_NUM_PER_CLASS)  # 5， 1，15
            support_dataloader = utils.get_HBKC_data_loader(task, num_per_class=SHOT_NUM_PER_CLASS, split="train",
                                                            shuffle=False)
            query_dataloader = utils.get_HBKC_data_loader(task, num_per_class=QUERY_NUM_PER_CLASS, split="test",
                                                          shuffle=True)

            # sample datas
            supports, support_labels = support_dataloader.__iter__().next()  # (5, 100, 9, 9)
            querys, query_labels = query_dataloader.__iter__().next()  # (75,100,9,9)

            # calculate features
            support_features, support_outputs = feature_encoder(supports.cuda(),
                                                                domain='target')  # torch.Size([409, 32, 7, 3, 3])
            query_features, query_outputs = feature_encoder(querys.cuda(),
                                                            domain='target')  # torch.Size([409, 32, 7, 3, 3])
            source_features, source_outputs = feature_encoder(source_data.cuda())  # torch.Size([409, 32, 7, 3, 3])

            # Prototype network
            if SHOT_NUM_PER_CLASS > 1:
                support_proto = support_features.reshape(CLASS_NUM, SHOT_NUM_PER_CLASS, -1).mean(dim=1)  # (9, 160)
            else:
                support_proto = support_features

            # fsl_loss
            # logits = euclidean_metric(query_features, support_proto)
            logits = MD_distance(support_features, support_labels, query_features)
            f_loss = crossEntropy(logits, query_labels.long().cuda())

            logits2 = MD_distance(support_features, support_labels, support_features)
            f_loss2 = crossEntropy(logits2, support_labels.long().cuda())

            '''domain adaptation'''
            # features = torch.cat([support_features, query_features, source_features], dim=0)
            outputs_tar = torch.cat((support_outputs, query_outputs), dim=0)
            outputs_sou = source_outputs

            domain_loss = Adapt_loss(outputs_sou, outputs_tar)
            # total_loss = fsl_loss + domain_loss
            loss = f_loss + f_loss2 + domain_loss  # 0.01 0.5=78;0.25=80;0.01=80

            # Update parameters
            feature_encoder.zero_grad()

            loss.backward()
            feature_encoder_optim.step()

            total_hit += torch.sum(torch.argmax(logits, dim=1).cpu() == query_labels).item()
            total_num += querys.shape[0]

        if (episode + 1) % 100 == 0:  # display
            elapsed_time = time.time() - train_start
            train_loss.append(loss.item())
            print('episode {:>3d}:  , fsl loss: {:6.4f}, acc {:6.4f}, loss: {:6.4f}, elapsed time: {:6.4f}'.format(
                episode + 1, \
                f_loss.item(),
                total_hit / total_num,
                loss.item(), elapsed_time))

        if (episode + 1) % 1000 == 0 or episode == 0:
            # test
            print("Testing ...")
            train_end = time.time()
            feature_encoder.eval()
            total_rewards = 0
            counter = 0
            accuracies = []
            predict = np.array([], dtype=np.int64)
            labels = np.array([], dtype=np.int64)

            all_test_features = []
            all_test_datas = []
            all_test_ind = np.array([], dtype=np.int64)
            bat_num = 0

            train_datas, train_labels, train_indices = train_loader.__iter__().next()
            train_features, _ = feature_encoder(Variable(train_datas).cuda(), domain='target')

            flag = 1
            for test_datas, test_labels, test_indices in test_loader:
                batch_size = test_labels.shape[0]

                test_features, _ = feature_encoder(Variable(test_datas).cuda(), domain='target')  # (100, 160)

                if flag == 1:
                    predict_logits, class_representations, class_precision_matrices = MD_distance_test1(train_features,
                                                                                                        train_labels,
                                                                                                        test_features)
                else:
                    predict_logits = MD_distance_test2(test_features, class_representations, class_precision_matrices)

                if bat_num == 0:
                    all_predict_logits = predict_logits.detach().cpu()

                else:
                    all_predict_logits = torch.cat((all_predict_logits, predict_logits.detach().cpu()), dim=0)

                bat_num = bat_num + 1

                predict_labels = torch.argmax(predict_logits, dim=1).cpu()
                test_labels = test_labels.numpy()
                all_test_ind = np.append(all_test_ind, test_indices)

                # test_indices = test_indices.numpy()
                rewards = [1 if predict_labels[j] == test_labels[j] else 0 for j in range(batch_size)]

                total_rewards += np.sum(rewards)
                counter += batch_size

                predict = np.append(predict, predict_labels)
                labels = np.append(labels, test_labels)

                accuracy = total_rewards / 1.0 / counter  #
                accuracies.append(accuracy)
                flag = flag + 1

            test_accuracy = 100. * total_rewards / len(test_loader.dataset)

            print('\t\tAccuracy: {}/{} ({:.2f}%)\n'.format(total_rewards, len(test_loader.dataset),
                                                           100. * total_rewards / len(test_loader.dataset)))

            if (episode + 1) > 988 :
                if test_accuracy > last_accuracy:
                    bat_num = 0
                    flag = 1
                    select_start = time.time()
                    for test_datas, test_labels, test_indices in test_loader:
                        batch_size = test_labels.shape[0]

                        test_features, _ = feature_encoder(Variable(test_datas).cuda(), domain='target')  # (100, 160)

                        if flag == 1:
                            predict_logits, class_representations, class_precision_matrices = MD_distance_test1(
                                train_features,
                                train_labels,
                                test_features)
                        else:
                            predict_logits = MD_distance_test2(test_features, class_representations,
                                                               class_precision_matrices)

                        if bat_num == 0:
                            all_test_features = test_features.detach().cpu()  # 特test_features从 CUDA 移动到 CPU，同时从计算图中分离它以释放 GPU 内存
                            all_test_datas = test_datas
                        else:
                            all_test_features = torch.cat((all_test_features, test_features.detach().cpu()), dim=0)
                            all_test_datas = torch.cat((all_test_datas, test_datas), dim=0)
                        bat_num = bat_num + 1
                        flag = flag + 1
                    select_time = time.time() - select_start
                    print('process time: {:6.4f}'.format(select_time))
                    # ***********************************半监督策略****************************************************

                    top10_test_ind_by_class, top10_test_features_by_class, top10_test_label_by_class, top10_predict_by_class \
                        = utils_2.select_top10(all_test_ind, np.array(all_test_features), np.array(labels),all_predict_logits)

                    del all_test_features
                    del all_predict_logits

                    train_indices_by_class = utils.by_class(np.array(train_indices), np.array(train_labels))
                    test_indices_by_class = utils.by_class(all_test_ind, labels)
                    # thord = [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95]
                    similarity_matrix_by_class = utils.similarity_metric(top10_test_features_by_class)
                    # thord = [0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90]
                    span_tree_by_class = utils.UTSP_mui_layer(similarity_matrix_by_class, thord, 2)
                    selected_labels_by_class_raw = utils.select_label(top10_test_label_by_class, span_tree_by_class)
                    print('selected_labels_raw:', selected_labels_by_class_raw)

                    span_tree_by_class = utils.update_span_tree(train_indices_by_class, top10_test_ind_by_class,span_tree_by_class)
                    print('span_tree_by_class:', span_tree_by_class)

                    selected_datas_by_class = utils.select_sample(top10_test_ind_by_class, span_tree_by_class)
                    selected_labels_by_class = utils.select_label(top10_test_label_by_class, span_tree_by_class)
                    print('selected_labels:', selected_labels_by_class)

                    if (episode + 1) > 3988:
                        print("********************updating loader……*************************")
                        train_loader, target_da_metatrain_data, target_loader = \
                            update_target_dataset(Data_Band_Scaler, G, train_indices_by_class, test_indices_by_class,selected_datas_by_class)
                        #source_iter = iter(source_loader)
                        target_iter = iter(target_loader)

                        with open(file_name_2, 'a') as file:
                            file.write('ndataset: ' + format(iDataSet + 1) + "    episode: " + format(episode + 1))
                            file.write('\n')
                            file.write('selected_labels_raw: ' + format(selected_labels_by_class_raw))
                            file.write('\n')
                            file.write('span_tree_by_class: ' + format(span_tree_by_class))
                            file.write('\n')
                            file.write('selected_labels: ' + format(selected_labels_by_class))
                            file.write('\n')
                            file.write('\n')

                else:
                    if (episode + 1) == 4000:
                        print("********************updating loader……*************************")
                        train_loader, target_da_metatrain_data, target_loader = \
                            update_target_dataset(Data_Band_Scaler, G, train_indices_by_class, test_indices_by_class,selected_datas_by_class)
                        #source_iter = iter(source_loader)
                        target_iter = iter(target_loader)
                        with open(file_name_2, 'a') as file:
                            file.write('ndataset: ' + format(iDataSet + 1) + "    episode: " + format(episode + 1))
                            file.write('\n')
                            file.write('selected_labels_raw: ' + format(selected_labels_by_class_raw))
                            file.write('\n')
                            file.write('span_tree_by_class: ' + format(span_tree_by_class))
                            file.write('\n')
                            file.write('selected_labels: ' + format(selected_labels_by_class))
                            file.write('\n')
                            file.write('\n')

            test_end = time.time()
            # Training mode
            feature_encoder.train()
            if test_accuracy > last_accuracy:
                # save networks
                # torch.save(feature_encoder.state_dict(),
                #            str("checkpoints/LK/DMCM+BDC+SEMI_feature_encoder_" + "LK_" + str(iDataSet) + "PATCH_" + str(PATCH) + "iter_" + str(TEST_LSAMPLE_NUM_PER_CLASS) + "shot.pkl"))
                torch.save(feature_encoder.state_dict(),
                           str("checkpoints/LK/DMCM+BDC+SEMI_feature_encoder_" + "LK_" + str(
                               iDataSet) + "iter_" + str(TEST_LSAMPLE_NUM_PER_CLASS) + "shot_thord={}.pkl".format(thord[0])))
                print("save networks for episode:", episode + 1)
                last_accuracy = test_accuracy
                best_episdoe = episode

                acc[iDataSet] = 100. * total_rewards / len(test_loader.dataset)
                OA = acc
                C = metrics.confusion_matrix(labels, predict)
                A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=np.float)

                k[iDataSet] = metrics.cohen_kappa_score(labels, predict)


            print('best episode:[{}], best accuracy={}'.format(best_episdoe + 1, last_accuracy))
            print(acc)


    if test_accuracy > best_acc_all:
        best_predict_all = predict
        best_G, best_RandPerm, best_Row, best_Column, best_nTrain = G, RandPerm, Row, Column, nTrain
    print('iter:{} best episode:[{}], best accuracy={}'.format(iDataSet, best_episdoe + 1, last_accuracy))
    print('***********************************************************************************')

    # episodes = range(100, len(train_loss) * 100 + 1, 100)
    # plt.plot(episodes, train_loss, label='Training loss', marker='o', linestyle='-')
    # plt.title('Training loss over episodes')
    # plt.xlabel('Episode')
    # plt.ylabel(' Training Loss')
    # plt.grid(True)
    # plt.savefig("training loss/LK/DMCM+BDC+SEMI_lossip_{}_{}_{}.png".format(TEST_LSAMPLE_NUM_PER_CLASS, iDataSet + 1, PATCH))
    # plt.close()

    #################classification map################################

    for ki in range(len(best_predict_all)):
        best_G[best_Row[best_RandPerm[best_nTrain + ki]]][best_Column[best_RandPerm[best_nTrain + ki]]] = predict[ki] + 1

    hsi_pic = np.zeros((best_G.shape[0], best_G.shape[1], 3))
    for p in range(best_G.shape[0]):
        for j in range(best_G.shape[1]):
            if best_G[p][j] == 0:
                hsi_pic[p, j, :] = [0, 0, 0]
            if best_G[p][j] == 1:
                hsi_pic[p, j, :] = [0, 0, 1]
            if best_G[p][j] == 2:
                hsi_pic[p, j, :] = [0, 1, 0]
            if best_G[p][j] == 3:
                hsi_pic[p, j, :] = [0, 1, 1]
            if best_G[p][j] == 4:
                hsi_pic[p, j, :] = [1, 0, 0]
            if best_G[p][j] == 5:
                hsi_pic[p, j, :] = [1, 0, 1]
            if best_G[p][j] == 6:
                hsi_pic[p, j, :] = [1, 1, 0]
            if best_G[p][j] == 7:
                hsi_pic[p, j, :] = [0.5, 0.5, 1]
            if best_G[p][j] == 8:
                hsi_pic[p, j, :] = [0.65, 0.35, 1]
            if best_G[p][j] == 9:
                hsi_pic[p, j, :] = [0.75, 0.5, 0.75]
            if best_G[p][j] == 10:
                hsi_pic[p, j, :] = [0.75, 1, 0.5]
            if best_G[p][j] == 11:
                hsi_pic[p, j, :] = [0.5, 1, 0.65]
            if best_G[p][j] == 12:
                hsi_pic[p, j, :] = [0.65, 0.65, 0]
            if best_G[p][j] == 13:
                hsi_pic[p, j, :] = [0.75, 1, 0.65]
            if best_G[p][j] == 14:
                hsi_pic[p, j, :] = [0, 0, 0.5]
            if best_G[p][j] == 15:
                hsi_pic[p, j, :] = [0, 1, 0.75]
            if best_G[p][j] == 16:
                hsi_pic[p, j, :] = [0.5, 0.75, 1]

    # utils.classification_map(hsi_pic[4:-4, 4:-4, :], best_G[4:-4, 4:-4], 24,
    #                          "classificationMap/LK/DMCM+BDC+SEMI_LK_patch{}_sample{}_{}shot.png".format(PATCH, TEST_LSAMPLE_NUM_PER_CLASS,iDataSet + 1))
    utils.classification_map(hsi_pic[4:-4, 4:-4, :], best_G[4:-4, 4:-4], 24,
                             "classificationMap/LK/DMCM+BDC+SEMI_LK_{}_{}shot_thord={}.png".format(TEST_LSAMPLE_NUM_PER_CLASS, iDataSet + 1, thord[0]))

AA = np.mean(A, 1)

AAMean = np.mean(AA, 0)
AAStd = np.std(AA)

AMean = np.mean(A, 0)
AStd = np.std(A, 0)

OAMean = np.mean(acc)
OAStd = np.std(acc)

kMean = np.mean(k)
kStd = np.std(k)
print("train time per DataSet(s): " + "{:.5f}".format(train_end - train_start))
print("test time per DataSet(s): " + "{:.5f}".format(test_end - train_end))
print("average OA: " + "{:.2f}".format(OAMean) + " +- " + "{:.2f}".format(OAStd))
print("average AA: " + "{:.2f}".format(100 * AAMean) + " +- " + "{:.2f}".format(100 * AAStd))
print("average kappa: " + "{:.4f}".format(100 * kMean) + " +- " + "{:.4f}".format(100 * kStd))
print("accuracy for each class: ")
for i in range(CLASS_NUM):
    print("Class " + str(i) + ": " + "{:.2f}".format(100 * AMean[i]) + " +- " + "{:.2f}".format(100 * AStd[i]))

best_iDataset = 0
for i in range(len(acc)):
    print('{}:{}'.format(i, acc[i]))
    if acc[i] > acc[best_iDataset]:
        best_iDataset = i
print('best acc all={}'.format(acc[best_iDataset]))

# file_name = r"txt/LK/DMCM+BDC+SEMI_LK_{}shot,PATCH={},lr={}.txt".format(TEST_LSAMPLE_NUM_PER_CLASS, PATCH,LEARNING_RATE)
file_name = r"txt/LK/DMCM+BDC+SEMI_LK_{}shot_thord={}.txt".format(TEST_LSAMPLE_NUM_PER_CLASS,thord[0])
with open(file_name, 'w') as x_file:
    x_file.write('train time per DataSet(s): ' + "{:.5f}".format(train_end - train_start))
    x_file.write('\n')
    x_file.write('test time per DataSet(s):' + "{:.5f}".format(test_end - train_end))
    x_file.write('\n')
    x_file.write('average OA:' + "{:.5f}".format(OAMean) + " +- " + "{:.5f}".format(OAStd))
    x_file.write('\n')
    x_file.write('{} average AA:' + "{:.5f}".format(100 * AAMean) + " +- " + "{:.5f}".format(100 * AAStd))
    x_file.write('\n')
    x_file.write('{} average Kapppa:' + "{:.5f}".format(100 * kMean) + " +- " + "{:.5f}".format(100 * kStd))
    x_file.write('\n')
    x_file.write('\n')
    x_file.write('\n')
    for i in range(CLASS_NUM):
        x_file.write("Class {}: {:.2f} ± {:.2f}\n".format(i, 100 * AMean[i], 100 * AStd[i]))
    x_file.write('\n')
    x_file.write('{} Kappa accuracy:' + format(k))
    x_file.write('\n')
    x_file.write('{} Overall accuracy (%):' + format(acc))
    x_file.write('\n')
    x_file.write('{} Average accuracy (%)' + format(A))
    x_file.write('\n')
    x_file.write('\n')
    x_file.write('{} confusion:' + format(C.astype(str)))

