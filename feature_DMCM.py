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
import models
from bdc_module import BDC

# import spectral
# np.random.seed(1337)
parser = argparse.ArgumentParser(description="Few Shot Visual Recognition")
parser.add_argument("-f", "--feature_dim", type=int, default=160)
parser.add_argument("-c", "--src_input_dim", type=int, default=128)
parser.add_argument("-d", "--tar_input_dim", type=int, default=270)  # PaviaU=103；IP=200，LK=270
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

utils.same_seeds(0)
def _init_():
    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')
    if not os.path.exists('classificationMap'):
        os.makedirs('classificationMap')

_init_()  # 创建文件

# load source domain data set
with open(os.path.join('F:/JSTAR/DataSet/CH',  'Chikusei_imdb_128.pickle'), 'rb') as handle:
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

    data_all = image_data['WHU_Hi_LongKou']   #LK
    label = label_data['WHU_Hi_LongKou_gt_sampled']

    # data_all = image_data['indian_pines_corrected']   #IP
    # label = label_data['indian_pines_gt']

    # data_all = image_data['paviaU']    # UP
    # label = label_data['paviaU_gt']

    gt = label.reshape(np.prod(label.shape[:2]), )  # (207400,)

    data = data_all.reshape(np.prod(data_all.shape[:2]), np.prod(data_all.shape[2:]))  # (207400,103)
    print(data.shape)  #
    data_scaler = preprocessing.scale(data)
    data_scaler = data_scaler.reshape(data_all.shape[0], data_all.shape[1], data_all.shape[2])  # (610,340,103)

    return data_scaler, gt

test_data = 'F:/JSTAR/DataSet/LK/WHU_Hi_LongKou.mat'    #LK
test_label = 'F:/JSTAR/DataSet/LK/WHU_Hi_LongKou_gt_sampled.mat'

# test_data = 'F:/JSTAR/DataSet/IP/indian_pines_corrected.mat'  #IP
# test_label = 'F:/JSTAR/DataSet/IP/indian_pines_gt.mat'

# test_data = 'F:/JSTAR/DataSet/UP/paviaU.mat'     #UP
# test_label = 'F:/JSTAR/DataSet/UP/paviaU_gt.mat'

Data_Band_Scaler, GroundTruth = load_data_ip(test_data, test_label)

# get train_loader and test_loader
def get_train_test_loader(Data_Band_Scaler, GroundTruth, class_num, shot_num_per_class):
    print(Data_Band_Scaler.shape)  # (145, 145, 220)
    [nRow, nColumn, nBand] = Data_Band_Scaler.shape

    '''label start'''
    num_class = int(np.max(GroundTruth))
    data_band_scaler = utils.flip(Data_Band_Scaler)  # (435,435,220)
    gt1 = GroundTruth.reshape(550, 400)  # LK
    # gt1 = GroundTruth.reshape(145, 145)  # IP
    # gt1 = GroundTruth.reshape(610, 340)  #UP
    groundtruth = utils.flip(gt1)  # (435,435)
    del Data_Band_Scaler
    del GroundTruth

    HalfWidth = 4
    G = groundtruth[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth]  # (153,153)
    data = data_band_scaler[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth,
           :]  # (153,153,220)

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

    train_dataset = utils.matcifar(imdb, train=True, d=3, medicinal=0)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=class_num * shot_num_per_class, shuffle=False,
                                               num_workers=0)
    del train_dataset

    test_dataset = utils.matcifar(imdb, train=False, d=3, medicinal=0)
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
        imdb_da_train['data'][:, :, :, iSample] = utils.radiation_noise(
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
    train_datas, train_labels = train_loader.__iter__().next()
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
        self.conv1 = conv3x3x3(in_channels=1, out_channels=8, kernel_size=(3, 3, 3), stride=1, padding=1)
        self.ghost_cheaper3d_1 = GhostModule3D(inp=8, oup=16, relu=True)
        self.conv11 = nn.Conv3d(in_channels=8, out_channels=16, kernel_size=(1, 1, 1), stride=1, padding=0)
        self.bn1 = nn.BatchNorm3d(num_features=16)
        self.Att1 = Att(16)

        self.AP1 = nn.AvgPool3d(kernel_size=(4, 2, 2))

        self.conv2 = conv3x3x3(in_channels=16, out_channels=16, kernel_size=(1, 1, 1), stride=1, padding=0)
        self.ghost_cheaper3d_2 = GhostModule3D(inp=16, oup=32, relu=True)
        self.conv21 = nn.Conv3d(in_channels=16, out_channels=32, kernel_size=(1, 1, 1), stride=1, padding=0)
        self.bn2 = nn.BatchNorm3d(num_features=32)
        self.Att2 = Att(32)

        self.AP2 = nn.AvgPool3d(kernel_size=(4, 2, 2))
        self.projector = nn.Sequential(
            nn.Linear(128, 32),
        )

        self.fc2 = nn.Linear(768, 9)  #LK、UP

        # self.fc2 = nn.Sequential(
        #     nn.Linear(768, 256),
        #     nn.ReLU(True),
        #     nn.Dropout(),
        #     nn.Linear(256, 16)
        # )  #IP
        self.target_mapping = Mapping(TAR_INPUT_DIMENSION, N_DIMENSION)
        self.source_mapping = Mapping(SRC_INPUT_DIMENSION, N_DIMENSION)  # 128->100

    def forward(self, x, domain='source'):
        if domain == 'target':
            x = self.target_mapping(x)  # (45, 100,9,9)
        elif domain == 'source':
            x = self.source_mapping(x)  # (45, 100,9,9)
        x = x.unsqueeze(1)
        x0 = self.conv1(x)  # (-1,8,18,13,13)
        x1 = self.ghost_cheaper3d_1(x0)
        x1 = self.Att1(x1)
        x12 = self.conv11(x0)
        x12 = self.bn1(x12)
        x13 = x1 + x12

        AP1 = self.AP1(x13)

        x2 = self.conv2(AP1)
        x21 = self.ghost_cheaper3d_2(x2)
        x21 = self.Att2(x21)
        x22 = self.conv21(x2)
        x22 = self.bn2(x22)
        x23 = x22 + x21

        AP2 = self.AP2(x23)

        L = AP2.reshape([AP2.shape[0], -1])

        z = self.fc2(L)
        return L, z

class HyperCLR_BDC(nn.Module):
    def __init__(self):
        # 调用Module的初始化
        super(HyperCLR_BDC, self).__init__()

        self.conv1 = conv3x3x3(in_channels=1, out_channels=8, kernel_size=(3, 3, 3), stride=1, padding=1)
        self.ghost_cheaper3d_1 = GhostModule3D(inp=8, oup=16, relu=True)
        self.conv11 = nn.Conv3d(in_channels=8, out_channels=16, kernel_size=(1, 1, 1), stride=1, padding=0)
        self.bn1 = nn.BatchNorm3d(num_features=16)
        self.Att1 = Att(16)

        self.AP1 = nn.AvgPool3d(kernel_size=(4, 1, 1))

        self.conv2 = conv3x3x3(in_channels=16, out_channels=16, kernel_size=(1, 1, 1), stride=1, padding=0)
        self.ghost_cheaper3d_2 = GhostModule3D(inp=16, oup=32, relu=True)
        self.conv21 = nn.Conv3d(in_channels=16, out_channels=32, kernel_size=(1, 1, 1), stride=1, padding=0)
        self.bn2 = nn.BatchNorm3d(num_features=32)
        self.Att2 = Att(32)

        self.AP2 = nn.AvgPool3d(kernel_size=(4, 1, 1))
        self.projector = nn.Sequential(
            nn.Linear(128, 32),
        )

        self.fc2 = nn.Sequential(
            nn.Linear(528, 64),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(64, 9)
        )

        # self.fc2 = nn.Sequential(
        #     nn.Linear(528, 64),
        #     nn.ReLU(True),
        #     nn.Dropout(),
        #     nn.Linear(64, 16)
        # )    #IP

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
        x1 = self.ghost_cheaper3d_1(x0)
        x1 = self.Att1(x1)
        x12 = self.conv11(x0)
        x12 = self.bn1(x12)
        x13 = x1 + x12

        AP1 = self.AP1(x13)

        x2 = self.conv2(AP1)
        x21 = self.ghost_cheaper3d_2(x2)
        x21 = self.Att2(x21)
        x22 = self.conv21(x2)
        x22 = self.bn2(x22)
        x23 = x22 + x21

        AP2 = self.AP2(x23)
        AP3 = AP2.reshape([AP2.shape[0], -1,AP2.shape[3],AP2.shape[4]])
        BDC = self.dcov(AP3)
        BDC = self.dropout(BDC)

        L = BDC.reshape([BDC.shape[0], -1])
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

# run 10 times
nDataSet = 10
acc = np.zeros([nDataSet, 1])
A = np.zeros([nDataSet, CLASS_NUM])
k = np.zeros([nDataSet, 1])
best_predict_all = []
best_acc_all = 0.0
best_G, best_RandPerm, best_Row, best_Column, best_nTrain = None, None, None, None, None
a = 0.5
b = 1

seeds = [1330, 1220, 1336, 1337, 1224, 1236, 1226, 1235, 1233, 1229]

for iDataSet in range(nDataSet):
    # load target domain data for training and testing
    np.random.seed(seeds[iDataSet])
    train_loader, test_loader, target_da_metatrain_data, target_loader, G, RandPerm, Row, Column, nTrain = get_target_dataset(
        Data_Band_Scaler=Data_Band_Scaler, GroundTruth=GroundTruth, class_num=TEST_CLASS_NUM,shot_num_per_class=TEST_LSAMPLE_NUM_PER_CLASS)
    # model
    del target_da_metatrain_data
    del target_loader
    del G

    feature_encoder = HyperCLR()
    feature_encoder_2 = HyperCLR_BDC()
    feature_encoder.apply(weights_init)
    feature_encoder_2.apply(weights_init)
    # 然后使用 torch.load 加载保存的模型参数
    #DMCM
    loaded_state_dict = torch.load("checkpoints/LK/DMCM_feature_encoder_" + "LK_" + str(iDataSet) + "iter_" + str(
        TEST_LSAMPLE_NUM_PER_CLASS) + "shot.pkl")

    # loaded_state_dict = torch.load("checkpoints/IP/DMCM_feature_encoder_" + "IP_" + str(iDataSet) + "iter_" + str(
    #     TEST_LSAMPLE_NUM_PER_CLASS) + "shot.pkl")

    # loaded_state_dict = torch.load("checkpoints/UP/DMCM_feature_encoder_" + "UP_" + str(iDataSet) + "iter_" + str(
    #     TEST_LSAMPLE_NUM_PER_CLASS) + "shot.pkl")

    #DMCM+BDC
    loaded_state_dict_2 = torch.load("checkpoints/LK/DMCM+BDC_feature_encoder_" + "LK_" + str(iDataSet) + "iter_" + str(
        TEST_LSAMPLE_NUM_PER_CLASS) + "shot.pkl")

    # loaded_state_dict_2 = torch.load("checkpoints/IP/DMCM+BDC_feature_encoder_" + "IP_" + str(iDataSet) + "iter_" + str(
    #         TEST_LSAMPLE_NUM_PER_CLASS) + "shot.pkl")

    # loaded_state_dict_2 = torch.load("checkpoints/UP/DMCM+BDC_feature_encoder_" + "UP_" + str(iDataSet) + "iter_" + str(
    #         TEST_LSAMPLE_NUM_PER_CLASS) + "shot.pkl")

    # 最后将加载的参数加载到模型中
    feature_encoder.load_state_dict(loaded_state_dict)
    feature_encoder_2.load_state_dict(loaded_state_dict_2)

    feature_encoder.cuda()
    feature_encoder_2.cuda()

    feature_encoder.eval()
    feature_encoder_2.eval()

    train_datas, train_labels = train_loader.__iter__().__next__()
    train_features, _ = feature_encoder(Variable(train_datas).cuda(), domain='target')
    train_features_2, _ = feature_encoder_2(Variable(train_datas).cuda(), domain='target')

    all_test_features = []
    all_test_labels = []
    all_test_features_2 = []
    all_test_labels_2 = []

    flag = 1
    for test_datas, test_labels in test_loader:
        batch_size = test_labels.shape[0]
        test_features, _ = feature_encoder(Variable(test_datas).cuda(), domain='target')  # (100, 160)
        test_features_2, _ = feature_encoder_2(Variable(test_datas).cuda(), domain='target')  # (100, 160)

        # if flag == 1:
        #     predict_logits, class_representations, class_precision_matrices = MD_distance_test1(train_features,train_labels,test_features)
        #     predict_logits_2, class_representations_2, class_precision_matrices_2 = MD_distance_test1(train_features_2,train_labels,test_features_2)

        all_test_features.append(test_features.detach().cpu())
        all_test_labels.append(test_labels.detach().cpu())
        all_test_features_2.append(test_features_2.detach().cpu())

    # 将列表中的所有 test_features 拼接在一起
    final_test_features = torch.cat(all_test_features, dim=0)
    final_test_labels = torch.cat(all_test_labels, dim=0)
    final_test_features_2 = torch.cat(all_test_features_2, dim=0)

    # 将 final_test_features 从 GPU 移动到 CPU 并转换为 numpy 数组
    final_test_features = final_test_features.numpy()
    final_test_labels = final_test_labels.numpy()
    final_test_features_2 = final_test_features_2.numpy()

    # 保存为.mat 文件
    #DMCM

    data_name = r"feature/LK/data_DMCM_LK_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS,seeds[iDataSet])    #LK
    label_name = r"feature/LK/label_DMCM_LK_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS, seeds[iDataSet])

    # data_name = r"feature/IP/data_DMCM_IP_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS, seeds[iDataSet])     #IP
    # label_name = r"feature/IP/label_DMCM_IP_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS, seeds[iDataSet])

    # data_name = r"feature/UP/data_DMCM_UP_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS, seeds[iDataSet])   #UP
    # label_name = r"feature/UP/label_DMCM_UP_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS, seeds[iDataSet])

    #DDMCM+BDC

    data_name_2 = r"feature/LK/data_DMCM+BDC_LK_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS, seeds[iDataSet])   #LK

    # data_name_2 = r"feature/IP/data_DMCM+BDC_IP_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS, seeds[iDataSet])     #IP

    # data_name_2 = r"feature/UP/data_DMCM+BDC_UP_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS, seeds[iDataSet])   #UP

    #label_name = r"feature/LK/label_DCFS+ADAL_LK_{}shot_{}.mat".format(TEST_LSAMPLE_NUM_PER_CLASS, seeds[iDataSet])

    scipy.io.savemat(data_name, {'DATA': final_test_features})
    scipy.io.savemat(label_name, {'LABEL': final_test_labels})
    scipy.io.savemat(data_name_2, {'DATA': final_test_features_2})


