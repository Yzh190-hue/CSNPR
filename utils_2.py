# _*_coding : utf-8_*_
# @Time : 2024/6/27 10:29
# @Author: luopeng
# @File : utils_2
# @Project :DMCM-main
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import Sampler
import numpy as np
import scipy as sp
import scipy.stats
import random
import scipy.io as sio
from sklearn import preprocessing
import matplotlib.pyplot as plt
from tqdm import tqdm
import math
import torch.nn.functional as F
from collections import Counter


def same_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def mean_confidence_interval(data, confidence=0.95):
    a = 1.0*np.array(data)
    n = len(a)
    m, se = np.mean(a), scipy.stats.sem(a)
    h = se * sp.stats.t._ppf((1+confidence)/2., n-1)
    return m,h

from operator import truediv
def AA_andEachClassAccuracy(confusion_matrix):
    counter = confusion_matrix.shape[0]
    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc



import torch.utils.data as data


class matcifar(data.Dataset):
    """`CIFAR10 <https://www.cs.toronto.edu/~kriz/cifar.html>`_ Dataset.
    Args:
        root (string): Root directory of dataset where directory
            ``cifar-10-batches-py`` exists.
        train (bool, optional): If True, creates dataset from training set, otherwise
            creates from test set.
        transform (callable, optional): A function/transform that  takes in an PIL image
            and returns a transformed version. E.g, ``transforms.RandomCrop``
        target_transform (callable, optional): A function/transform that takes in the
            target and transforms it.
        download (bool, optional): If true, downloads the dataset from the internet and
            puts it in root directory. If dataset is already downloaded, it is not
            downloaded again.
    """

    def __init__(self, imdb, train, d, medicinal):

        self.train = train  # training set or test set
        self.imdb = imdb
        self.d = d
        self.x1 = np.argwhere(self.imdb['set'] == 1)
        self.x2 = np.argwhere(self.imdb['set'] == 3)
        self.x1 = self.x1.flatten()
        self.x2 = self.x2.flatten()
        #        if medicinal==4 and d==2:
        #            self.train_data=self.imdb['data'][self.x1,:]
        #            self.train_labels=self.imdb['Labels'][self.x1]
        #            self.test_data=self.imdb['data'][self.x2,:]
        #            self.test_labels=self.imdb['Labels'][self.x2]

        if medicinal == 1:
            self.train_data = self.imdb['data'][self.x1, :, :, :]
            self.train_labels = self.imdb['Labels'][self.x1]
            self.test_data = self.imdb['data'][self.x2, :, :, :]
            self.test_labels = self.imdb['Labels'][self.x2]

        else:
            self.train_data = self.imdb['data'][:, :, :, self.x1]
            self.train_labels = self.imdb['Labels'][self.x1]
            self.test_data = self.imdb['data'][:, :, :, self.x2]
            self.test_labels = self.imdb['Labels'][self.x2]
            if self.d == 3:
                self.train_data = self.train_data.transpose((3, 2, 0, 1))  ##(17, 17, 200, 10249)
                self.test_data = self.test_data.transpose((3, 2, 0, 1))
            else:
                self.train_data = self.train_data.transpose((3, 0, 2, 1))
                self.test_data = self.test_data.transpose((3, 0, 2, 1))

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        if self.train:

            img, target = self.train_data[index], self.train_labels[index]
        else:

            img, target = self.test_data[index], self.test_labels[index]

        return img, target

    def __len__(self):
        if self.train:
            return len(self.train_data)
        else:
            return len(self.test_data)

class matcifar_indices(data.Dataset):

    def __init__(self, imdb, train, d, medicinal,train_indices,test_indices):

        self.train = train  # training set or test set
        self.imdb = imdb
        self.d = d
        self.x1 = np.argwhere(self.imdb['set'] == 1)
        self.x2 = np.argwhere(self.imdb['set'] == 3)
        self.x1 = self.x1.flatten()
        self.x2 = self.x2.flatten()
        self.test_indices = np.array(test_indices)
        self.train_indices = np.array(train_indices)

        if medicinal == 1:
            self.train_data = self.imdb['data'][self.x1, :, :, :]
            self.train_labels = self.imdb['Labels'][self.x1]
            self.test_data = self.imdb['data'][self.x2, :, :, :]
            self.test_labels = self.imdb['Labels'][self.x2]

        else:
            self.train_data = self.imdb['data'][:, :, :, self.x1]
            self.train_labels = self.imdb['Labels'][self.x1]
            self.test_data = self.imdb['data'][:, :, :, self.x2]
            self.test_labels = self.imdb['Labels'][self.x2]
            if self.d == 3:
                self.train_data = self.train_data.transpose((3, 2, 0, 1))  ##(17, 17, 200, 10249)
                self.test_data = self.test_data.transpose((3, 2, 0, 1))
            else:
                self.train_data = self.train_data.transpose((3, 0, 2, 1))
                self.test_data = self.test_data.transpose((3, 0, 2, 1))

    def __getitem__(self, index):
        if self.train:
            img, target , ind = self.train_data[index], self.train_labels[index], self.train_indices[index]
        else:
            img, target , ind = self.test_data[index], self.test_labels[index],self.test_indices[index]

        return img, target , ind

    def __len__(self):
        if self.train:
            return len(self.train_data)
        else:
            return len(self.test_data)

class matcifar_da_train(data.Dataset):
    def __init__(self, imdb, d, medicinal,da_train_indices):

        self.imdb = imdb
        self.d = d
        self.x1 = np.argwhere(self.imdb['set'] == 1)
        self.x1 = self.x1.flatten()
        self.da_train_indices = da_train_indices

        if medicinal == 1:
            self.train_data = self.imdb['data'][self.x1, :, :, :]
            self.train_labels = self.imdb['Labels'][self.x1]

        else:
            self.train_data = self.imdb['data'][:, :, :, self.x1]
            self.train_labels = self.imdb['Labels'][self.x1]
            if self.d == 3:
                self.train_data = self.train_data.transpose((3, 2, 0, 1))  ##(17, 17, 200, 10249)
            else:
                self.train_data = self.train_data.transpose((3, 0, 2, 1))

    def __getitem__(self, index):
        img, target, indices = self.train_data[index], self.train_labels[index], self.da_train_indices[index]
        return img, target, indices

    def __len__(self):
        return len(self.train_data)


def sanity_check(all_set):
    nclass = 0
    nsamples = 0
    all_good = {}
    for class_ in all_set:
        if len(all_set[class_]) >= 200:
            all_good[class_] = all_set[class_][:200]
            nclass += 1
            nsamples += len(all_good[class_])
    print('the number of class:', nclass)
    print('the number of sample:', nsamples)
    return all_good

def flip(data):
    y_4 = np.zeros_like(data)#全0矩阵
    y_1 = y_4
    y_2 = y_4
    first = np.concatenate((y_1, y_2, y_1), axis=1)
    second = np.concatenate((y_4, data, y_4), axis=1)
    third = first
    Data = np.concatenate((first, second, third), axis=0)
    return Data

def load_data(image_file, label_file):
    image_data = sio.loadmat(image_file)
    label_data = sio.loadmat(label_file)

    data_key = image_file.split('/')[-1].split('.')[0]
    label_key = label_file.split('/')[-1].split('.')[0]
    data_all = image_data[data_key]  # dic-> narray , KSC:ndarray(512,217,204)
    GroundTruth = label_data[label_key]

    [nRow, nColumn, nBand] = data_all.shape
    print(data_key, nRow, nColumn, nBand)

    data = data_all.reshape(np.prod(data_all.shape[:2]), np.prod(data_all.shape[2:]))  # (111104,204)
    data_scaler = preprocessing.scale(data)  # (X-X_mean)/X_std,
    Data_Band_Scaler = data_scaler.reshape(data_all.shape[0], data_all.shape[1],data_all.shape[2])

    return Data_Band_Scaler, GroundTruth  # image:(512,217,3),label:(512,217)

def radiation_noise(data, alpha_range=(0.9, 1.1), beta=1/25):
    alpha = np.random.uniform(*alpha_range)
    noise = np.random.normal(loc=0., scale=1.0, size=data.shape)
    return alpha * data + beta * noise

def flip_augmentation(data): # arrays tuple 0:(7, 7, 103) 1=(7, 7)
    horizontal = np.random.random() > 0.5 # True
    vertical = np.random.random() > 0.5 # False
    if horizontal:
        data = np.fliplr(data)
    if vertical:
        data = np.flipud(data)
    return data

class Task(object):

    def __init__(self, data, num_classes, shot_num, query_num):
        self.data = data
        self.num_classes = num_classes
        self.support_num = shot_num
        self.query_num = query_num

        class_folders = sorted(list(data))

        class_list = random.sample(class_folders, self.num_classes)

        labels = np.array(range(len(class_list)))

        labels = dict(zip(class_list, labels))

        samples = dict()

        self.support_datas = []
        self.query_datas = []
        self.support_labels = []
        self.query_labels = []
        for c in class_list:
            temp = self.data[c]  # list
            samples[c] = random.sample(temp, len(temp))
            random.shuffle(samples[c])

            self.support_datas += samples[c][:shot_num]
            self.query_datas += samples[c][shot_num:shot_num + query_num]

            self.support_labels += [labels[c] for i in range(shot_num)]
            self.query_labels += [labels[c] for i in range(query_num)]
            # print(self.support_labels)
            # print(self.query_labels)

class FewShotDataset(Dataset):
    def __init__(self, task, split='train'):
        self.task = task
        self.split = split
        self.image_datas = self.task.support_datas if self.split == 'train' else self.task.query_datas
        self.labels = self.task.support_labels if self.split == 'train' else self.task.query_labels

    def __len__(self):
        return len(self.image_datas)

    def __getitem__(self, idx):
        raise NotImplementedError("This is an abstract class. Subclass this class for your particular dataset.")

class HBKC_dataset(FewShotDataset):
    def __init__(self, *args, **kwargs):
        super(HBKC_dataset, self).__init__(*args, **kwargs)

    def __getitem__(self, idx):
        image = self.image_datas[idx]
        label = self.labels[idx]
        return image, label

# Sampler
class ClassBalancedSampler(Sampler):
    ''' Samples 'num_inst' examples each from 'num_cl' pool of examples of size 'num_per_class' '''
    # 参数：
    #   num_per_class: 每个类的样本数量
    #   num_cl: 类别数量
    #   num_inst：support set或query set中的样本数量
    #   shuffle：样本是否乱序
    def __init__(self, num_per_class, num_cl, num_inst,shuffle=True):
        self.num_per_class = num_per_class
        self.num_cl = num_cl
        self.num_inst = num_inst
        self.shuffle = shuffle

    def __iter__(self):
        # return a single list of indices, assuming that items will be grouped by class
        if self.shuffle:
            batch = [[i+j*self.num_inst for i in torch.randperm(self.num_inst)[:self.num_per_class]] for j in range(self.num_cl)]
        else:
            batch = [[i+j*self.num_inst for i in range(self.num_inst)[:self.num_per_class]] for j in range(self.num_cl)]
        batch = [item for sublist in batch for item in sublist]

        if self.shuffle:
            random.shuffle(batch)
        return iter(batch)

    def __len__(self):
        return 1

# dataloader
def get_HBKC_data_loader(task, num_per_class=1, split='train',shuffle = False):
    # 参数:
    #   task: 当前任务
    #   num_per_class:每个类别的样本数量，与split有关
    #   split：‘train'或‘test'代表support和querya
    #   shuffle：样本是否乱序
    # 输出：
    #   loader
    dataset = HBKC_dataset(task,split=split)

    if split == 'train':
        sampler = ClassBalancedSampler(num_per_class, task.num_classes, task.support_num, shuffle=shuffle) # support set
    else:
        sampler = ClassBalancedSampler(num_per_class, task.num_classes, task.query_num, shuffle=shuffle) # query set

    loader = DataLoader(dataset, batch_size=num_per_class*task.num_classes, sampler=sampler)

    return loader

def classification_map(map, groundTruth, dpi, savePath):

    fig = plt.figure(frameon=False)
    fig.set_size_inches(groundTruth.shape[1]*2.0/dpi, groundTruth.shape[0]*2.0/dpi)

    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    fig.add_axes(ax)

    ax.imshow(map)
    fig.savefig(savePath, dpi = dpi)
    plt.close()

    return 0

#半监督策略

def UTSP(all_similar: dict, threshold: float = 0.8):
    '''
    思想：在类内中，利用相似性和生成树，选出置信度高的样本
    '''
    # 创建一个字典，用于存储每个类别的 span_tree
    span_tree_by_class = {}
    # 遍历每个类别的相似度矩阵
    for label, similar in all_similar.items():

        len_t = len(similar)
        position = torch.arange(0, len_t, dtype=torch.int64)   # 位置信息
        similar = similar - torch.diag_embed(torch.diag(similar))     # 主对角元素取0
        # 只保留相似度大于最大的threshold的部分
        max_similarity = similar.max().max() * threshold
        similar[similar < max_similarity] = 0
        similar[similar >= max_similarity] = 1
        degree = torch.sum(similar, dim=1)
        index_i = torch.argmax(degree)
        span_tree = [index_i.item()]
        span_tree_by_class[label] = span_tree
    return span_tree_by_class

def UTSP_mui_layer(all_similar: torch.Tensor,threshold: list = [] ,num_layer: int = 2):
    '''
    思想：在类内中，利用相似性和生成树，选出置信度高的样本
    '''
    # 创建一个字典，用于存储每个类别的 span_tree
    span_tree_by_class = {}
    # 遍历每个类别的相似度矩阵
    for label, similar in all_similar.items():
        len_t = len(similar)
        print(len_t)
        position = torch.arange(0, len_t, dtype=torch.int64)  # 位置信息
        similar = similar - torch.diag_embed(torch.diag(similar))  # 主对角元素取0
        thre = threshold[label]
        # 只保留相似度大于最大的threshold的部分
        max_similarity = similar.max().max() * thre
        similar[similar < max_similarity] = 0
        # similar[similar >= max_similarity] = 1
        dgree = sum(similar)
        index_i = dgree.argmax()
        span_tree = []
        span_tree.append(index_i.item())
        next_layer = position[similar[index_i, :] > torch.zeros(similar[index_i, :].size(), device=similar.device)].numpy().tolist()
        next_layer = sort_span_tree(similar,index_i,next_layer)
        similar[index_i, :] = 0
        similar[:, index_i] = 0
        # # TODO 搜索层数
        layer = 0
        while sum(sum(similar)) and (len(next_layer) > 0):
            span_tree.extend(next_layer)
            layer += 1
            if layer >= num_layer:
                break
            similar[:, next_layer] = 0
            cur_layer = position[similar[next_layer, :].sum(0) > torch.zeros(similar[next_layer[0], :].size(),
                                                                             device=similar.device)].numpy().tolist()
            similar[next_layer, :] = 0
            # similar[:, next_layer] = 0
            # next_layer = np.setdiff1d(cur_layer, next_layer)
            next_layer = cur_layer
        span_tree_by_class[label] = span_tree
        #span_tree_by_class[label] = list(range(10))
        #span_tree_by_class[label] = [5]
    min_length = min(len(v) for v in span_tree_by_class.values())
    min_length = min(10, min_length)
    sampled_span_tree = {k: v[:min_length] for k, v in span_tree_by_class.items()}

    return sampled_span_tree

def sort_span_tree(similar,index_i,next_layer):
    values = [similar[index_i, index] for index in next_layer]
    sorted_next_layer = [x for _, x in sorted(zip(values, next_layer), reverse=True)]
    return sorted_next_layer

def cosine_similarity(pred1, pred2):
    #pred1 = pred1.cpu().detach().numpy()
    #pred2 = pred2.cpu().detach().numpy()
    sim_matrix = np.dot(pred1.reshape(-1), pred2.reshape(-1)) / \
                 (np.linalg.norm(pred1) * np.linalg.norm(pred2))
    return sim_matrix

def similarity_metric(all_test_datas_by_class):
    similarity_matrix_by_class = {}
    print("acculating  similarity_matrix……")
    # 遍历每个类别的数据
    for label, data_list in all_test_datas_by_class.items():
        # 初始化类别的相似度列表
        similarity_matrix = np.zeros((len(data_list), len(data_list)))
        # 计算当前类别的所有数据之间的相似度
        for i in tqdm(range(len(data_list)), desc=f'Class {label}'):
        #for i in range(len(data_list)):
            for j in range(len(data_list)):
                # 计算数据点i和数据点j之间的相似度
                if i == j:
                    similarity = 0  # 如果是同一个数据点，相似度设为0
                else:
                    similarity = cosine_similarity(data_list[i].reshape(-1), data_list[j].reshape(-1))

                similarity_matrix[i][j] = similarity

            # 将当前类别的相似度矩阵存储到字典中
        similarity_matrix_by_class[label] = torch.tensor(similarity_matrix)
    return similarity_matrix_by_class

def test_class_indices(all_test_datas,all_test_features,all_test_label,predict):
    # 创建两个空字典，一个用于存储按照标签分好的数据，另一个用于存储对应的下标
    data_by_label = {}
    feature_by_label = {}
    label_by_label = {}
    predict_by_label = {}

    # 遍历数据和预测标签，将数据按照标签分好存储在字典中
    for index, (data, feature,t_label,label) in enumerate(zip(all_test_datas,all_test_features,all_test_label,predict)):
        if label not in data_by_label:
            data_by_label[label] = []  # 如果标签还不存在于数据字典中，创建一个新的列表
            feature_by_label[label] = []
            label_by_label[label] = []
            predict_by_label[label] = []  # 如果标签还不存在于下标字典中，创建一个新的列表
        data_by_label[label].append(data)  # 将数据添加到相应标签的数据列表中
        feature_by_label[label].append(feature)
        label_by_label[label].append(t_label)
        predict_by_label[label].append(label)  # 将下标添加到相应标签的下标列表中

    data_by_label = {k: data_by_label[k] for k in sorted(data_by_label)}
    feature_by_label = {k: feature_by_label[k] for k in sorted(feature_by_label)}
    label_by_label = {k: label_by_label[k] for k in sorted(label_by_label)}
    predict_by_label = {k: predict_by_label[k] for k in sorted(predict_by_label)}

    return data_by_label,feature_by_label,label_by_label,predict_by_label

def by_class(all_test_ind,predict):
    # 创建两个空字典，一个用于存储按照标签分好的数据，另一个用于存储对应的下标
    ind_by_label = {}
    label_by_label = {}

    # 遍历数据和预测标签，将数据按照标签分好存储在字典中
    for index, (ind,label) in enumerate(zip(all_test_ind,predict)):
        if label not in label_by_label:
            ind_by_label[label] = []
            label_by_label[label] = []  # 如果标签还不存在于下标字典中，创建一个新的列表
        ind_by_label[label].append(ind)
        label_by_label[label].append(label)  # 将下标添加到相应标签的下标列表中
    ind_by_label = {k: ind_by_label[k] for k in sorted(ind_by_label)}
    label_by_label = {k: label_by_label[k] for k in sorted(label_by_label)}
    return ind_by_label

# def filter_and_sort_logits_with_indices(logits):
#     # 筛选出大于0.2的部分，并记录其索引
#     filtered_indices = [(i, logit) for i, logit in enumerate(logits) if logit > 0.2]
#     # 按照logit值从大到小排序
#     sorted_indices = sorted(filtered_indices, key=lambda x: x[1], reverse=True)
#     # 仅保留索引
#     result = [index for index, logit in sorted_indices]
#     return result[:25]

def filter_and_sort_logits_with_indices(logits,num_per_class):
    # 筛选出大于0.2的部分，并记录其索引
    filtered_indices = [(i, logit) for i, logit in enumerate(logits) if logit > 0.2]
    # 按照logit值从大到小排序
    sorted_indices = sorted(filtered_indices, key=lambda x: x[1], reverse=True)
    # 仅保留索引
    result = [index for index, logit in sorted_indices]

    if num_per_class <=  200:
        n = 20
    elif num_per_class<=10000:
        n = int(num_per_class/10)
    else:
        n = 1000

    return result[:n]

def filter_samples_by_kurtosis(predict_logits_softmax, threshold=0):
    # 计算每个样本的峰度
    kurtosis_values = scipy.stats.kurtosis(predict_logits_softmax, axis=1, fisher= False)
    # 找出峰度大于阈值的样本索引
    indices = np.where(kurtosis_values > threshold)[0]
    # 检查indices的长度，若小于10，则返回predict_logits_softmax的全部索引
    if len(indices) < 5:
        indices_final =  np.arange(predict_logits_softmax.shape[0])
        flag = 1
    else:
        indices_final = indices
        flag = 0
    return indices_final, flag

def select_top10(test_ind, test_features, test_label, predict_logits):

    predict_labels = torch.argmax(predict_logits, dim=1)
    predict_logits_softmax = F.softmax(predict_logits,dim=1)
    predict_logits_softmax = np.array(predict_logits_softmax)
    predict_labels = np.array(predict_labels)

    # 初始化字典来存储每个类的样本及其预测分数
    logits_by_class = {}
    test_features_by_class = {}
    test_label_by_class = {}
    predict_by_class = {}
    test_ind_by_class = {}
    p_by_class = {}     #概率分布

    # 根据predict_labels进行分类并保存对应类的预测分数和数据
    for i, label in enumerate(predict_labels):
        label = label.item()
        # 获取当前样本的预测分数
        logit = predict_logits_softmax[i][label].item()

        if label not in logits_by_class:
            logits_by_class[label] = []
            p_by_class[label] = []
            test_features_by_class[label] = []
            test_label_by_class[label] = []
            predict_by_class[label] = []
            test_ind_by_class[label] = []

        logits_by_class[label].append(logit)
        p_by_class[label].append(predict_logits_softmax[i])
        test_features_by_class[label].append(test_features[i])
        test_label_by_class[label].append(test_label[i])
        test_ind_by_class[label].append(test_ind[i])

    # 初始化存储前十个样本及其对应数据的字典
    top10_p_by_class = {}
    top10_feature_by_class = {}
    top10_label_by_class = {}
    top10_ind_by_class = {}

    # 获取每个类的前十个预测分数及其对应数据
    for class_label in logits_by_class.keys():
        # 获取当前类的预测分数和对应的数据
        logits = logits_by_class[class_label]
        pro = p_by_class[class_label]
        feature = test_features_by_class[class_label]
        t_label = test_label_by_class[class_label]
        ind = test_ind_by_class[class_label]

        # 将预测分数及其索引按分数降序排序
        sorted_indices_1,flag = filter_samples_by_kurtosis(np.array(pro))
        num_per_class = len(sorted_indices_1)
        extract_logits = [logits[idx] for idx in sorted_indices_1]
        if flag == 1:
            filtered_indices = [(i, logit) for i, logit in enumerate(extract_logits)]
            extract_sorted_indices = sorted(filtered_indices, key=lambda x: x[1], reverse=True)
            sorted_indices = [sorted_indices[idx] for idx in extract_sorted_indices]
            sorted_indices = sorted_indices[:25]
        else:
            sorted_indices = filter_and_sort_logits_with_indices(extract_logits,num_per_class)

        #num_select = min(500, num_select)
        top10_indices = sorted_indices
        top10_p = [pro[i] for i in top10_indices]
        top10_feature = [feature[i] for i in top10_indices]
        top10_label = [t_label[i] for i in top10_indices]
        top10_ind = [ind[i] for i in top10_indices]

        # 存储结果
        top10_p_by_class[class_label] = top10_p
        top10_feature_by_class[class_label] = top10_feature
        top10_label_by_class[class_label] = top10_label
        top10_ind_by_class[class_label] = top10_ind

    top10_p_by_class = {k: top10_p_by_class[k] for k in sorted(top10_p_by_class)}
    top10_feature_by_class = {k: top10_feature_by_class[k] for k in sorted(top10_feature_by_class)}
    top10_label_by_class = {k: top10_label_by_class[k] for k in sorted(top10_label_by_class)}
    top10_ind_by_class = {k: top10_ind_by_class[k] for k in sorted(top10_ind_by_class)}


    return top10_ind_by_class, top10_feature_by_class, top10_label_by_class,top10_p_by_class

def select_sample(features_dict, indices_dict):
    extracted_features = {}
    for class_name, indices in indices_dict.items():
        if class_name in features_dict and indices:
            extracted_features[class_name] = [features_dict[class_name][i] for i in indices]
        else:
            extracted_features[class_name] = []

    return extracted_features

def select_label(all_test_features_by_class,span_tree_by_class):
    selected_features_by_class = {}
    for label, indices in span_tree_by_class.items():
        if label in all_test_features_by_class and indices:
            features = all_test_features_by_class[label]
            # indices_tensor = torch.tensor(indices, dtype=torch.long)
            selected_features = [features[i] for i in indices]
            selected_features_by_class[label] = selected_features
        else:
            selected_features_by_class[label] = []

    return selected_features_by_class

def convert_dict_to_array(new_data_by_class):
    # 获取类别数目和每个类的数据样本的维度
    num_classes = len(new_data_by_class)
    sample_shape = next(iter(new_data_by_class.values()))[0].shape
    # 找出每个类中数据样本的最大数量
    max_samples = max(len(data_list) for data_list in new_data_by_class.values())

    # 初始化一个大的数组来存放所有数据
    # 形状：(num_classes, max_samples, *sample_shape)
    array_shape = (num_classes, max_samples) + sample_shape
    data_array = np.zeros(array_shape, dtype=np.float32)

    # 填充数据到大数组中
    for class_idx, (class_label, data_list) in enumerate(new_data_by_class.items()):
        for sample_idx, sample in enumerate(data_list):
            data_array[class_idx, sample_idx] = sample

    return data_array

def convert_to_int64(new_da_train_label):
    # 遍历字典的每个键值对
    for key, value_list in new_da_train_label.items():
        # 将列表中的每个元素转换为 int64
        new_da_train_label[key] = [np.int64(x) for x in value_list]
    return new_da_train_label

def update_da_train(meta_train_data, add_data_by_class, n, n_labeled):
    new_meta_train_data = {}
    new_meta_train_label = {}

    for key in meta_train_data.keys():
        meta_data = meta_train_data[key]
        add_data = add_data_by_class[key]
        merged_data = []
        merged_label = []

        meta_index = 0  # 用于追踪meta_data的位置
        num_added = 0  # 计数已插入的次数

        while num_added < n:
            # 添加 n_labeled - 1 个 meta_data 的数据
            for _ in range(n_labeled):
                if meta_index < len(meta_data):
                    merged_data.append(meta_data[meta_index])
                    merged_label.append(key)
                    meta_index += 1
                else:
                    break

            # 添加一个 add_data 的数据
            value = add_data
            value = flip_augmentation(value)
            for i in range(len(value)):
                merged_data.append(value[i])
                merged_label.append(key)
            num_added += 1

        # 将结果存入新的字典
        new_meta_train_data[key] = merged_data
        new_meta_train_label[key] = merged_label
    new_meta_train_data = convert_dict_to_array(new_meta_train_data)
    new_meta_train_label = convert_dict_to_array(new_meta_train_label)
    new_meta_train_data = new_meta_train_data.reshape(-1,new_meta_train_data.shape[2],new_meta_train_data.shape[3],
                                                      new_meta_train_data.shape[4])
    new_meta_train_label = new_meta_train_label.reshape(-1)

    return new_meta_train_data,new_meta_train_label


def update_span_tree(train_indices_by_class, top10_test_ind_by_class, span_tree_by_class, N):
    updated_span_tree_by_class = {}

    for key in span_tree_by_class:
        if key in top10_test_ind_by_class and key in train_indices_by_class:
            train_data = set(train_indices_by_class[key])  # 转换为集合提高查找效率
            top10_test_indices = top10_test_ind_by_class[key]
            span_tree_indices = span_tree_by_class[key]

            # 保留从top10_test_ind_by_class中读取的数据不在train_indices_by_class对应键的数据列表中的索引
            updated_indices = [index for index in span_tree_indices if top10_test_indices[index] not in train_data]

            # 更新span_tree_by_class
            updated_span_tree_by_class[key] = updated_indices
        else:
            # 如果key不在top10_test_ind_by_class或train_indices_by_class中，保持原来的索引列表
            updated_span_tree_by_class[key] = span_tree_by_class[key]

    # 从更新后的span_tree_by_class每个键中取N个数据
    final_span_tree_by_class = {}
    #N =assign_values_based_on_accuracy(AA)
    N = 1
    print("add_num_by_class: ",N)
    #N = [1,2,2,1,1,1,1,1,1,2,2,1,1,2,1,1]
    for key, indices in updated_span_tree_by_class.items():
        #if not(N[key]) == 0 :
        if not (N) == 0:
            #final_span_tree_by_class[key] = indices[:N[key][0]]  # 取前N个数据
            final_span_tree_by_class[key] = indices[:N]
        else:
            final_span_tree_by_class[key] = []  # 取前N个数据

    return final_span_tree_by_class

def assign_values_based_on_accuracy(AA):
    # 将AA中的数据乘以100
    AA_scaled = AA * 100
    print("AA: ",AA_scaled)
    # 初始化N数组，大小和AA相同
    N = np.zeros_like(AA, dtype=int)
    # 根据规则对N进行赋值
    for i, value in enumerate(AA_scaled):
        if value == 100:
            N[i] = 0
        elif 95 <= value < 100:
            N[i] = 2
        elif 85 <= value < 95:
            N[i] = 3
        elif 75 <= value < 85:
            N[i] = 4
        elif 65 <= value < 75:
            N[i] = 5
        elif 60 <= value < 70:
            N[i] = 6
        else:
            N[i] = 7

    return N


