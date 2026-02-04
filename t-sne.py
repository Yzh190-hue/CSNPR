import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

seeds = [1330, 1220, 1336, 1337, 1224, 1236, 1226, 1235, 1233, 1229]
nDataSet = 10
for iDataSet in range(nDataSet):
    # 加载.mat文件
    data_dcfsl = sio.loadmat('feature/LK/data_DMCM_LK_5shot_{}.mat'.format(seeds[iDataSet]))
    data_ADA = sio.loadmat('feature/LK/data_DMCM+BDC_LK_5shot_{}.mat'.format(seeds[iDataSet]))
    label_dcfsl = sio.loadmat('feature/LK/label_DMCM_LK_5shot_{}.mat'.format(seeds[iDataSet]))

    # data_dcfsl = sio.loadmat('feature/IP/data_DMCM_IP_5shot_{}.mat'.format(seeds[iDataSet]))
    # data_ADA = sio.loadmat('feature/IP/data_DMCM+BDC_IP_5shot_{}.mat'.format(seeds[iDataSet]))
    # label_dcfsl = sio.loadmat('feature/IP/label_DMCM_IP_5shot_{}.mat'.format(seeds[iDataSet]))


    # data_dcfsl = sio.loadmat('feature/UP/data_DMCM_UP_5shot_{}.mat'.format(seeds[iDataSet]))
    # data_ADA = sio.loadmat('feature/UP/data_DMCM+BDC_UP_5shot_{}.mat'.format(seeds[iDataSet]))
    # label_dcfsl = sio.loadmat('feature/UP/label_DMCM_UP_5shot_{}.mat'.format(seeds[iDataSet]))


    # 从字典中提取特征矩阵和标签
    test_features_dcfsl = data_dcfsl['DATA']
    test_features_ADA = data_ADA['DATA']
    data_labels_dcfsl = label_dcfsl['LABEL']
    data_labels_dcfsl = data_labels_dcfsl.transpose(1, 0)
    # data_labels_ADA = label_ADA['LABEL']
    # data_labels_ADA = data_labels_ADA.transpose(1, 0)
    # test_labels_all = data_labels['WHU_Hi_LongKou_gt_sampled'].flatten()  # 标签为一维数组

    # 检查数据形状是否正确
    print(f"DMCM data shape: {test_features_dcfsl.shape}")  # (10169, 160)
    print(f"DMCM+BDC data shape: {test_features_ADA.shape}")
    print(f"DMCM Labels shape: {data_labels_dcfsl.shape}")


    # 将 (10169, 200, 9, 9) 的数据展平为 (10169, 16200)
    # test_features_all_raw_flatten = test_features_dcfsl.reshape(30677, -1)
    # print(f"Flattened raw data shape: {test_features_all_raw_flatten.shape}")  # (10169, 16200)

    # 使用t-SNE进行降维，显式指定初始化方式为 'pca' 或 'random'
    tsne = TSNE(n_components=2, random_state=42, init='pca')  # 或者使用 init='random'

    # 对展平后的原始数据和处理后的数据分别进行t-SNE降维
    tsne_dcfsl = tsne.fit_transform(test_features_dcfsl)
    tsne_ADA = tsne.fit_transform(test_features_ADA)

    # 使用散点图，根据标签着色
    unique_labels = np.unique(data_labels_dcfsl)
    # 自定义颜色列表，每种颜色用RGB表示，范围为[0, 1]
    custom_colors = [
        '#FF0060',
        '#EE6515',
        '#FFBF00',
        '#DEFB15',
        '#84FF03',
        '#1FFF00',
        '#05F283',
        '#80FCFC',
        '#15F7F6',
        '#009FFD',
        '#0441FC',
        '#CBB5FF',
        '#8E11FF',
        '#FF4AA1',
        '#CE1FA2',
        '#F00605'
    ]
    colors = plt.cm.get_cmap('tab20', len(unique_labels))  # 使用 'tab10' 调色盘

    save_dcfsl = r"t-sne/LK/TSNE_DMCM_LK_{}.png".format(seeds[iDataSet])
    save_ADA = r"t-sne/LK/TSNE_DMCM+BDC_LK_{}.png".format(seeds[iDataSet])

    # save_dcfsl = r"t-sne/IP/TSNE_DMCM_IP_{}.png".format(seeds[iDataSet])
    # save_ADA = r"t-sne/IP/TSNE_DMCM+BDC_IP_{}.png".format(seeds[iDataSet])

    # save_dcfsl = r"t-sne/UP/TSNE_DMCM_UP_{}.png".format(seeds[iDataSet])
    # save_ADA = r"t-sne/UP/TSNE_DMCM+BDC_UP_{}.png".format(seeds[iDataSet])

    # 原始数据的t-SNE结果
    plt.figure(figsize=(6, 6))
    for i, label in enumerate(unique_labels):
        indices = np.where(data_labels_dcfsl == label)
        plt.scatter(tsne_dcfsl[indices, 0], tsne_dcfsl[indices, 1], s=10, color=colors(i), label=f' {label + 1}')
    plt.legend(loc='lower right', fontsize=7)
    plt.tick_params(labelleft=False, labelbottom=False)
    plt.grid(True, linewidth=0.7, alpha=0.7)
    plt.subplots_adjust(top=0.98, bottom=0.02, right=0.98, left=0.02, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(save_dcfsl,dpi=600)
    # plt.show()

    # 处理后数据的t-SNE结果
    # plt.subplot(1, 2, 2)
    plt.figure(figsize=(6, 6))
    for i, label in enumerate(unique_labels):
        indices = np.where(data_labels_dcfsl == label)
        plt.scatter(tsne_ADA[indices, 0], tsne_ADA[indices, 1], s=10, color=colors(i), label=f'{label + 1}')
    plt.legend(loc='lower right', fontsize=7)
    plt.tick_params(labelleft=False, labelbottom=False)
    plt.grid(True, linewidth=0.7, alpha=0.7)
    plt.subplots_adjust(top=0.98, bottom=0.02, right=0.98, left=0.02, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(save_ADA, dpi=600)
    # plt.show()


# # 创建一个包含两个子图的图
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
# # 原始数据的 t-SNE 结果
# for i, label in enumerate(unique_labels):
#     indices = np.where(data_labels_dcfsl == label)
#     ax1.scatter(tsne_dcfsl[indices, 0], tsne_dcfsl[indices, 1], s=10, color=colors(i), label=f' {label}')
# ax1.legend(loc='lower right', fontsize=7)
# ax1.tick_params(labelleft=False, labelbottom=False)
# ax1.grid(True, linewidth=0.7, alpha=0.7)
# ax1.set_title('DCFSL Data t-SNE Result')
# ax1.set_xlim(ax1.get_xlim())
# ax1.set_ylim(ax1.get_ylim())
#
# # 处理后数据的 t-SNE 结果
# for i, label in enumerate(unique_labels):
#     indices = np.where(data_labels_dcfsl == label)
#     ax2.scatter(tsne_ADA[indices, 0], tsne_ADA[indices, 1], s=10, color=colors(i), label=f'{label}')
# ax2.legend(loc='lower right', fontsize=7)
# ax2.tick_params(labelleft=False, labelbottom=False)
# ax2.grid(True, linewidth=0.7, alpha=0.7)
# ax2.set_title('DCFSL+ADA Data t-SNE Result')
# ax2.set_xlim(ax2.get_xlim())
# ax2.set_ylim(ax2.get_ylim())
#
# # 调整子图布局
# plt.subplots_adjust(top=0.9, bottom=0.1, right=0.9, left=0.1, hspace=0.2, wspace=0.2)
# plt.show()