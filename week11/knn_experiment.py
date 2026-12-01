from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from common import X_train, X_val, y, train, val, sample_scaled, sample_row

# 创建KNN分类器：找最近的3个邻居，每个邻居一票
knn = KNeighborsClassifier(
    n_neighbors=3,
    weights="uniform",
    metric="euclidean",
)

# 保存训练样本的特征和标签，供后面查找邻居
knn.fit(X_train, y[train])

# 预测107行属于哪个类别
sample_prediction = knn.predict(sample_scaled)

print("使用的邻居数量：", knn.n_neighbors)
print("投票方式：", knn.weights)
print("107行的真实标签：", y[sample_row])
print("107行的预测标签：", sample_prediction)

# 查找107行最近的3个训练邻居
distances, positions = knn.kneighbors(sample_scaled)

# 取出这条查询样本对应的邻居信息
neighbor_positions = positions[0]
neighbor_distances = distances[0]

# 将训练集内部的位置，还原成原始数据行号
neighbor_rows = train[neighbor_positions]

print("邻居在训练集中的位置：", neighbor_positions)
print("邻居的原始行号：", neighbor_rows)
print("邻居的真实标签：", y[neighbor_rows])
print("邻居到107行的距离：", neighbor_distances)

# 创建新模型：参考最近的11个邻居，仍然每人一票
knn_11 = KNeighborsClassifier(
    n_neighbors=11,
    weights="uniform",
    metric="euclidean",
)

knn_11.fit(X_train, y[train])

# 找出这11个邻居
distances_11, positions_11 = knn_11.kneighbors(sample_scaled)
neighbor_rows_11 = train[positions_11[0]]
neighbor_labels_11 = y[neighbor_rows_11]

# 统计两个类别分别得到多少票
votes_0 = (neighbor_labels_11 == 0).sum()
votes_1 = (neighbor_labels_11 == 1).sum()

print("11个邻居的原始行号：", neighbor_rows_11)
print("11个邻居的真实标签：", neighbor_labels_11)
print("类别0的票数：", votes_0)
print("类别1的票数：", votes_1)
print("K=11时107行的预测：", knn_11.predict(sample_scaled))

# 仍然找最近的11个邻居，但让更近的邻居影响更大
knn_11_distance = KNeighborsClassifier(
    n_neighbors=11,
    weights="distance",
    metric="euclidean",
)

knn_11_distance.fit(X_train, y[train])

print("距离加权后的预测：", knn_11_distance.predict(sample_scaled))
print("概率对应的类别顺序：", knn_11_distance.classes_)
print("两个类别的加权票数占比：",
      knn_11_distance.predict_proba(sample_scaled))

# 把已经准备好的三个模型放在一起
models = [
    ("K=3, uniform", knn),
    ("K=11, uniform", knn_11),
    ("K=11, distance", knn_11_distance),
]

# 用同一份验证集评价每个模型
for name, model in models:
    val_prediction = model.predict(X_val)

    matrix = confusion_matrix(y[val], val_prediction, labels=[0, 1])
    precision = precision_score(y[val], val_prediction, zero_division=0)
    recall = recall_score(y[val], val_prediction, zero_division=0)
    f1 = f1_score(y[val], val_prediction, zero_division=0)

    print(f"{name} 的验证集混淆矩阵：")
    print(matrix)
    print(
        f"Precision={precision:.4f}，"
        f"Recall={recall:.4f}，"
        f"F1={f1:.4f}"
    )


# 根据训练集和验证集，确定画图范围
plot_data = np.vstack([X_train, X_val])

x_min = plot_data[:, 0].min() - 0.5
x_max = plot_data[:, 0].max() + 0.5
y_min = plot_data[:, 1].min() - 0.5
y_max = plot_data[:, 1].max() + 0.5

# 横轴、纵轴各取200个位置，组合成网格
x_values = np.linspace(x_min, x_max, 200)
y_values = np.linspace(y_min, y_max, 200)
xx, yy = np.meshgrid(x_values, y_values)

# 每行放一个位置的两个坐标，供模型预测
grid_points = np.column_stack([xx.ravel(), yy.ravel()])

print("网格的形状：", xx.shape)
print("待预测坐标表的形状：", grid_points.shape)

# 创建三个并排的绘图区
fig, axes = plt.subplots(
    1, 3, figsize=(16, 5),
    sharex=True, sharey=True,
)

# models是前面评价指标时创建的三个模型列表
for ax, (name, model) in zip(axes, models):
    # 让当前模型预测所有网格位置
    grid_prediction = model.predict(grid_points).reshape(xx.shape)

    # 用背景颜色表示预测类别
    ax.contourf(
        xx, yy, grid_prediction,
        levels=[-0.5, 0.5, 1.5],
        colors=["#dbeafe", "#fee2e2"],
        alpha=0.8,
    )

    # 画训练样本，点的颜色表示真实类别
    ax.scatter(
        X_train[:, 0], X_train[:, 1],
        c=y[train], cmap="coolwarm", vmin=0, vmax=1,
        marker="o", s=25, label="Training",
    )

    # 画验证样本
    ax.scatter(
        X_val[:, 0], X_val[:, 1],
        c=y[val], cmap="coolwarm", vmin=0, vmax=1,
        marker="^", edgecolors="black", s=45,
        label="Validation",
    )

    # 用星形突出显示107行
    ax.scatter(
        sample_scaled[0, 0], sample_scaled[0, 1],
        color="gold", marker="*", s=220,
        edgecolors="black", label="Row 107", zorder=5,
    )

    ax.set_title(name)
    ax.set_xlabel("Alcohol (standardized)")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.legend(fontsize=8)

axes[0].set_ylabel("Proline (standardized)")
fig.suptitle("Background = prediction; point color = true class")

plt.tight_layout()

# 确定图片保存位置
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(parents=True, exist_ok=True)

# 保存包含三个绘图区的整张画布
figure_path = output_dir / "knn_comparison.png"
fig.savefig(figure_path, dpi=200, bbox_inches="tight")

print("KNN对比图已保存到：", figure_path)

plt.show()
