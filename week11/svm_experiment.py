from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.svm import SVC
from common import X_train, X_val, y, train, val, sample_scaled, sample_row

# 创建线性SVM模型
linear_svm = SVC(kernel="linear", C=1.0)

# 使用与逻辑回归相同的训练数据
linear_svm.fit(X_train, y[train])

print("模型的类别顺序：", linear_svm.classes_)
print("每个类别的支持向量数量：", linear_svm.n_support_)
print("107行的真实标签：", y[sample_row])
print("107行的预测标签：", linear_svm.predict(sample_scaled))
print("107行的决策分数：", linear_svm.decision_function(sample_scaled))

# 创建RBF核SVM模型
rbf_svm = SVC(kernel="rbf", C=1.0, gamma="scale")

# 使用相同的训练特征和标签
rbf_svm.fit(X_train, y[train])

print("RBF模型的类别顺序：", rbf_svm.classes_)
print("RBF每个类别的支持向量数量：", rbf_svm.n_support_)
print("107行的真实标签：", y[sample_row])
print("RBF对107行的预测标签：", rbf_svm.predict(sample_scaled))
print("RBF对107行的决策分数：", rbf_svm.decision_function(sample_scaled))

# 把两个已经训练好的模型放在一起，使用相同方法评价
for name, model in [("Linear SVM", linear_svm), ("RBF SVM", rbf_svm)]:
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


# 分别得到两个模型对验证集的预测
linear_prediction = linear_svm.predict(X_val)
rbf_prediction = rbf_svm.predict(X_val)

# 找出预测错误的样本，并还原成原始行号
linear_wrong_rows = val[linear_prediction != y[val]]
rbf_wrong_rows = val[rbf_prediction != y[val]]

print("线性SVM预测错误的原始行号：", linear_wrong_rows)
print("RBF SVM预测错误的原始行号：", rbf_wrong_rows)

# 找出两个模型给出不同预测的样本
different = linear_prediction != rbf_prediction

print("两个模型预测不同的原始行号：", val[different])
print("这些样本的真实标签：", y[val[different]])
print("线性SVM的预测：", linear_prediction[different])
print("RBF SVM的预测：", rbf_prediction[different])

# 根据训练集和验证集的坐标，确定画图范围
plot_data = np.vstack([X_train, X_val])

x_min = plot_data[:, 0].min() - 0.5
x_max = plot_data[:, 0].max() + 0.5
y_min = plot_data[:, 1].min() - 0.5
y_max = plot_data[:, 1].max() + 0.5

# 横轴和纵轴分别取200个位置
x_values = np.linspace(x_min, x_max, 200)
y_values = np.linspace(y_min, y_max, 200)

# 把横纵坐标组合成网格
xx, yy = np.meshgrid(x_values, y_values)

# 整理成模型能够接收的“每行一个位置、每列一个特征”
grid_points = np.column_stack([xx.ravel(), yy.ravel()])

print("横坐标网格的形状：", xx.shape)
print("纵坐标网格的形状：", yy.shape)
print("待预测网格点的形状：", grid_points.shape)
print("前五个网格点：")
print(grid_points[:5])

# 创建左右两个绘图区，共用坐标范围
fig, axes = plt.subplots(
    1, 2, figsize=(12, 5),
    sharex=True, sharey=True,
)

for ax, name, model in [
    (axes[0], "Linear SVM", linear_svm),
    (axes[1], "RBF SVM", rbf_svm),
]:
    # 预测40000个位置，再恢复为200行、200列
    grid_prediction = model.predict(grid_points).reshape(xx.shape)

    # 用浅色背景表示模型预测的类别区域
    ax.contourf(
        xx, yy, grid_prediction,
        levels=[-0.5, 0.5, 1.5],
        colors=["#dbeafe", "#fee2e2"],
        alpha=0.8,
    )

    # 用真实标签为样本着色
    ax.scatter(
        X_train[:, 0], X_train[:, 1],
        c=y[train], cmap="coolwarm", vmin=0, vmax=1,
        marker="o", s=25, label="Training",
    )
    ax.scatter(
        X_val[:, 0], X_val[:, 1],
        c=y[val], cmap="coolwarm", vmin=0, vmax=1,
        marker="^", edgecolors="black", s=45,
        label="Validation",
    )

    # 标出107行
    ax.scatter(
        sample_scaled[0, 0], sample_scaled[0, 1],
        color="gold", marker="*", s=220,
        edgecolors="black", label="Row 107", zorder=5,
    )

    # 取出当前模型的支持向量坐标
    support_points = model.support_vectors_

    # 用黑色空心圆圈出支持向量
    ax.scatter(
        support_points[:, 0], support_points[:, 1],
        s=110, facecolors="none", edgecolors="black",
        linewidths=1.2, label="Support vectors", zorder=4,
    )

    ax.set_title(name)
    ax.set_xlabel("Alcohol (standardized)")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.legend(fontsize=8)

axes[0].set_ylabel("Proline (standardized)")
fig.suptitle("Background = prediction; point color = true class")
plt.tight_layout()

# 确定保存位置：week11下面的results文件夹
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(parents=True, exist_ok=True)

# 保存当前这张左右对比图
figure_path = output_dir / "svm_comparison.png"
fig.savefig(figure_path, dpi=200, bbox_inches="tight")

print("SVM对比图已保存到：", figure_path)

plt.show()
