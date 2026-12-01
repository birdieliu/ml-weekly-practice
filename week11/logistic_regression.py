from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix
from sklearn.linear_model import LogisticRegression
from common import X_train, X_val, y, train, val, sample_scaled, sample_row

print("逻辑回归实验：数据读取成功")
print("训练特征的形状：", X_train.shape)
print("训练标签的形状：", y[train].shape)
print("验证特征的形状：", X_val.shape)
print("验证标签的形状：", y[val].shape)
print("追踪样本的原始行号：", sample_row)

# 创建逻辑回归模型，最多允许进行1000次迭代
model = LogisticRegression(max_iter=1000)

# 用训练特征和对应的真实标签训练模型
model.fit(X_train, y[train])

print("模型的类别顺序：", model.classes_)
print("两个特征的权重：", model.coef_)
print("偏置：", model.intercept_)
print("实际迭代次数：", model.n_iter_)

# 计算107行样本的线性分数
sample_score = model.decision_function(sample_scaled)

# 计算它属于两个类别的预测概率
sample_probabilities = model.predict_proba(sample_scaled)

print("107行的线性分数：", sample_score)
print("概率对应的类别顺序：", model.classes_)
print("107行的两个类别概率：", sample_probabilities)

# 第0行是这条样本，第1列对应类别1
sample_p1 = sample_probabilities[0, 1]
print("107行属于类别1的预测概率：", sample_p1)

# 对同一个预测概率，使用两个不同的分类阈值
for threshold in [0.5, 0.3]:
    sample_prediction = int(sample_p1 >= threshold)

    print(
        f"阈值={threshold:.1f}，"
        f"类别1概率={sample_p1:.4f}，"
        f"预测标签={sample_prediction}，"
        f"真实标签={y[sample_row]}"
    )


# 一次性计算24条验证样本属于类别1的概率
val_p1 = model.predict_proba(X_val)[:, 1]

# 分别使用两个阈值，统计验证集上的分类结果
for threshold in [0.5, 0.3]:
    val_prediction = (val_p1 >= threshold).astype(int)

    matrix = confusion_matrix(
        y[val],
        val_prediction,
        labels=[0, 1],
    )

    print(f"阈值={threshold:.1f} 的混淆矩阵：")
    print(matrix)


# 用相同的验证集，计算两个阈值对应的指标
for threshold in [0.5, 0.3]:
    val_prediction = (val_p1 >= threshold).astype(int)

    precision = precision_score(y[val], val_prediction, zero_division=0)
    recall = recall_score(y[val], val_prediction, zero_division=0)
    f1 = f1_score(y[val], val_prediction, zero_division=0)

    print(
        f"阈值={threshold:.1f}："
        f"Precision={precision:.4f}，"
        f"Recall={recall:.4f}，"
        f"F1={f1:.4f}"
    )


# 创建画布和坐标区域
fig, ax = plt.subplots(figsize=(8, 6))

# 画训练样本：圆点
ax.scatter(
    X_train[:, 0], X_train[:, 1],
    c=y[train], cmap="coolwarm", vmin=0, vmax=1,
    marker="o", label="Training",
)

# 画验证样本：三角形
ax.scatter(
    X_val[:, 0], X_val[:, 1],
    c=y[val], cmap="coolwarm", vmin=0, vmax=1,
    marker="^", edgecolors="black", label="Validation",
)

# 用星形标出107行样本
ax.scatter(
    sample_scaled[0, 0], sample_scaled[0, 1],
    color="gold", marker="*", s=250,
    edgecolors="black", label="Row 107", zorder=5,
)

ax.set_xlabel("Alcohol (standardized)")
ax.set_ylabel("Proline (standardized)")
ax.set_title("Wine samples: blue = class 0, red = class 1")

# 记住当前散点图的显示范围
x_limits = ax.get_xlim()
y_limits = ax.get_ylim()

# 在横轴范围内均匀取200个位置
boundary_x = np.linspace(x_limits[0], x_limits[1], 200)

# 取出训练好的权重和偏置
w1, w2 = model.coef_[0]
b = model.intercept_[0]

# 分别画出两个阈值的分类边界
for threshold, style in [(0.5, "k--"), (0.3, "g:")]:
    boundary_score = np.log(threshold / (1 - threshold))
    boundary_y = (boundary_score - w1 * boundary_x - b) / w2

    ax.plot(
        boundary_x, boundary_y, style,
        label=f"Threshold = {threshold}", linewidth=2,
    )

# 保持原来的显示范围，避免直线把坐标轴撑大
ax.set_xlim(x_limits)
ax.set_ylim(y_limits)

ax.legend()

plt.tight_layout()

# 在当前代码文件所在的week11文件夹中，创建结果目录
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(parents=True, exist_ok=True)

# 保存当前画布
figure_path = output_dir / "logistic_thresholds.png"
fig.savefig(figure_path, dpi=200, bbox_inches="tight")

print("图片已保存到：", figure_path)

plt.show()
