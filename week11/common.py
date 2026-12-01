from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

wine = load_wine()

print("特征数据的形状：", wine.data.shape)
print("特征名称：", wine.feature_names)
print("类别名称：", wine.target_names)
print("前五条样本的标签：", wine.target[:5])

# 找到两个特征在原始数据中对应的列号
alcohol_column = wine.feature_names.index("alcohol")
proline_column = wine.feature_names.index("proline")

# 按这个顺序取出两列，保留所有样本
X_raw = wine.data[:, [alcohol_column, proline_column]]

print("选中的列号：", alcohol_column, proline_column)
print("筛选后的特征形状：", X_raw.shape)
print("前五条样本的两项特征：")
print(X_raw[:5])

# 找出需要保留的样本的原始行号
rows = np.flatnonzero(wine.target != 0)

# 原始类别2记为1，其余暂时记为0
y = (wine.target == 2).astype(int)

print("选用的样本数量：", len(rows))
print("前五个选用样本的原始行号：", rows[:5])
print("选用样本的原始标签：", wine.target[rows])
print("选用样本的新标签：", y[rows])

# 第一次划分：约60%用于训练，其余40%暂存
train, rest = train_test_split(
    rows,
    test_size=0.4,
    random_state=42,
    stratify=y[rows],
)

# 第二次划分：将剩余40%对半分为验证集和测试集
val, test = train_test_split(
    rest,
    test_size=0.5,
    random_state=42,
    stratify=y[rest],
)

print("训练集样本数：", len(train))
print("验证集样本数：", len(val))
print("测试集样本数：", len(test))

print("训练集的类别0、1数量：", np.bincount(y[train]))
print("验证集的类别0、1数量：", np.bincount(y[val]))
print("测试集的类别0、1数量：", np.bincount(y[test]))

# 创建标准化工具
scaler = StandardScaler()

# 只用训练集计算每列的均值和标准差
scaler.fit(X_raw[train])

# 使用同一套规则转换三个集合
X_train = scaler.transform(X_raw[train])
X_val = scaler.transform(X_raw[val])
X_test = scaler.transform(X_raw[test])

print("训练集两列的均值：", scaler.mean_)
print("训练集两列的标准差：", scaler.scale_)
print("标准化后训练集的均值：", X_train.mean(axis=0))
print("标准化后训练集的标准差：", X_train.std(axis=0))

# 始终使用原始数据中的行号定位这条样本
sample_row = 107

# 用双层方括号取出，保留“1条样本、2列特征”的形状
sample_raw = X_raw[[sample_row]]
sample_scaled = scaler.transform(sample_raw)

print("追踪样本的原始行号：", sample_row)
print("原始特征：", sample_raw)
print("标准化后的特征：", sample_scaled)
print("真实标签：", y[sample_row])

print("是否属于训练集：", sample_row in train)
print("是否属于验证集：", sample_row in val)
print("是否属于测试集：", sample_row in test)
