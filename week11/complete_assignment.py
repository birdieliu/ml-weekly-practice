"""补齐任务书指定对照；复用亲手搭建的 common.py，不使用测试集选模型。"""
import csv
import json
import platform
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sklearn
import matplotlib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import common as d

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)


def save_csv(name, records):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def evaluate(name, model, features, query, threshold=None):
    pred = (model.predict_proba(features)[:, 1] >= threshold).astype(int) if threshold is not None else model.predict(features)
    row_pred = int(model.predict_proba(query)[0, 1] >= threshold) if threshold is not None else int(model.predict(query)[0])
    tn, fp, fn, tp = confusion_matrix(d.y[d.val], pred, labels=[0, 1]).ravel()
    result = dict(model=name, TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
                  precision=float(precision_score(d.y[d.val], pred, zero_division=0)),
                  recall=float(recall_score(d.y[d.val], pred, zero_division=0)),
                  F1=float(f1_score(d.y[d.val], pred, zero_division=0)), row107_prediction=row_pred)
    print(result)
    return result, pred


def main():
    # 验证切分互斥、标签映射及训练集标准化，防止不同实验使用不同样本。
    assert (len(d.train), len(d.val), len(d.test)) == (71, 24, 24)
    assert not (set(d.train) & set(d.val) or set(d.train) & set(d.test) or set(d.val) & set(d.test))
    assert set(np.r_[d.train, d.val, d.test]) == set(d.rows)
    assert d.sample_row in d.val and d.y[d.sample_row] == 0
    assert np.allclose(d.scaler.mean_, d.X_raw[d.train].mean(axis=0))
    assert np.allclose(d.X_train.mean(axis=0), 0, atol=1e-12)
    assert np.allclose(d.X_train.std(axis=0), 1)
    X = d.scaler.transform(d.X_raw)
    shown = X[np.r_[d.train, d.val]]
    lo, hi = shown.min(axis=0) - .3, shown.max(axis=0) + .3
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200))
    grid = np.column_stack([gx.ravel(), gy.ravel()])

    def scatter(ax):
        ax.scatter(*d.X_train.T, c=d.y[d.train], cmap='coolwarm', vmin=0, vmax=1, s=22, alpha=.6, label='Training')
        ax.scatter(*d.X_val.T, c=d.y[d.val], cmap='coolwarm', vmin=0, vmax=1, marker='^', edgecolors='black', s=45, label='Validation')
        ax.scatter(*d.sample_scaled[0], marker='*', c='gold', s=220, edgecolors='black', zorder=8, label='Row 107 (true=0)')
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xlabel='Alcohol (standardized)', ylabel='Proline (standardized)')

    def finish(fig, ax, title, filename):
        ax.set_title(title)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=200, bbox_inches='tight')
        plt.close(fig)

    # 任务一：分数 -> 手算Sigmoid -> 库概率 -> 两个阈值。
    lr = LogisticRegression(max_iter=1000).fit(d.X_train, d.y[d.train])
    assert list(lr.classes_) == [0, 1]
    score = float(lr.decision_function(d.sample_scaled)[0])
    manual_p = 1 / (1 + np.exp(-score))
    library_p = float(lr.predict_proba(d.sample_scaled)[0, 1])
    assert np.isclose(manual_p, library_p)
    print('107行手算Sigmoid / predict_proba:', manual_p, library_p)
    records, predictions = [], []
    for t in (.5, .3):
        rec, pred = evaluate(f'Logistic threshold={t}', lr, d.X_val, d.sample_scaled, t)
        records.append(rec)
        predictions.extend(dict(model=rec['model'], row=int(row), label=int(label), prediction=int(p)) for row, label, p in zip(d.val, d.y[d.val], pred))
    probability = lr.predict_proba(grid)[:, 1].reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(8, 6))
    lines = ax.contour(gx, gy, probability, levels=[.3, .5], colors=['green', 'black'], linestyles=[':', '--'])
    ax.clabel(lines, fmt='p=%.1f')
    scatter(ax)
    finish(fig, ax, 'Logistic regression: probability thresholds', '01_logistic.png')

    # 任务二：画线性SVM的-1/0/+1与逻辑回归边界；固定gamma=0.5的RBF。
    svm_models = [('Linear SVM', SVC(kernel='linear', C=1)), ('RBF SVM gamma=0.5', SVC(kernel='rbf', C=1, gamma=.5))]
    for index, (name, model) in enumerate(svm_models):
        model.fit(d.X_train, d.y[d.train])
        rec, pred = evaluate(name, model, d.X_val, d.sample_scaled)
        records.append(rec)
        predictions.extend(dict(model=name, row=int(row), label=int(label), prediction=int(p)) for row, label, p in zip(d.val, d.y[d.val], pred))
        scores = model.decision_function(grid).reshape(gx.shape)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.contourf(gx, gy, (scores > 0).astype(int), levels=[-.5, .5, 1.5], colors=['#dbeafe', '#fee2e2'])
        if index == 0:
            contours = ax.contour(gx, gy, scores, levels=[-1, 0, 1], colors='black', linestyles=['--', '-', '--'])
            ax.clabel(contours, fmt='f=%g')
            ax.contour(gx, gy, probability, levels=[.5], colors='#999999', linewidths=2)
            ax.plot([], [], color='#999999', label='Logistic p=0.5')
            assert np.allclose(d.X_train @ model.coef_[0] + model.intercept_[0], model.decision_function(d.X_train))
            training_scores = model.decision_function(d.X_train)
            support = model.support_
            signed_margin = (2 * d.y[d.train] - 1) * training_scores
            save_csv('linear_support_vectors.csv', [dict(row=int(d.train[i]), label=int(d.y[d.train[i]]), score=float(training_scores[i]), signed_margin=float(signed_margin[i]), hinge_loss=float(max(0, 1-signed_margin[i]))) for i in support])
        else:
            ax.contour(gx, gy, scores, levels=[0], colors='black')
            # 用核函数加权手算107行分数，核对库输出。
            kernels = np.exp(-.5 * np.sum((model.support_vectors_ - d.sample_scaled[0])**2, axis=1))
            assert np.isclose(model.dual_coef_[0] @ kernels + model.intercept_[0], model.decision_function(d.sample_scaled)[0])
        scatter(ax)
        ax.scatter(*model.support_vectors_.T, facecolors='none', edgecolors='black', s=110, label='Support vectors')
        finish(fig, ax, name, '02_svm_linear.png' if index == 0 else '03_svm_rbf.png')

    # 任务三：固定k=7改尺度，再固定标准化改k=1。已有3/11邻居实验作为扩展保留。
    neighbors = []
    configs = [('KNN raw k=7', d.X_raw, 7), ('KNN scaled k=7', X, 7), ('KNN scaled k=1', X, 1),
               ('KNN scaled k=3', X, 3), ('KNN scaled k=11', X, 11), ('KNN scaled k=11 distance', X, 11)]
    for name, features, k in configs:
        model = KNeighborsClassifier(n_neighbors=k, weights='distance' if name.endswith('distance') else 'uniform', metric='euclidean')
        model.fit(features[d.train], d.y[d.train])
        rec, pred = evaluate(name, model, features[d.val], features[[d.sample_row]])
        records.append(rec)
        predictions.extend(dict(model=name, row=int(row), label=int(label), prediction=int(p)) for row, label, p in zip(d.val, d.y[d.val], pred))
        distances, positions = model.kneighbors(features[[d.sample_row]])
        original_rows = d.train[positions[0]]
        delta = features[original_rows] - features[d.sample_row]
        assert np.allclose(np.sqrt((delta**2).sum(axis=1)), distances[0])
        assert not (set(original_rows) & set(d.val))
        for rank, (row, distance, diff) in enumerate(zip(original_rows, distances[0], delta), 1):
            neighbors.append(dict(model=name, rank=rank, row=int(row), label=int(d.y[row]), distance=float(distance), alcohol_squared_difference=float(diff[0]**2), proline_squared_difference=float(diff[1]**2)))
        if name == 'KNN scaled k=7':
            fig, ax = plt.subplots(figsize=(8, 6))
            region = model.predict(grid).reshape(gx.shape)
            ax.contourf(gx, gy, region, levels=[-.5, .5, 1.5], colors=['#dbeafe', '#fee2e2'])
            scatter(ax)
            ax.scatter(*X[original_rows].T, facecolors='none', edgecolors='black', s=110, label="Row 107's 7 neighbors")
            finish(fig, ax, 'KNN: scaled features / k=7', '04_knn.png')

    save_csv('validation_metrics.csv', records)
    save_csv('validation_predictions.csv', predictions)
    save_csv('knn_neighbors.csv', neighbors)
    save_csv('split.csv', [dict(row=int(row), split=split, label=int(d.y[row])) for split in ('train', 'val', 'test') for row in getattr(d, split)])
    environment = dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__, matplotlib=matplotlib.__version__, random_state=42,
                       row107_score=score, row107_manual_probability=float(manual_p), row107_library_probability=library_p,
                       scaler_mean=d.scaler.mean_.tolist(), scaler_scale=d.scaler.scale_.tolist(), test_evaluated=False)
    (OUT / 'environment.json').write_text(json.dumps(environment, ensure_ascii=False, indent=2)+'\n')
    table = ['| 配置 | TN | FP | FN | TP | Precision | Recall | F1 | 107行预测 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    table += [f"| {r['model']} | {r['TN']} | {r['FP']} | {r['FN']} | {r['TP']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['F1']:.4f} | {r['row107_prediction']} |" for r in records]
    (OUT / 'validation_summary.md').write_text('\n'.join(table)+'\n')
    print('已完成任务书四幅图、10组验证结果及数值核对；测试集保持未评价。')


if __name__ == '__main__':
    main()
