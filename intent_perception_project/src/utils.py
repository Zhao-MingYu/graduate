"""
工具函数模块
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Union
import matplotlib.pyplot as plt
try:
    import seaborn as sns
except ImportError:
    sns = None
from datetime import datetime
import logging
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
os.makedirs('logs', exist_ok=True)
# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/project.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def ensure_dir(directory: str) -> str:
    """确保目录存在，如果不存在则创建"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")
    return directory

def save_json(data: Any, filepath: str, indent: int = 2) -> None:
    """保存数据为JSON文件"""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    logger.info(f"保存JSON文件: {filepath}")

def load_json(filepath: str) -> Any:
    """加载JSON文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    logger.info(f"加载JSON文件: {filepath}")
    return data

def save_pickle(data: Any, filepath: str) -> None:
    """保存数据为pickle文件"""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    logger.info(f"保存pickle文件: {filepath}")

def load_pickle(filepath: str) -> Any:
    """加载pickle文件"""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    logger.info(f"加载pickle文件: {filepath}")
    return data

def save_numpy(array: np.ndarray, filepath: str) -> None:
    """保存numpy数组"""
    ensure_dir(os.path.dirname(filepath))
    np.save(filepath, array)
    logger.info(f"保存numpy数组: {filepath}, 形状: {array.shape}")

def load_numpy(filepath: str) -> np.ndarray:
    """加载numpy数组"""
    array = np.load(filepath)
    logger.info(f"加载numpy数组: {filepath}, 形状: {array.shape}")
    return array

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算余弦相似度"""
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0 or b_norm == 0:
        return 0.0
    return np.dot(a, b) / (a_norm * b_norm)

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """计算欧氏距离"""
    return np.linalg.norm(a - b)

def softmax(x: np.ndarray) -> np.ndarray:
    """softmax函数"""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def normalize_vector(v: np.ndarray) -> np.ndarray:
    """向量归一化"""
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm

def calculate_metrics(y_true: List[str], y_pred: List[str],
                     labels: List[str] = None) -> Dict[str, Any]:
    """计算分类评估指标"""
    if labels is None:
        labels = list(set(y_true + y_pred))

    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_micro = f1_score(y_true, y_pred, average='micro', zero_division=0)

    # 各类别的F1值
    f1_per_class = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    f1_dict = {label: f1 for label, f1 in zip(labels, f1_per_class)}

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # 分类报告
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    metrics = {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_micro': f1_micro,
        'f1_per_class': f1_dict,
        'confusion_matrix': cm.tolist(),
        'classification_report': report
    }

    logger.info(f"准确率: {accuracy:.4f}, 宏平均F1: {f1_macro:.4f}")
    return metrics

def plot_confusion_matrix(cm: np.ndarray, labels: List[str],
                         title: str = "混淆矩阵",
                         save_path: str = None) -> None:
    """绘制混淆矩阵（优先使用 seaborn，若不可用则回退到 matplotlib）"""
    plt.figure(figsize=(10, 8))
    if sns is not None:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=labels, yticklabels=labels)
    else:
        # seaborn 不可用时使用 matplotlib 绘制并标注数值
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.colorbar()
        tick_marks = np.arange(len(labels))
        plt.xticks(tick_marks, labels, rotation=45)
        plt.yticks(tick_marks, labels)
        # 标注每个格子的数值
        thresh = cm.max() / 2.0 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(int(cm[i, j]), 'd'),
                         horizontalalignment="center",
                         color="white" if cm[i, j] > thresh else "black")
    plt.title(title)
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"保存混淆矩阵图: {save_path}")
    plt.show()

def plot_metrics_history(history: Dict[str, List[float]],
                        title: str = "训练历史",
                        save_path: str = None) -> None:
    """绘制指标历史曲线"""
    plt.figure(figsize=(12, 4))

    for i, (metric, values) in enumerate(history.items()):
        plt.subplot(1, len(history), i+1)
        plt.plot(range(1, len(values)+1), values, marker='o')
        plt.title(metric)
        plt.xlabel('迭代次数')
        plt.ylabel(metric)
        plt.grid(True, alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"保存指标历史图: {save_path}")
    plt.show()

def get_timestamp() -> str:
    """获取当前时间戳"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def format_time(seconds: float) -> str:
    """格式化时间"""
    if seconds < 60:
        return f"{seconds:.2f}秒"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}分钟"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}小时"

class Timer:
    """计时器类"""
    def __init__(self, name: str = "操作"):
        self.name = name
        self.start_time = None

    def __enter__(self):
        self.start_time = datetime.now()
        logger.info(f"开始 {self.name}...")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        logger.info(f"{self.name} 完成，耗时: {format_time(duration)}")

    @staticmethod
    def measure(func):
        """装饰器：测量函数执行时间"""
        def wrapper(*args, **kwargs):
            with Timer(func.__name__):
                return func(*args, **kwargs)
        return wrapper

def print_table(data: List[Dict], headers: List[str] = None) -> None:
    """打印表格"""
    if not data:
        return

    if headers is None:
        headers = list(data[0].keys())

    # 计算每列最大宽度
    col_widths = []
    for i, header in enumerate(headers):
        max_width = len(str(header))
        for row in data:
            max_width = max(max_width, len(str(row.get(header, ''))))
        col_widths.append(max_width + 2)  # 加2作为边距

    # 打印表头
    header_row = " | ".join([str(header).ljust(col_widths[i]) for i, header in enumerate(headers)])
    separator = "-+-".join(["-" * width for width in col_widths])

    print(separator)
    print(header_row)
    print(separator)

    # 打印数据行
    for row in data:
        row_str = " | ".join([str(row.get(header, '')).ljust(col_widths[i]) for i, header in enumerate(headers)])
        print(row_str)

    print(separator)