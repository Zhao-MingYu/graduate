"""
项目配置文件
"""

# SBERT模型配置
SBERT_MODEL = "all-MiniLM-L6-v2"  # 轻量级，适合实验
# SBERT_MODEL = "all-mpnet-base-v2"  # 更准确但更大

# 路径配置
DATA_DIR = "data"
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
PROTOTYPE_DIR = "data/prototypes"

# 实验参数
INTENT_CLASSES = ["闲聊", "查询", "推断", "决策", "建议"]
SAMPLES_PER_CLASS = 20  # 每类少样本数量
TEST_SAMPLES_PER_CLASS = 50  # 每类测试样本数量

# 原型构建参数
PROTOTYPE_METHODS = {
    "zero_shot": "description",  # 基于描述
    "few_shot": "mean_embeddings"  # 基于样本均值
}

# 相似度计算
SIMILARITY_METRIC = "cosine"  # cosine | euclidean | manhattan

# 分类阈值
CONFIDENCE_THRESHOLD = 0.5  # 最低置信度阈值
TOP_K = 3  # 返回前K个候选

# LLM配置
LLM_CONFIG = {
    "api_key": None,  # 从环境变量读取
    "model": "gpt-3.5-turbo",
    "temperature": 0.7,
    "max_tokens": 500
}

# 实验配置
EXPERIMENT_CONFIG = {
    "random_seed": 42,
    "train_test_split": 0.8,
    "validation_split": 0.1,
    "batch_size": 32,
    "num_workers": 4
}

# 可视化配置
VISUALIZATION = {
    "figsize": (12, 8),
    "dpi": 100,
    "color_palette": "Set2",
    "save_format": "png"
}