"""
原型构建模块 - 构建和保存各类别的原型向量
"""
import os
import numpy as np
from typing import Dict, List, Tuple, Any
from sentence_transformers import SentenceTransformer

from src.utils import (
    ensure_dir, save_pickle, load_pickle, save_numpy, load_numpy,
    cosine_similarity, normalize_vector, Timer, logger
)
import configs.settings as settings

class PrototypeBuilder:
    """原型构建器类"""
    
    def __init__(self, model_name: str = None):
        """
        初始化原型构建器
        
        Args:
            model_name: SBERT模型名称
        """
        self.model_name = model_name or settings.SBERT_MODEL
        logger.info(f"加载SBERT模型: {self.model_name}")
        
        with Timer("加载SBERT模型"):
            self.model = SentenceTransformer(self.model_name)
        
        self.prototypes = {}
        self.embeddings_cache = {}
        
        # 确保原型目录存在
        ensure_dir(settings.PROTOTYPE_DIR)
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        编码单条文本为向量
        
        Args:
            text: 输入文本
            
        Returns:
            向量表示
        """
        if text in self.embeddings_cache:
            return self.embeddings_cache[text]
        
        embedding = self.model.encode(text, convert_to_numpy=True)
        self.embeddings_cache[text] = embedding
        return embedding
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        批量编码文本为向量
        
        Args:
            texts: 文本列表
            
        Returns:
            向量矩阵 [n_samples, embedding_dim]
        """
        # 检查缓存
        uncached_texts = []
        cached_embeddings = []
        
        for text in texts:
            if text in self.embeddings_cache:
                cached_embeddings.append(self.embeddings_cache[text])
            else:
                uncached_texts.append(text)
        
        # 编码未缓存的文本
        if uncached_texts:
            new_embeddings = self.model.encode(
                uncached_texts, 
                convert_to_numpy=True,
                show_progress_bar=False
            )
            
            # 更新缓存
            for text, embedding in zip(uncached_texts, new_embeddings):
                self.embeddings_cache[text] = embedding
            
            all_embeddings = np.vstack(cached_embeddings + list(new_embeddings))
        else:
            all_embeddings = np.vstack(cached_embeddings)
        
        return all_embeddings
    
    def build_from_descriptions(self, intent_descriptions: Dict[str, str]) -> Dict[str, np.ndarray]:
        """
        基于类别描述构建原型（零样本方法）
        
        Args:
            intent_descriptions: 意图描述字典 {类别: 描述}
            
        Returns:
            原型字典 {类别: 原型向量}
        """
        logger.info("基于描述构建原型（零样本方法）...")
        
        prototypes = {}
        
        with Timer("编码描述文本"):
            for intent_class, description in intent_descriptions.items():
                embedding = self.encode_text(description)
                prototypes[intent_class] = embedding
                
                logger.info(f"  类别: {intent_class}, 向量维度: {embedding.shape}")
        
        self.prototypes = prototypes
        logger.info(f"构建完成: {len(prototypes)} 个类别")
        return prototypes
    
    def build_from_examples(self, intent_examples: Dict[str, List[str]], 
                          method: str = "mean") -> Dict[str, np.ndarray]:
        """
        基于示例句子构建原型（少样本方法）
        
        Args:
            intent_examples: 意图示例字典 {类别: [句子列表]}
            method: 构建方法，可选 "mean"(均值), "centroid"(质心), "weighted"(加权)
            
        Returns:
            原型字典 {类别: 原型向量}
        """
        logger.info(f"基于示例构建原型（少样本方法，方法: {method}）...")
        
        prototypes = {}
        
        with Timer("编码示例并计算原型"):
            for intent_class, examples in intent_examples.items():
                if not examples:
                    logger.warning(f"类别 {intent_class} 没有示例，跳过")
                    continue
                
                # 编码所有示例
                embeddings = self.encode_texts(examples)
                
                # 根据方法计算原型
                if method == "mean":
                    # 简单均值
                    prototype = np.mean(embeddings, axis=0)
                
                elif method == "centroid":
                    # 使用KMeans质心（如果有足够样本）
                    if len(embeddings) >= 3:
                        from sklearn.cluster import KMeans
                        kmeans = KMeans(n_clusters=min(3, len(embeddings)), random_state=42)
                        kmeans.fit(embeddings)
                        prototype = kmeans.cluster_centers_[0]  # 取第一个质心
                    else:
                        prototype = np.mean(embeddings, axis=0)
                
                elif method == "weighted":
                    # 基于相似度的加权平均
                    # 先计算均值作为参考点
                    mean_embedding = np.mean(embeddings, axis=0)
                    
                    # 计算每个示例与均值的相似度作为权重
                    similarities = []
                    for emb in embeddings:
                        sim = cosine_similarity(emb, mean_embedding)
                        similarities.append(sim)
                    
                    # 归一化权重
                    weights = np.array(similarities)
                    if np.sum(weights) > 0:
                        weights = weights / np.sum(weights)
                    else:
                        weights = np.ones(len(embeddings)) / len(embeddings)
                    
                    # 加权平均
                    prototype = np.average(embeddings, axis=0, weights=weights)
                
                else:
                    logger.warning(f"未知方法 {method}，使用均值方法")
                    prototype = np.mean(embeddings, axis=0)
                
                prototypes[intent_class] = prototype
                
                # 计算类内紧凑度
                distances = [cosine_similarity(emb, prototype) for emb in embeddings]
                avg_distance = np.mean(distances)
                std_distance = np.std(distances)
                
                logger.info(f"  类别: {intent_class}, 示例数: {len(examples)}, "
                          f"紧凑度: {avg_distance:.4f}±{std_distance:.4f}")
        
        self.prototypes = prototypes
        
        # 计算类间分离度
        self._calculate_separation_metrics(prototypes)
        
        logger.info(f"构建完成: {len(prototypes)} 个类别")
        return prototypes
    
    def _calculate_separation_metrics(self, prototypes: Dict[str, np.ndarray]) -> None:
        """
        计算原型之间的分离度指标
        
        Args:
            prototypes: 原型字典
        """
        if len(prototypes) < 2:
            return
        
        classes = list(prototypes.keys())
        separation_matrix = np.zeros((len(classes), len(classes)))
        
        # 计算所有类别对之间的余弦相似度
        for i, class_i in enumerate(classes):
            for j, class_j in enumerate(classes):
                if i == j:
                    separation_matrix[i, j] = 1.0  # 自相似度为1
                else:
                    sim = cosine_similarity(prototypes[class_i], prototypes[class_j])
                    separation_matrix[i, j] = sim
        
        # 计算平均类间相似度（排除对角线）
        mask = ~np.eye(len(classes), dtype=bool)
        avg_inter_similarity = np.mean(separation_matrix[mask])
        
        # 找到最相似的类别对
        max_sim = -1
        most_similar_pair = None
        
        for i in range(len(classes)):
            for j in range(i+1, len(classes)):
                sim = separation_matrix[i, j]
                if sim > max_sim:
                    max_sim = sim
                    most_similar_pair = (classes[i], classes[j], sim)
        
        logger.info(f"平均类间相似度: {avg_inter_similarity:.4f}")
        if most_similar_pair:
            logger.info(f"最相似的类别对: {most_similar_pair[0]} - {most_similar_pair[1]} "
                      f"(相似度: {most_similar_pair[2]:.4f})")
        
        # 保存分离度矩阵
        metrics = {
            "separation_matrix": separation_matrix.tolist(),
            "classes": classes,
            "avg_inter_similarity": float(avg_inter_similarity),
            "most_similar_pair": most_similar_pair
        }
        
        metrics_path = os.path.join(settings.PROTOTYPE_DIR, "separation_metrics.json")
        from src.utils import save_json
        save_json(metrics, metrics_path)
    
    def save_prototypes(self, filename: str = "prototypes.pkl") -> str:
        """
        保存原型到文件
        
        Args:
            filename: 保存文件名
            
        Returns:
            保存的文件路径
        """
        if not self.prototypes:
            logger.warning("没有原型数据可保存")
            return None
        
        filepath = os.path.join(settings.PROTOTYPE_DIR, filename)
        
        # 保存为pickle
        save_pickle(self.prototypes, filepath)
        
        # 同时保存为numpy格式
        for intent_class, vector in self.prototypes.items():
            npy_path = os.path.join(settings.PROTOTYPE_DIR, f"prototype_{intent_class}.npy")
            save_numpy(vector, npy_path)
        
        # 保存元数据
        metadata = {
            "model": self.model_name,
            "num_classes": len(self.prototypes),
            "embedding_dim": list(self.prototypes.values())[0].shape[0],
            "classes": list(self.prototypes.keys()),
            "timestamp": np.datetime64('now').astype(str)
        }
        
        metadata_path = os.path.join(settings.PROTOTYPE_DIR, "prototypes_metadata.json")
        from src.utils import save_json
        save_json(metadata, metadata_path)
        
        logger.info(f"原型保存完成: {filepath}")
        logger.info(f"  类别数: {len(self.prototypes)}")
        logger.info(f"  向量维度: {list(self.prototypes.values())[0].shape[0]}")
        
        return filepath
    
    def load_prototypes(self, filename: str = "prototypes.pkl") -> Dict[str, np.ndarray]:
        """
        从文件加载原型
        
        Args:
            filename: 加载文件名
            
        Returns:
            原型字典
        """
        filepath = os.path.join(settings.PROTOTYPE_DIR, filename)
        
        if not os.path.exists(filepath):
            logger.warning(f"原型文件不存在: {filepath}")
            return None
        
        self.prototypes = load_pickle(filepath)
        logger.info(f"加载原型: {filepath}")
        logger.info(f"  类别数: {len(self.prototypes)}")
        
        return self.prototypes
    
    def visualize_prototypes(self, save_path: str = None) -> None:
        """
        可视化原型在向量空间中的分布
        
        Args:
            save_path: 保存图片路径
        """
        if not self.prototypes:
            logger.warning("没有原型数据可可视化")
            return
        
        try:
            import matplotlib.pyplot as plt
            from sklearn.decomposition import PCA
            from sklearn.manifold import TSNE
            
            # 准备数据
            classes = list(self.prototypes.keys())
            vectors = np.array([self.prototypes[cls] for cls in classes])
            
            # 降维
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            
            # PCA降维
            pca = PCA(n_components=2, random_state=42)
            vectors_pca = pca.fit_transform(vectors)
            
            axes[0].scatter(vectors_pca[:, 0], vectors_pca[:, 1], s=100, alpha=0.7)
            for i, cls in enumerate(classes):
                axes[0].annotate(cls, (vectors_pca[i, 0], vectors_pca[i, 1]), 
                               fontsize=10, ha='center')
            axes[0].set_title("PCA降维可视化")
            axes[0].set_xlabel("主成分1")
            axes[0].set_ylabel("主成分2")
            axes[0].grid(True, alpha=0.3)
            
            # t-SNE降维
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(3, len(classes)-1))
            vectors_tsne = tsne.fit_transform(vectors)
            
            axes[1].scatter(vectors_tsne[:, 0], vectors_tsne[:, 1], s=100, alpha=0.7)
            for i, cls in enumerate(classes):
                axes[1].annotate(cls, (vectors_tsne[i, 0], vectors_tsne[i, 1]), 
                               fontsize=10, ha='center')
            axes[1].set_title("t-SNE降维可视化")
            axes[1].set_xlabel("t-SNE维度1")
            axes[1].set_ylabel("t-SNE维度2")
            axes[1].grid(True, alpha=0.3)
            
            plt.suptitle("原型向量空间分布")
            plt.tight_layout()
            
            if save_path:
                ensure_dir(os.path.dirname(save_path))
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"保存可视化图: {save_path}")
            
            plt.show()
            
            # 解释方差比
            logger.info(f"PCA解释方差比: {pca.explained_variance_ratio_}")
            logger.info(f"累计解释方差: {np.sum(pca.explained_variance_ratio_):.4f}")
        
        except ImportError as e:
            logger.warning(f"可视化需要额外库: {e}")
        except Exception as e:
            logger.error(f"可视化失败: {e}")

def build_zero_shot_prototypes():
    """构建零样本原型"""
    logger.info("=== 构建零样本原型 ===")
    
    # 加载意图定义
    from src.utils import load_json
    prompts = load_json("configs/prompts.json")
    intent_descriptions = prompts["intent_definitions"]
    
    # 构建原型
    builder = PrototypeBuilder()
    prototypes = builder.build_from_descriptions(intent_descriptions)
    
    # 保存
    builder.save_prototypes("prototypes_zero_shot.pkl")
    
    # 可视化
    viz_path = os.path.join(settings.PROTOTYPE_DIR, "zero_shot_visualization.png")
    builder.visualize_prototypes(viz_path)
    
    return builder

def build_few_shot_prototypes():
    """构建少样本原型"""
    logger.info("=== 构建少样本原型 ===")
    
    # 加载训练数据
    from src.utils import load_json
    train_data_path = os.path.join(settings.RAW_DATA_DIR, "mock_train_data.json")    
    if not os.path.exists(train_data_path):
        logger.error(f"训练数据不存在: {train_data_path}")
        logger.info("请先运行数据生成模块")
        return None
    
    intent_examples = load_json(train_data_path)
    
    # 构建原型
    builder = PrototypeBuilder()
    prototypes = builder.build_from_examples(intent_examples, method="mean")
    
    # 保存
    builder.save_prototypes("prototypes_few_shot.pkl")
    
    # 可视化
    viz_path = os.path.join(settings.PROTOTYPE_DIR, "few_shot_visualization.png")
    builder.visualize_prototypes(viz_path)
    
    return builder

def compare_prototype_methods():
    """比较不同的原型构建方法"""
    logger.info("=== 比较原型构建方法 ===")
    
    # 加载数据
    from src.utils import load_json
    train_data_path = os.path.join(settings.RAW_DATA_DIR, "latest_train.json")
    
    if not os.path.exists(train_data_path):
        logger.error(f"训练数据不存在: {train_data_path}")
        return
    
    intent_examples = load_json(train_data_path)
    
    # 不同构建方法
    methods = ["mean", "centroid", "weighted"]
    builders = {}
    
    for method in methods:
        logger.info(f"\n使用方法: {method}")
        builder = PrototypeBuilder()
        prototypes = builder.build_from_examples(intent_examples, method=method)
        builders[method] = builder
        
        # 保存
        builder.save_prototypes(f"prototypes_{method}.pkl")
    
    # 比较不同方法构建的原型
    logger.info("\n=== 方法比较 ===")
    
    # 加载所有原型
    all_prototypes = {}
    for method in methods:
        filepath = os.path.join(settings.PROTOTYPE_DIR, f"prototypes_{method}.pkl")
        if os.path.exists(filepath):
            prototypes = load_pickle(filepath)
            all_prototypes[method] = prototypes
    
    # 计算不同方法之间的一致性
    if len(all_prototypes) >= 2:
        methods_list = list(all_prototypes.keys())
        for i in range(len(methods_list)):
            for j in range(i+1, len(methods_list)):
                method1 = methods_list[i]
                method2 = methods_list[j]
                
                similarities = []
                for intent in settings.INTENT_CLASSES:
                    if intent in all_prototypes[method1] and intent in all_prototypes[method2]:
                        sim = cosine_similarity(
                            all_prototypes[method1][intent],
                            all_prototypes[method2][intent]
                        )
                        similarities.append(sim)
                
                avg_sim = np.mean(similarities) if similarities else 0
                logger.info(f"{method1} vs {method2} 原型平均相似度: {avg_sim:.4f}")
    
    return builders

def main():
    """主函数：构建所有原型"""
    logger.info("开始原型构建流程...")
    
    # 确保目录存在
    ensure_dir(settings.PROTOTYPE_DIR)
    
    # 1. 构建零样本原型
    zero_shot_builder = build_zero_shot_prototypes()
    
    # 2. 构建少样本原型
    few_shot_builder = build_few_shot_prototypes()
    
    # 3. 比较不同方法（可选）
    # compare_prototype_methods()
    
    logger.info("原型构建流程完成！")
    
    return {
        "zero_shot_builder": zero_shot_builder,
        "few_shot_builder": few_shot_builder
    }

if __name__ == "__main__":
    main()