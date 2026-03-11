"""
少样本分类器 - 基于示例原型的分类
"""
import os
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from sentence_transformers import SentenceTransformer

from src.utils import (
    ensure_dir, load_pickle, cosine_similarity, softmax,
    calculate_metrics, Timer, logger, print_table
)
import configs.settings as settings
from src.classifier_zero import ZeroShotIntentClassifier
from src.prototype_builder import PrototypeBuilder
class FewShotIntentClassifier(ZeroShotIntentClassifier):
    """少样本意图分类器"""
    
    def __init__(self, model_name: str = None, prototypes: Dict[str, np.ndarray] = None):
        """
        初始化少样本分类器
        
        Args:
            model_name: SBERT模型名称
            prototypes: 预加载的原型字典
        """
        super().__init__(model_name, prototypes)
        
        # 尝试加载少样本原型
        if prototypes is None:
            self.prototypes = self._load_few_shot_prototypes()
        
        logger.info(f"少样本分类器初始化完成，支持 {len(self.prototypes)} 个类别")
    
    def _load_few_shot_prototypes(self) -> Dict[str, np.ndarray]:
        """加载少样本原型"""
        prototype_path = os.path.join(settings.PROTOTYPE_DIR, "prototypes_few_shot.pkl")
        
        if os.path.exists(prototype_path):
            prototypes = load_pickle(prototype_path)
            logger.info(f"从文件加载少样本原型: {prototype_path}")
        else:
            logger.warning("少样本原型文件不存在，使用零样本原型")
            # 回退到零样本原型
            return super()._load_prototypes()
        
        return prototypes
    
    def fine_tune_with_contrastive_loss(self, train_data: List[Tuple[str, str]], 
                                       epochs: int = 10, 
                                       learning_rate: float = 1e-5):
        """
        使用对比学习微调模型
        
        Args:
            train_data: 训练数据 [(文本, 标签), ...]
            epochs: 训练轮数
            learning_rate: 学习率
        """
        logger.info(f"开始对比学习微调，数据量: {len(train_data)}, 轮数: {epochs}")
        
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import Dataset, DataLoader
            from sentence_transformers import losses
            
            # 准备数据
            texts = [item[0] for item in train_data]
            labels = [item[1] for item in train_data]
            
            # 创建标签到索引的映射
            label_to_idx = {label: i for i, label in enumerate(set(labels))}
            
            # 创建数据加载器
            class IntentDataset(Dataset):
                def __init__(self, texts, labels, label_to_idx):
                    self.texts = texts
                    self.labels = [label_to_idx[label] for label in labels]
                
                def __len__(self):
                    return len(self.texts)
                
                def __getitem__(self, idx):
                    return self.texts[idx], self.labels[idx]
            
            dataset = IntentDataset(texts, labels, label_to_idx)
            dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
            
            # 准备模型
            train_loss = losses.ContrastiveLoss(model=self.model)
            
            # 微调模型
            self.model.fit(
                train_objectives=[(dataloader, train_loss)],
                epochs=epochs,
                warmup_steps=100,
                optimizer_params={'lr': learning_rate},
                show_progress_bar=True,
                checkpoint_path=os.path.join('models', 'checkpoints'),
                checkpoint_save_steps=len(dataloader)
            )
            
            logger.info("模型微调完成")
            
            # 重新计算原型
            self._recalculate_prototypes(train_data)
            
        except ImportError as e:
            logger.warning(f"微调需要PyTorch: {e}")
        except Exception as e:
            logger.error(f"微调失败: {e}")
    
    def _recalculate_prototypes(self, train_data: List[Tuple[str, str]]):
        """基于微调后的模型重新计算原型"""
        logger.info("重新计算原型...")
        
        # 按类别组织数据
        intent_examples = {}
        for text, label in train_data:
            if label not in intent_examples:
                intent_examples[label] = []
            intent_examples[label].append(text)
        
        # 计算新原型
        for intent_class, examples in intent_examples.items():
            embeddings = self.model.encode(examples, convert_to_numpy=True)
            new_prototype = np.mean(embeddings, axis=0)
            self.prototypes[intent_class] = new_prototype
        
        logger.info(f"原型重新计算完成，类别数: {len(self.prototypes)}")
    
    def predict_with_calibration(self, text: str, temperature: float = 1.0) -> Tuple[str, float]:
        """
        使用温度缩放校准的预测
        
        Args:
            text: 输入文本
            temperature: 温度参数
            
        Returns:
            预测类别和校准后的置信度
        """
        # 获取原始分数
        scores = self.predict_single(text, return_scores=True)
        
        # 应用温度缩放
        score_values = np.array(list(scores.values()))
        calibrated_scores = softmax(score_values / temperature)
        
        # 创建校准后的分数字典
        calibrated_dict = {}
        for i, (intent_class, _) in enumerate(scores.items()):
            calibrated_dict[intent_class] = calibrated_scores[i]
        
        # 找到最佳
        best_intent = max(calibrated_dict.items(), key=lambda x: x[1])
        confidence = best_intent[1]
        
        # 应用阈值
        if confidence < self.confidence_threshold:
            predicted_class = "未知"
        else:
            predicted_class = best_intent[0]
        
        return predicted_class, confidence
    
    def analyze_class_separation(self) -> Dict[str, Any]:
        """
        分析类别在向量空间中的分离度
        
        Returns:
            分离度分析结果
        """
        logger.info("分析类别分离度...")
        
        if not self.prototypes:
            logger.warning("没有原型数据")
            return {}
        
        classes = list(self.prototypes.keys())
        n_classes = len(classes)
        
        # 计算类间相似度矩阵
        similarity_matrix = np.zeros((n_classes, n_classes))
        distance_matrix = np.zeros((n_classes, n_classes))
        
        for i in range(n_classes):
            for j in range(n_classes):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                    distance_matrix[i, j] = 0.0
                else:
                    vec_i = self.prototypes[classes[i]]
                    vec_j = self.prototypes[classes[j]]
                    
                    sim = cosine_similarity(vec_i, vec_j)
                    similarity_matrix[i, j] = sim
                    
                    dist = np.linalg.norm(vec_i - vec_j)
                    distance_matrix[i, j] = dist
        
        # 计算统计量
        mask = ~np.eye(n_classes, dtype=bool)
        avg_similarity = np.mean(similarity_matrix[mask])
        avg_distance = np.mean(distance_matrix[mask])
        
        # 找到最相似的类别对
        max_sim = -1
        most_similar_pair = None
        
        for i in range(n_classes):
            for j in range(i+1, n_classes):
                sim = similarity_matrix[i, j]
                if sim > max_sim:
                    max_sim = sim
                    most_similar_pair = (classes[i], classes[j], sim)
        
        # 找到最不相似的类别对
        min_sim = 2
        least_similar_pair = None
        
        for i in range(n_classes):
            for j in range(i+1, n_classes):
                sim = similarity_matrix[i, j]
                if sim < min_sim:
                    min_sim = sim
                    least_similar_pair = (classes[i], classes[j], sim)
        
        analysis = {
            "classes": classes,
            "num_classes": n_classes,
            "avg_inter_class_similarity": float(avg_similarity),
            "avg_inter_class_distance": float(avg_distance),
            "most_similar_pair": most_similar_pair,
            "least_similar_pair": least_similar_pair,
            "similarity_matrix": similarity_matrix.tolist(),
            "distance_matrix": distance_matrix.tolist()
        }
        
        logger.info(f"平均类间相似度: {avg_similarity:.4f}")
        logger.info(f"平均类间距离: {avg_distance:.4f}")
        
        if most_similar_pair:
            logger.info(f"最相似的类别对: {most_similar_pair[0]} - {most_similar_pair[1]} "
                      f"(相似度: {most_similar_pair[2]:.4f})")
        
        if least_similar_pair:
            logger.info(f"最不相似的类别对: {least_similar_pair[0]} - {least_similar_pair[1]} "
                      f"(相似度: {least_similar_pair[2]:.4f})")
        
        return analysis
    
    def compare_with_zero_shot(self, test_data: List[Tuple[str, str]]) -> Dict[str, Any]:
        """
        与零样本分类器对比
        
        Args:
            test_data: 测试数据
            
        Returns:
            对比结果
        """
        logger.info("与零样本分类器对比...")
        
        # 初始化零样本分类器
        zero_shot_classifier = ZeroShotIntentClassifier(self.model_name)
        
        # 分别评估
        few_shot_metrics = self.evaluate(test_data)
        zero_shot_metrics = zero_shot_classifier.evaluate(test_data)
        
        # 计算改进
        accuracy_improvement = few_shot_metrics['accuracy'] - zero_shot_metrics['accuracy']
        f1_improvement = few_shot_metrics['f1_macro'] - zero_shot_metrics['f1_macro']
        
        # 对比每个类别
        per_class_comparison = {}
        for intent_class in self.prototypes.keys():
            if (intent_class in few_shot_metrics['f1_per_class'] and 
                intent_class in zero_shot_metrics['f1_per_class']):
                
                f1_few = few_shot_metrics['f1_per_class'][intent_class]
                f1_zero = zero_shot_metrics['f1_per_class'][intent_class]
                improvement = f1_few - f1_zero
                
                per_class_comparison[intent_class] = {
                    "few_shot_f1": f1_few,
                    "zero_shot_f1": f1_zero,
                    "improvement": improvement,
                    "improvement_percent": (improvement / f1_zero * 100) if f1_zero > 0 else 0
                }
        
        comparison = {
            "few_shot": {
                "accuracy": few_shot_metrics['accuracy'],
                "f1_macro": few_shot_metrics['f1_macro'],
                "avg_confidence": few_shot_metrics.get('avg_confidence', 0)
            },
            "zero_shot": {
                "accuracy": zero_shot_metrics['accuracy'],
                "f1_macro": zero_shot_metrics['f1_macro'],
                "avg_confidence": zero_shot_metrics.get('avg_confidence', 0)
            },
            "improvement": {
                "accuracy": accuracy_improvement,
                "f1_macro": f1_improvement
            },
            "per_class_comparison": per_class_comparison
        }
        
        # 打印对比结果
        print("\n" + "="*60)
        print("少样本 vs 零样本 分类器对比")
        print("="*60)
        
        comparison_table = []
        for intent_class in self.prototypes.keys():
            if intent_class in per_class_comparison:
                comp = per_class_comparison[intent_class]
                comparison_table.append({
                    "类别": intent_class,
                    "零样本F1": f"{comp['zero_shot_f1']:.4f}",
                    "少样本F1": f"{comp['few_shot_f1']:.4f}",
                    "提升": f"{comp['improvement']:+.4f}",
                    "提升百分比": f"{comp['improvement_percent']:+.2f}%"
                })
        
        # 添加汇总行
        comparison_table.append({
            "类别": "汇总",
            "零样本F1": f"{zero_shot_metrics['f1_macro']:.4f}",
            "少样本F1": f"{few_shot_metrics['f1_macro']:.4f}",
            "提升": f"{f1_improvement:+.4f}",
            "提升百分比": f"{(f1_improvement / zero_shot_metrics['f1_macro'] * 100) if zero_shot_metrics['f1_macro'] > 0 else 0:+.2f}%"
        })
        
        print_table(comparison_table, ["类别", "零样本F1", "少样本F1", "提升", "提升百分比"])
        
        logger.info(f"准确率提升: {accuracy_improvement:+.4f}")
        logger.info(f"F1宏平均提升: {f1_improvement:+.4f}")
        
        return comparison
    
    def test_new_class_addition(self, new_class_name: str, 
                               new_class_examples: List[str],
                               test_data: List[Tuple[str, str]]) -> Dict[str, Any]:
        """
        测试新增类别的能力
        
        Args:
            new_class_name: 新类别名称
            new_class_examples: 新类别示例
            test_data: 包含新类别的测试数据
            
        Returns:
            测试结果
        """
        logger.info(f"测试新增类别: {new_class_name}")
        
        # 计算新类别的原型
        embeddings = self.model.encode(new_class_examples, convert_to_numpy=True)
        new_prototype = np.mean(embeddings, axis=0)
        
        # 临时添加新原型
        original_prototypes = self.prototypes.copy()
        self.prototypes[new_class_name] = new_prototype
        
        # 在新数据上测试
        new_class_test_data = [(text, label) for text, label in test_data 
                              if label == new_class_name]
        
        if not new_class_test_data:
            logger.warning(f"没有找到 {new_class_name} 的测试数据")
            # 还原原型
            self.prototypes = original_prototypes
            return {}
        
        # 评估新类别
        metrics = self.evaluate(new_class_test_data)
        
        # 计算新类别的混淆情况
        texts = [item[0] for item in new_class_test_data]
        true_labels = [item[1] for item in new_class_test_data]
        predicted_labels, _ = self.predict_batch(texts)
        
        confusion_counts = {}
        for pred in predicted_labels:
            confusion_counts[pred] = confusion_counts.get(pred, 0) + 1
        
        # 还原原型
        self.prototypes = original_prototypes
        
        results = {
            "new_class": new_class_name,
            "num_examples": len(new_class_examples),
            "num_test_samples": len(new_class_test_data),
            "accuracy": metrics['accuracy'],
            "f1_score": metrics['f1_per_class'].get(new_class_name, 0),
            "confusion_distribution": confusion_counts,
            "avg_confidence": metrics.get('avg_confidence', 0)
        }
        
        logger.info(f"新类别 {new_class_name} 测试结果:")
        logger.info(f"  准确率: {results['accuracy']:.4f}")
        logger.info(f"  F1分数: {results['f1_score']:.4f}")
        logger.info(f"  平均置信度: {results['avg_confidence']:.4f}")
        logger.info(f"  混淆分布: {confusion_counts}")
        
        return results

def load_train_data():
    """加载训练数据"""
    from src.utils import load_json
    
    train_data_path = os.path.join(settings.RAW_DATA_DIR, "latest_train.json")
    
    if not os.path.exists(train_data_path):
        logger.error(f"训练数据不存在: {train_data_path}")
        return None
    
    # 加载JSON数据
    intent_examples = load_json(train_data_path)
    
    # 转换为列表格式
    train_data = []
    for intent_class, examples in intent_examples.items():
        for example in examples:
            train_data.append((example, intent_class))
    
    logger.info(f"加载训练数据: {len(train_data)} 条样本")
    return train_data

def main():
    """主函数：运行少样本分类器评估"""
    logger.info("=== 少样本分类器评估 ===")
    
    # 1. 初始化分类器
    classifier = FewShotIntentClassifier()
    
    # 2. 加载测试数据
    from src.classifier_zero import load_test_data
    test_data = load_test_data()
    if test_data is None:
        logger.error("无法加载测试数据，退出")
        return
    
    # 3. 评估性能
    metrics = classifier.evaluate(test_data)
    
    # 4. 与零样本对比
    comparison = classifier.compare_with_zero_shot(test_data)
    
    # 5. 分析类别分离度
    separation_analysis = classifier.analyze_class_separation()
    
    # 6. 错误分析
    errors = classifier.analyze_errors(test_data[:100])
    
    # 7. 保存结果
    results = {
        "experiment": "few_shot_classification",
        "model": classifier.model_name,
        "num_classes": len(classifier.prototypes),
        "confidence_threshold": classifier.confidence_threshold,
        "metrics": metrics,
        "comparison_with_zero_shot": comparison,
        "separation_analysis": separation_analysis,
        "error_samples": errors[:10]
    }
    
    classifier.save_results(results, "few_shot")
    
    # 8. 测试新增类别能力（模拟）
    logger.info("\n=== 测试新增类别能力 ===")
    
    # 模拟新增"投诉"类别
    new_class_name = "投诉"
    new_class_examples = [
        "我要投诉你们的产品质量",
        "服务太差了，我要投诉",
        "这个问题一直没解决，我要投诉",
        "你们的客服态度不好，我要投诉",
        "产品质量有问题，我要投诉"
    ]
    
    # 创建测试数据
    new_class_test_data = [(example, new_class_name) for example in new_class_examples]
    
    # 测试
    new_class_results = classifier.test_new_class_addition(
        new_class_name, 
        new_class_examples[:3],  # 只用3个示例构建原型
        new_class_test_data
    )
    
    # 添加到结果中
    results["new_class_test"] = new_class_results
    
    # 重新保存
    classifier.save_results(results, "few_shot_with_new_class")
    
    # 9. 打印详细结果
    print("\n" + "="*60)
    print("少样本分类器详细结果")
    print("="*60)
    
    # 打印每个类别的指标
    metrics_table = []
    for intent_class in classifier.prototypes.keys():
        if intent_class in metrics['classification_report']:
            report = metrics['classification_report'][intent_class]
            metrics_table.append({
                "类别": intent_class,
                "精确率": f"{report['precision']:.4f}",
                "召回率": f"{report['recall']:.4f}",
                "F1值": f"{report['f1-score']:.4f}",
                "支持数": report['support']
            })
    
    print_table(metrics_table, ["类别", "精确率", "召回率", "F1值", "支持数"])
    
    # 打印对比总结
    if comparison:
        print(f"\n与零样本相比:")
        print(f"  准确率提升: {comparison['improvement']['accuracy']:+.4f}")
        print(f"  F1宏平均提升: {comparison['improvement']['f1_macro']:+.4f}")
    
    # 10. 交互测试
    logger.info("\n启动交互测试...")
    classifier.interactive_test()
    
    logger.info("少样本分类器评估完成！")
    return classifier

if __name__ == "__main__":
    # 运行评估
    classifier = main()
    
    # 如果评估失败，仍然提供交互测试
    if classifier is None:
        logger.info("初始化分类器进行交互测试...")
        classifier = FewShotIntentClassifier()
        classifier.interactive_test()