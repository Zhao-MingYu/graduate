"""
零样本分类器 - 基于描述性原型的分类
"""
import os
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from sentence_transformers import SentenceTransformer

from src.utils import (
    ensure_dir, load_json, save_json, load_pickle, save_pickle,
    cosine_similarity, softmax, normalize_vector,
    calculate_metrics, Timer, logger, print_table,
    plot_confusion_matrix, plot_metrics_history
)
import configs.settings as settings
from src.prototype_builder import PrototypeBuilder

class ZeroShotIntentClassifier:
    """零样本意图分类器"""
    
    def __init__(self, model_name: str = None, prototypes: Dict[str, np.ndarray] = None):
        """
        初始化零样本分类器
        
        Args:
            model_name: SBERT模型名称
            prototypes: 预加载的原型字典
        """
        self.model_name = model_name or settings.SBERT_MODEL
        logger.info(f"初始化零样本分类器，模型: {self.model_name}")
        
        # 加载模型
        with Timer("加载SBERT模型"):
            self.model = SentenceTransformer(self.model_name)
        
        # 加载或设置原型
        if prototypes is not None:
            self.prototypes = prototypes
            logger.info(f"使用提供的原型，类别数: {len(prototypes)}")
        else:
            self.prototypes = self._load_prototypes()
        
        # 分类参数
        self.confidence_threshold = settings.CONFIDENCE_THRESHOLD
        self.top_k = settings.TOP_K
        
        logger.info(f"分类器初始化完成，支持 {len(self.prototypes)} 个类别")
    
    def _load_prototypes(self) -> Dict[str, np.ndarray]:
        """加载零样本原型"""
        prototype_path = os.path.join(settings.PROTOTYPE_DIR, "prototypes_zero_shot.pkl")
        
        if os.path.exists(prototype_path):
            prototypes = load_pickle(prototype_path)
            logger.info(f"从文件加载原型: {prototype_path}")
        else:
            logger.warning("原型文件不存在，从描述构建...")
            # 从描述构建原型
            from src.utils import load_json
            prompts = load_json("configs/prompts.json")
            intent_descriptions = prompts["intent_definitions"]
            
            builder = PrototypeBuilder(self.model_name)
            prototypes = builder.build_from_descriptions(intent_descriptions)
            builder.save_prototypes("prototypes_zero_shot.pkl")
        
        return prototypes
    
    def encode(self, text: str) -> np.ndarray:
        """
        编码文本为向量
        
        Args:
            text: 输入文本
            
        Returns:
            文本向量
        """
        return self.model.encode(text, convert_to_numpy=True)
    
    def predict_single(self, text: str, return_scores: bool = False) -> Any:
        """
        预测单条文本的意图
        
        Args:
            text: 输入文本
            return_scores: 是否返回所有类别的分数
            
        Returns:
            如果return_scores为False，返回预测类别和置信度
            如果return_scores为True，返回所有类别的分数
        """
        # 编码文本
        text_vector = self.encode(text)
        
        # 计算与所有原型的相似度
        scores = {}
        for intent_class, prototype in self.prototypes.items():
            score = cosine_similarity(text_vector, prototype)
            scores[intent_class] = score
        
        if return_scores:
            return scores
        
        # 找到最高分
        best_intent = max(scores.items(), key=lambda x: x[1])
        
        # 应用置信度阈值
        confidence = best_intent[1]
        if confidence < self.confidence_threshold:
            predicted_class = "未知"
        else:
            predicted_class = best_intent[0]
        
        return predicted_class, confidence
    
    def predict_batch(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        """
        批量预测文本意图
        
        Args:
            texts: 文本列表
            
        Returns:
            predicted_classes: 预测类别列表
            confidences: 置信度列表
        """
        logger.info(f"批量预测 {len(texts)} 条文本...")
        
        # 批量编码
        with Timer("批量编码"):
            text_vectors = self.model.encode(texts, convert_to_numpy=True)
        
        predicted_classes = []
        confidences = []
        
        with Timer("计算相似度"):
            # 转换为numpy数组以便高效计算
            prototype_classes = list(self.prototypes.keys())
            prototype_vectors = np.array([self.prototypes[cls] for cls in prototype_classes])
            
            # 批量计算余弦相似度
            # 归一化向量
            text_norms = np.linalg.norm(text_vectors, axis=1, keepdims=True)
            prototype_norms = np.linalg.norm(prototype_vectors, axis=1, keepdims=True)
            
            # 避免除零
            text_norms[text_norms == 0] = 1e-10
            prototype_norms[prototype_norms == 0] = 1e-10
            
            text_vectors_norm = text_vectors / text_norms
            prototype_vectors_norm = prototype_vectors / prototype_norms
            
            # 计算相似度矩阵 [n_texts, n_prototypes]
            similarity_matrix = np.dot(text_vectors_norm, prototype_vectors_norm.T)
        
        with Timer("后处理"):
            for i in range(len(texts)):
                # 找到最高相似度
                best_idx = np.argmax(similarity_matrix[i])
                confidence = similarity_matrix[i, best_idx]
                
                # 应用阈值
                if confidence < self.confidence_threshold:
                    predicted_class = "未知"
                else:
                    predicted_class = prototype_classes[best_idx]
                
                predicted_classes.append(predicted_class)
                confidences.append(float(confidence))
        
        return predicted_classes, confidences
    
    def predict_with_top_k(self, text: str, k: int = None) -> List[Tuple[str, float]]:
        """
        返回top-k个候选类别
        
        Args:
            text: 输入文本
            k: 返回的候选数量
            
        Returns:
            top-k个(类别, 分数)对，按分数降序排列
        """
        if k is None:
            k = self.top_k
        
        # 获取所有分数
        scores = self.predict_single(text, return_scores=True)
        
        # 排序并返回top-k
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_scores[:k]
    
    def evaluate(self, test_data: List[Tuple[str, str]]) -> Dict[str, Any]:
        """
        评估分类器性能
        
        Args:
            test_data: 测试数据列表 [(文本, 真实标签), ...]
            
        Returns:
            评估指标字典
        """
        logger.info(f"开始评估，测试样本数: {len(test_data)}")
        
        # 分离文本和标签
        texts = [item[0] for item in test_data]
        true_labels = [item[1] for item in test_data]
        
        # 批量预测
        predicted_labels, confidences = self.predict_batch(texts)
        
        # 计算指标
        metrics = calculate_metrics(true_labels, predicted_labels, 
                                  labels=list(self.prototypes.keys()))
        
        # 计算平均置信度
        avg_confidence = np.mean(confidences)
        metrics['avg_confidence'] = avg_confidence
        
        # 统计未知预测
        unknown_count = predicted_labels.count("未知")
        unknown_rate = unknown_count / len(predicted_labels)
        metrics['unknown_rate'] = unknown_rate
        
        logger.info(f"评估完成:")
        logger.info(f"  准确率: {metrics['accuracy']:.4f}")
        logger.info(f"  宏平均F1: {metrics['f1_macro']:.4f}")
        logger.info(f"  平均置信度: {avg_confidence:.4f}")
        logger.info(f"  未知率: {unknown_rate:.4f}")
        
        return metrics
    
    def analyze_errors(self, test_data: List[Tuple[str, str]]) -> List[Dict]:
        """
        分析分类错误
        
        Args:
            test_data: 测试数据
            
        Returns:
            错误分析列表
        """
        logger.info("开始错误分析...")
        
        texts = [item[0] for item in test_data]
        true_labels = [item[1] for item in test_data]
        
        predicted_labels, confidences = self.predict_batch(texts)
        
        errors = []
        for i, (text, true_label, pred_label, confidence) in enumerate(
            zip(texts, true_labels, predicted_labels, confidences)):
            
            if true_label != pred_label:
                # 获取top-k预测
                top_k = self.predict_with_top_k(text, k=3)
                
                errors.append({
                    "text": text,
                    "true_label": true_label,
                    "predicted_label": pred_label,
                    "confidence": confidence,
                    "top_k": top_k,
                    "text_length": len(text)
                })
        
        logger.info(f"发现 {len(errors)} 个错误分类")
        
        # 错误分类统计
        if errors:
            error_by_class = {}
            for error in errors:
                true_class = error['true_label']
                error_by_class[true_class] = error_by_class.get(true_class, 0) + 1
            
            logger.info("各类别错误数量:")
            for intent_class in self.prototypes.keys():
                count = error_by_class.get(intent_class, 0)
                total = true_labels.count(intent_class)
                error_rate = count / total if total > 0 else 0
                logger.info(f"  {intent_class}: {count}/{total} ({error_rate:.2%})")
        
        return errors
    
    def save_results(self, results: Dict[str, Any], experiment_name: str = "zero_shot") -> str:
        """
        保存评估结果
        
        Args:
            results: 结果字典
            experiment_name: 实验名称
            
        Returns:
            保存的文件路径
        """
        from src.utils import save_json, get_timestamp
        import json
        
        timestamp = get_timestamp()
        results_dir = ensure_dir("results")
        
        # 保存为JSON
        filename = f"{experiment_name}_results_{timestamp}.json"
        filepath = os.path.join(results_dir, filename)
        
        # 转换numpy类型为Python原生类型
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        results_converted = convert_numpy(results)
        
        save_json(results_converted, filepath)
        logger.info(f"结果保存到: {filepath}")
        
        return filepath
    
    def interactive_test(self):
        """交互式测试"""
        print("\n" + "="*50)
        print("零样本分类器交互测试")
        print("输入 'quit' 退出")
        print("="*50)
        
        while True:
            user_input = input("\n请输入测试句子: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("退出交互测试")
                break
            
            if not user_input:
                continue
            
            # 预测
            predicted_class, confidence = self.predict_single(user_input)
            
            # 获取top-k
            top_k = self.predict_with_top_k(user_input, k=3)
            
            print(f"\n预测结果:")
            print(f"  类别: {predicted_class}")
            print(f"  置信度: {confidence:.4f}")
            print(f"\nTop-3候选:")
            for i, (cls, score) in enumerate(top_k, 1):
                print(f"  {i}. {cls}: {score:.4f}")

def load_test_data():
    """加载测试数据"""
    from src.utils import load_json
    
    test_data_path = os.path.join(settings.RAW_DATA_DIR, "latest_test.json")
    
    if not os.path.exists(test_data_path):
        logger.error(f"测试数据不存在: {test_data_path}")
        return None
    
    # 加载JSON数据
    intent_examples = load_json(test_data_path)
    
    # 转换为列表格式
    test_data = []
    for intent_class, examples in intent_examples.items():
        for example in examples:
            test_data.append((example, intent_class))
    
    logger.info(f"加载测试数据: {len(test_data)} 条样本")
    return test_data

def main():
    """主函数：运行零样本分类器评估"""
    logger.info("=== 零样本分类器评估 ===")
    
    # 1. 初始化分类器
    classifier = ZeroShotIntentClassifier()
    
    # 2. 加载测试数据
    test_data = load_test_data()
    if test_data is None:
        logger.error("无法加载测试数据，退出")
        return
    
    # 3. 评估性能
    metrics = classifier.evaluate(test_data)
    
    # 4. 错误分析
    errors = classifier.analyze_errors(test_data[:100])  # 只分析前100个
    
    # 5. 保存结果
    results = {
        "experiment": "zero_shot_classification",
        "model": classifier.model_name,
        "num_classes": len(classifier.prototypes),
        "confidence_threshold": classifier.confidence_threshold,
        "metrics": metrics,
        "error_samples": errors[:10]  # 保存前10个错误示例
    }
    
    classifier.save_results(results)
    
    # 6. 打印结果表格
    metrics_table = []
    for intent_class in classifier.prototypes.keys():
        metrics_table.append({
            "类别": intent_class,
            "精确率": metrics['classification_report'][intent_class]['precision'],
            "召回率": metrics['classification_report'][intent_class]['recall'],
            "F1值": metrics['classification_report'][intent_class]['f1-score'],
            "支持数": metrics['classification_report'][intent_class]['support']
        })
    
    # 添加汇总行
    metrics_table.append({
        "类别": "汇总",
        "精确率": metrics['classification_report']['macro avg']['precision'],
        "召回率": metrics['classification_report']['macro avg']['recall'],
        "F1值": metrics['classification_report']['macro avg']['f1-score'],
        "支持数": metrics['classification_report']['macro avg']['support']
    })
    
    print_table(metrics_table, ["类别", "精确率", "召回率", "F1值", "支持数"])
    
    # 7. 交互测试
    logger.info("\n启动交互测试...")
    classifier.interactive_test()
    
    logger.info("零样本分类器评估完成！")
    return classifier

if __name__ == "__main__":
    # 运行评估
    classifier = main()
    
    # 如果评估失败，仍然提供交互测试
    if classifier is None:
        logger.info("初始化分类器进行交互测试...")
        classifier = ZeroShotIntentClassifier()
        classifier.interactive_test()