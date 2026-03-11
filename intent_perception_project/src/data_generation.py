"""
数据生成模块 - 使用大模型生成训练和测试数据
"""
import os
import json
import time
import random
from typing import List, Dict, Any, Tuple
from openai import OpenAI
from dotenv import load_dotenv
import pandas as pd
from src.utils import ensure_dir, save_json, load_json, Timer, logger
import configs.settings as settings
from typing import List, Dict, Any, Tuple
# 加载环境变量
load_dotenv()

class DataGenerator:
    """数据生成器类"""
    
    def __init__(self, api_key: str = None, model: str = "gpt-3.5-turbo"):
        """
        初始化数据生成器
        
        Args:
            api_key: OpenAI API密钥，如果为None则从环境变量读取
            model: 使用的模型名称
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("未提供API密钥，请在.env文件中设置OPENAI_API_KEY")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.prompts = load_json("configs/prompts.json")
        logger.info(f"初始化DataGenerator，使用模型: {model}")
    
    def call_llm(self, prompt: str, max_tokens: int = 500, 
                temperature: float = 0.7) -> str:
        """
        调用LLM API
        
        Args:
            prompt: 提示词
            max_tokens: 最大生成长度
            temperature: 温度参数
            
        Returns:
            LLM返回的文本
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的对话数据生成助手。"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                n=1
            )
            return response.choices[0].message.content.strip()
        
        except Exception as e:
            logger.error(f"调用LLM失败: {e}")
            raise
    
    def generate_single_examples(self, intent_class: str, 
                                num_samples: int = 20) -> List[str]:
        """
        生成单个意图类别的例句
        
        Args:
            intent_class: 意图类别
            num_samples: 生成样本数量
            
        Returns:
            例句列表
        """
        definition = self.prompts["intent_definitions"][intent_class]
        prompt_template = self.prompts["data_generation_prompts"]["few_shot_examples"]
        
        prompt = prompt_template.format(
            intent_class=intent_class,
            definition=definition,
            num_samples=num_samples
        )
        
        logger.info(f"生成 {intent_class} 的 {num_samples} 个例句...")
        
        with Timer(f"生成{intent_class}例句"):
            response = self.call_llm(prompt, max_tokens=1000)
        
        try:
            # 尝试解析JSON响应
            examples = json.loads(response)
            if not isinstance(examples, list):
                examples = [line.strip() for line in response.split('\n') if line.strip()]
            
            # 清理数据
            cleaned_examples = []
            for example in examples:
                if isinstance(example, str) and example:
                    # 移除引号和编号
                    clean_example = example.strip().strip('"').strip("'")
                    if clean_example.startswith(('1.', '2.', '3.', '- ', '* ')):
                        clean_example = clean_example.split('.', 1)[1].strip() if '.' in clean_example else clean_example[2:].strip()
                    cleaned_examples.append(clean_example)
            
            logger.info(f"成功生成 {len(cleaned_examples)} 个 {intent_class} 例句")
            return cleaned_examples[:num_samples]
        
        except json.JSONDecodeError:
            logger.warning(f"JSON解析失败，使用文本解析: {response[:100]}...")
            # 如果不是JSON，按行分割
            lines = [line.strip() for line in response.split('\n') if line.strip()]
            return lines[:num_samples]
    
    def generate_all_intent_data(self, intents: List[str] = None, 
                                samples_per_class: int = 20) -> Dict[str, List[str]]:
        """
        生成所有意图类别的数据
        
        Args:
            intents: 意图类别列表，如果为None则使用配置中的类别
            samples_per_class: 每类样本数量
            
        Returns:
            字典：{意图类别: 例句列表}
        """
        if intents is None:
            intents = settings.INTENT_CLASSES
        
        all_data = {}
        
        for intent in intents:
            logger.info(f"开始生成 {intent} 数据...")
            
            # 分批生成以避免API限制
            batch_size = min(10, samples_per_class)
            batches = samples_per_class // batch_size
            remainder = samples_per_class % batch_size
            
            examples = []
            
            for i in range(batches):
                batch_examples = self.generate_single_examples(intent, batch_size)
                examples.extend(batch_examples)
                logger.info(f"批次 {i+1}/{batches} 完成: {len(batch_examples)} 个例句")
                
                # 添加延迟避免API限制
                if i < batches - 1 or remainder > 0:
                    time.sleep(1)
            
            if remainder > 0:
                remainder_examples = self.generate_single_examples(intent, remainder)
                examples.extend(remainder_examples)
                logger.info(f"剩余批次完成: {len(remainder_examples)} 个例句")
            
            all_data[intent] = examples[:samples_per_class]
            logger.info(f"{intent} 数据生成完成，共 {len(all_data[intent])} 个例句")
        
        return all_data
    
    def generate_multi_turn_dialogues(self, intent_class: str, 
                                     num_dialogues: int = 10) -> List[Dict]:
        """
        生成多轮对话数据
        
        Args:
            intent_class: 目标意图类别
            num_dialogues: 对话数量
            
        Returns:
            对话列表，每个对话包含多轮和标签
        """
        definition = self.prompts["intent_definitions"][intent_class]
        scenes = self.prompts["scenes"]
        dialogues = []
        
        for i in range(num_dialogues):
            scene = random.choice(scenes)
            target_turn = random.randint(2, 4)  # 目标出现在第2-4轮
            
            prompt_template = self.prompts["data_generation_prompts"]["multi_turn"]
            prompt = prompt_template.format(
                intent_class=intent_class,
                definition=definition,
                scene=scene,
                target_turn=target_turn
            )
            
            logger.info(f"生成多轮对话 {i+1}/{num_dialogues}: {intent_class} - {scene}")
            
            with Timer(f"生成对话{i+1}"):
                response = self.call_llm(prompt, max_tokens=800)
            
            try:
                dialogue_data = json.loads(response)
                dialogues.append(dialogue_data)
                time.sleep(0.5)  # 避免API限制
            
            except json.JSONDecodeError:
                logger.warning(f"对话 {i+1} JSON解析失败，跳过")
                continue
        
        logger.info(f"成功生成 {len(dialogues)} 个 {intent_class} 多轮对话")
        return dialogues
    
    def augment_data(self, examples: List[str], intent_class: str, 
                    augment_factor: int = 3) -> List[str]:
        """
        数据增强：通过改写扩展数据
        
        Args:
            examples: 原始例句列表
            intent_class: 意图类别
            augment_factor: 增强倍数
            
        Returns:
            增强后的例句列表
        """
        augmented_examples = examples.copy()
        definition = self.prompts["intent_definitions"][intent_class]
        
        for i, example in enumerate(examples[:5]):  # 只增强前5个示例
            prompt_template = self.prompts["data_augmentation"]["paraphrase"]
            prompt = prompt_template.format(
                sentence=example,
                intent_class=intent_class
            )
            
            try:
                response = self.call_llm(prompt, max_tokens=300)
                paraphrases = json.loads(response)
                
                if isinstance(paraphrases, list):
                    augmented_examples.extend(paraphrases[:augment_factor])
                
                logger.info(f"增强示例 {i+1}: {example[:30]}...")
                time.sleep(0.3)
            
            except Exception as e:
                logger.warning(f"示例 {i+1} 增强失败: {e}")
                continue
        
        logger.info(f"数据增强完成: {len(examples)} -> {len(augmented_examples)}")
        return augmented_examples
    
    def validate_examples(self, examples: List[str], intent_class: str) -> List[str]:
        """
        验证生成的例句是否符合意图定义
        
        Args:
            examples: 待验证的例句列表
            intent_class: 意图类别
            
        Returns:
            验证通过的例句列表
        """
        definition = self.prompts["intent_definitions"][intent_class]
        valid_examples = []
        
        prompt_template = self.prompts["data_generation_prompts"]["validation"]
        
        for i, example in enumerate(examples):
            prompt = prompt_template.format(
                intent_class=intent_class,
                definition=definition,
                sentence=example
            )
            
            try:
                response = self.call_llm(prompt, max_tokens=10).strip()
                
                if response in ['是', 'yes', 'Yes', 'YES', 'true', 'True']:
                    valid_examples.append(example)
                else:
                    logger.debug(f"验证失败: {example[:30]}...")
                
                # 每10个验证休息一下
                if (i + 1) % 10 == 0:
                    time.sleep(1)
            
            except Exception as e:
                logger.warning(f"验证示例 {i+1} 时出错: {e}")
                # 出错时暂时保留
                valid_examples.append(example)
        
        validation_rate = len(valid_examples) / len(examples) if examples else 0
        logger.info(f"{intent_class} 验证通过率: {validation_rate:.2%} ({len(valid_examples)}/{len(examples)})")
        
        return valid_examples
    
    def save_data(self, data: Dict[str, List[str]], data_type: str = "train"):
        """
        保存生成的数据
        
        Args:
            data: 数据字典
            data_type: 数据类型，如 "train", "test"
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # 保存为JSON
        json_path = os.path.join(settings.RAW_DATA_DIR, f"{data_type}_data_{timestamp}.json")
        save_json(data, json_path)
        
        # 同时保存为CSV格式
        csv_data = []
        for intent_class, examples in data.items():
            for example in examples:
                csv_data.append({
                    "text": example,
                    "intent": intent_class,
                    "source": "generated",
                    "timestamp": timestamp
                })
        
        if csv_data:
            import pandas as pd
            df = pd.DataFrame(csv_data)
            csv_path = os.path.join(settings.RAW_DATA_DIR, f"{data_type}_data_{timestamp}.csv")
            df.to_csv(csv_path, index=False, encoding='utf-8')
            logger.info(f"保存CSV文件: {csv_path}, {len(df)} 条记录")
        
        # 更新最新数据引用
        latest_path = os.path.join(settings.RAW_DATA_DIR, f"latest_{data_type}.json")
        save_json(data, latest_path)
        
        logger.info(f"数据保存完成: {json_path}")
        return json_path

def main():
    """主函数：生成训练和测试数据"""
    logger.info("开始数据生成流程...")
    
    # 确保目录存在
    ensure_dir(settings.RAW_DATA_DIR)
    
    # 初始化生成器
    generator = DataGenerator(model="gpt-3.5-turbo")
    
    # 1. 生成训练数据（少样本）
    logger.info("=== 生成训练数据（少样本）===")
    train_data = generator.generate_all_intent_data(
        intents=settings.INTENT_CLASSES,
        samples_per_class=settings.SAMPLES_PER_CLASS
    )
    
    # 验证训练数据
    validated_train_data = {}
    for intent, examples in train_data.items():
        validated_examples = generator.validate_examples(examples, intent)
        validated_train_data[intent] = validated_examples
    
    # 保存训练数据
    train_path = generator.save_data(validated_train_data, "train")
    
    # 2. 生成测试数据
    logger.info("\n=== 生成测试数据 ===")
    test_data = generator.generate_all_intent_data(
        intents=settings.INTENT_CLASSES,
        samples_per_class=settings.TEST_SAMPLES_PER_CLASS
    )
    
    # 保存测试数据
    test_path = generator.save_data(test_data, "test")
    
    # 3. 生成多轮对话数据（可选）
    logger.info("\n=== 生成多轮对话数据 ===")
    multi_turn_data = {}
    for intent in settings.INTENT_CLASSES[:2]:  # 只生成前两类作为示例
        dialogues = generator.generate_multi_turn_dialogues(intent, num_dialogues=5)
        multi_turn_data[intent] = dialogues
    
    multi_turn_path = os.path.join(settings.RAW_DATA_DIR, f"multi_turn_{time.strftime('%Y%m%d_%H%M%S')}.json")
    save_json(multi_turn_data, multi_turn_path)
    
    # 4. 生成数据统计报告
    logger.info("\n=== 数据生成统计 ===")
    stats = {
        "生成时间": time.strftime("%Y-%m-%d %H:%M:%S"),
        "训练数据": {intent: len(examples) for intent, examples in validated_train_data.items()},
        "测试数据": {intent: len(examples) for intent, examples in test_data.items()},
        "总训练样本": sum(len(examples) for examples in validated_train_data.values()),
        "总测试样本": sum(len(examples) for examples in test_data.values()),
        "多轮对话": {intent: len(dialogues) for intent, dialogues in multi_turn_data.items()}
    }
    
    stats_path = os.path.join(settings.RAW_DATA_DIR, f"generation_stats_{time.strftime('%Y%m%d_%H%M%S')}.json")
    save_json(stats, stats_path)
    
    # 打印统计信息
    from src.utils import print_table
    stats_table = []
    for intent in settings.INTENT_CLASSES:
        stats_table.append({
            "意图类别": intent,
            "训练样本": len(validated_train_data.get(intent, [])),
            "测试样本": len(test_data.get(intent, [])),
            "多轮对话": len(multi_turn_data.get(intent, []))
        })
    
    print_table(stats_table, ["意图类别", "训练样本", "测试样本", "多轮对话"])
    
    logger.info("数据生成流程完成！")
    return {
        "train_data": validated_train_data,
        "test_data": test_data,
        "multi_turn_data": multi_turn_data,
        "stats": stats
    }

if __name__ == "__main__":
    # 如果没有API密钥，使用模拟数据
    if not os.getenv("OPENAI_API_KEY"):
        logger.warning("未找到OPENAI_API_KEY，使用模拟数据")
        
        # 创建模拟数据
        mock_data = {
            "闲聊": ["今天天气真好", "你吃饭了吗", "周末有什么计划", "最近怎么样", "你好呀"],
            "查询": ["北京明天多少度", "什么是人工智能", "会议几点开始", "我的快递到哪了", "今天星期几"],
            "推断": ["如果明天下雨，比赛会取消吗", "既然他迟到了，说明路上堵车", "根据这些数据，销售额会增长", "为什么会出现这种情况"],
            "决策": ["选A还是选B好", "这两个方案哪个更合适", "我们定这个计划对吗", "我决定买这个了", "哪个颜色更好看"],
            "建议": ["我该怎么办", "你能推荐一下吗", "有什么好的建议", "怎样才能提高效率", "如何学习Python"]
        }
        
        ensure_dir(settings.RAW_DATA_DIR)
        save_json(mock_data, os.path.join(settings.RAW_DATA_DIR, "mock_train_data.json"))
        save_json(mock_data, os.path.join(settings.RAW_DATA_DIR, "mock_test_data.json"))
        
        logger.info("已生成模拟数据")
    
    else:
        # 运行真实数据生成
        main()