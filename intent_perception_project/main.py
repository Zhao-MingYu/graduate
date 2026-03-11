import argparse
from pathlib import Path
import sys
import json

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / 'src'))

try:
    from classifier_zero import ZeroShotClassifier
except ImportError:
    # 如果模块还不存在，先创建一个简单的演示版本
    print("警告: classifier_zero 模块尚未创建，使用演示模式...")
    
    class ZeroShotClassifier:
        def __init__(self, model_name: str = 'paraphrase-multilingual-MiniLM-L12-v2'):
            self.model_name = model_name
            print(f"初始化分类器，使用模型: {model_name}")
        
        def build_prototypes(self, intent_descriptions):
            print("构建原型向量...")
            self.prototypes = {}
            for intent, description in intent_descriptions.items():
                self.prototypes[intent] = f"原型_{intent}"
            print(f"已构建 {len(self.prototypes)} 个原型")
        
        def predict(self, text: str, intents=None):
            print(f"预测文本: {text}")
            
            # 模拟预测逻辑
            import random
            all_intents = list(self.prototypes.keys()) if intents is None else intents
            predicted = random.choice(all_intents)
            confidence = random.uniform(0.7, 0.95)
            
            return {
                'predicted_intent': predicted,
                'confidence': confidence,
                'all_scores': {intent: random.random() for intent in all_intents}
            }

def load_prompts():
    """加载prompts配置"""
    prompts_path = Path(__file__).parent / 'configs' / 'prompts.json'
    if prompts_path.exists():
        with open(prompts_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        # 返回默认配置
        print(f"警告: 配置文件 {prompts_path} 不存在，使用默认配置")
        return {
            "intent_descriptions": {
                "weather_query": "查询天气相关信息，如温度、湿度、降水等",
                "music_play": "播放音乐、歌曲或音频内容",
                "restaurant_reservation": "预订餐厅、订位或查询餐厅信息",
                "flight_booking": "预订机票、查询航班信息",
                "shopping_assistant": "购物相关，如商品查询、比价、下单"
            }
        }

def main():
    parser = argparse.ArgumentParser(description="意图识别系统")
    parser.add_argument('--mode', type=str, choices=['generate', 'train', 'eval', 'predict'], 
                       default='predict', help='运行模式')
    parser.add_argument('--text', type=str, help='要分类的文本')
    parser.add_argument('--config', type=str, default='configs/prompts.json', help='配置文件路径')
    args = parser.parse_args()
    
    print(f"模式: {args.mode}")
    
    if args.mode == 'generate':
        print("数据生成功能尚未实现")
        # 这里可以调用数据生成函数
        
    elif args.mode == 'train':
        print("训练功能尚未实现")
        # 这里可以调用训练函数
        
    elif args.mode == 'eval':
        print("评估功能尚未实现")
        # 这里可以调用评估函数
        
    elif args.mode == 'predict':
        if not args.text:
            print("错误: predict 模式需要 --text 参数")
            parser.print_help()
            return
        
        print(f"输入文本: {args.text}")
        
        # 加载配置
        config = load_prompts()
        intent_descriptions = config.get('intent_descriptions', {})
        
        if not intent_descriptions:
            print("错误: 没有找到意图描述")
            return
        
        # 初始化分类器
        classifier = ZeroShotClassifier()
        classifier.build_prototypes(intent_descriptions)
        
        # 预测
        result = classifier.predict(args.text)
        
        # 输出结果
        print("\n" + "="*50)
        print(f"预测结果: {result['predicted_intent']}")
        print(f"置信度: {result['confidence']:.2%}")
        print("\n所有意图的得分:")
        for intent, score in result['all_scores'].items():
            print(f"  {intent}: {score:.3f}")
        print("="*50)
        
    else:
        print(f"未知模式: {args.mode}")
        parser.print_help()

if __name__ == "__main__":
    main()