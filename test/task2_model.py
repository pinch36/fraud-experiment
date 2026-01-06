import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from tqdm import tqdm
from typing import List, Dict


class Config:
    def __init__(self):
        # 数据相关配置
        self.data_path = r"训练集结果_test_change.csv"
        self.output_path = r"诈骗识别结果_test_change.csv"
        self.label_col = "is_fraud"
        self.input_cols = [
            "specific_dialogue_content",
            "interaction_strategy",
            "call_type"
        ]

        # 模型相关配置
        self.model_path = r"D:\models\bert-base-chinese"
        self.num_labels = 2  # 二分类（0=非诈骗，1=诈骗）
        self.max_seq_len = 512
        self.batch_size = 16

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda":
            raise EnvironmentError("未检测到GPU！")

        # Prompt模板
        self.prompt_template = """对话内容：{dialogue}
交互策略：{strategy}
通话类型：{call_type}
任务：判断上述对话是否为诈骗场景，仅输出0（不是诈骗）或1（是诈骗），无需其他文字。"""


def load_and_process_data(config: Config) -> Dict[str, pd.DataFrame | List[str]]:
    try:
        df = pd.read_csv(
            config.data_path,
            usecols=config.input_cols + [config.label_col],
            encoding="utf-8"
        )
    except FileNotFoundError:
        raise FileNotFoundError(f"数据文件不存在！路径：{config.data_path}")
    except Exception as e:
        raise Exception(f"数据读取失败：{str(e)}")

    # 处理空值
    df[config.input_cols] = df[config.input_cols].fillna("未知")
    df[config.label_col] = df[config.label_col].map({True: 1, False: 0, 1: 1, 0: 0})
    df = df.dropna(subset=[config.label_col])

    # 拼接Prompt
    prompts = []
    for _, row in df.iterrows():
        prompt = config.prompt_template.format(
            dialogue=row["specific_dialogue_content"],
            strategy=row["interaction_strategy"],
            call_type=row["call_type"]
        )
        prompts.append(prompt)

    return {"raw_data": df, "prompts": prompts}


def load_bert_model(config: Config) -> tuple[BertTokenizer, BertForSequenceClassification]:
    try:
        tokenizer = BertTokenizer.from_pretrained(config.model_path)
        model = BertForSequenceClassification.from_pretrained(
            config.model_path,
            num_labels=config.num_labels
        ).to(config.device)
        model.eval()
        return tokenizer, model
    except Exception as e:
        raise Exception(f"模型加载失败！检查路径或模型完整性：{str(e)}")


def model_inference_with_progress(
        config: Config,
        tokenizer: BertTokenizer,
        model: BertForSequenceClassification,
        prompts: List[str]
) -> List[int]:
    predictions = []
    total_samples = len(prompts)
    total_batches = (total_samples + config.batch_size - 1) // config.batch_size

    with tqdm(total=total_batches, desc="模型推理进度", unit="批") as pbar:
        for i in range(0, total_samples, config.batch_size):
            batch_prompts = prompts[i:i + config.batch_size]

            inputs = tokenizer(
                batch_prompts,
                max_length=config.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            ).to(config.device)

            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                batch_preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()

            predictions.extend(batch_preds)
            pbar.update(1)

    return predictions


def calculate_accuracy_and_save(config: Config, raw_data: pd.DataFrame, predictions: List[int]):
    if len(predictions) != len(raw_data):
        raise ValueError(f"预测结果长度（{len(predictions)}）与数据长度（{len(raw_data)}）不匹配！")

    result_df = raw_data.copy()
    result_df["模型预测结果"] = predictions
    result_df["预测是否正确"] = (result_df["模型预测结果"] == result_df[config.label_col]).astype(int)

    # 计算正确率
    correct_count = result_df["预测是否正确"].sum()
    total_count = len(result_df)
    accuracy = (correct_count / total_count) * 100

    # 输出正确率到终端
    print("\n" + "=" * 60)
    print(f"模型正确率统计：")
    print(f"- 总样本数：{total_count}")
    print(f"- 预测正确数：{correct_count}")
    print(f"- 预测错误数：{total_count - correct_count}")
    print(f"- 正确率：{accuracy:.2f}%")
    print("=" * 60 + "\n")

    # 保存结果
    try:
        result_df.to_csv(
            config.output_path,
            index=False,
            encoding="utf-8-sig"
        )
        print(f"完整结果已保存至：{config.output_path}")
    except Exception as e:
        raise Exception(f"结果保存失败：{str(e)}")


def main():
    print("=" * 60)
    print("诈骗对话识别任务启动！")
    print(f"当前设备：{config.device}")
    print("=" * 60 + "\n")

    # 步骤1：加载并处理数据
    print("1/4 加载数据并拼接Prompt...")
    data_dict = load_and_process_data(config)
    raw_data = data_dict["raw_data"]
    prompts = data_dict["prompts"]
    print(f"成功加载 {len(raw_data)} 条有效数据")

    # 步骤2：加载BERT模型
    print("\n2/4 加载BERT模型...")
    tokenizer, model = load_bert_model(config)
    print("模型加载完成，已移动到GPU")

    # 步骤3：推理
    print("\n3/4 模型推理中...")
    predictions = model_inference_with_progress(config, tokenizer, model, prompts)
    print("推理完成！")

    # 步骤4：计算正确率并保存结果
    print("\n4/4 计算正确率并保存结果...")
    calculate_accuracy_and_save(config, raw_data, predictions)

    print("\n" + "=" * 60)
    print("任务全部完成！")
    print("=" * 60)


if __name__ == "__main__":
    config = Config()
    main()