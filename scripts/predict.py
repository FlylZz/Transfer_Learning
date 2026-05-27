"""
推理预测脚本 — 加载已训练模型，对单条中文文本进行情感分类

用法:
    python scripts/predict.py --text "这款产品非常好用" --model_type bert
    python scripts/predict.py --text "质量太差了，不推荐" --model_type bilstm
    python scripts/predict.py --input_file ./data/test.txt --output_file result.csv
    python scripts/predict.py --interactive              # 交互模式，逐条输入
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
from transformers import BertTokenizer, BertModel

from utils.config import Config, resolve_device
from models.classifier import BertClassifier
from models.bilstm import BiLSTMAttention


def load_model(model_type: str, model_path: str, device: torch.device, config: Config):
    """加载模型和分词器"""

    # ---- 分词器 ----
    tokenizer = BertTokenizer.from_pretrained(config.model.pretrained_path)

    # ---- 模型 ----
    if model_type == "bert":
        pretrained_bert = BertModel.from_pretrained(config.model.pretrained_path)
        pretrained_bert = pretrained_bert.to(device)
        model = BertClassifier(
            pretrained_model=pretrained_bert,
            num_classes=config.model.num_classes,
            hidden_size=config.model.hidden_size,
            freeze_bert=False,  # 推理时不影响
        )
    elif model_type == "bilstm":
        model = BiLSTMAttention(
            vocab_size=config.model.vocab_size,
            embed_dim=config.model.embed_dim,
            num_classes=config.model.num_classes,
        )
    else:
        raise ValueError(f"未知模型类型: {model_type}")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model, tokenizer


def predict_single(model, tokenizer, text: str, device: torch.device, max_length: int,
                   model_type: str = "bert"):
    """对单条文本进行预测，返回 (label, probability)"""
    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )

    input_ids = encoding["input_ids"].to(device)
    token_type_ids = encoding["token_type_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        if model_type == "bert":
            outputs = model(input_ids, token_type_ids, attention_mask)
        else:
            outputs = model(input_ids, token_type_ids, attention_mask)

    probs = torch.softmax(outputs, dim=1).squeeze(0)
    pred = torch.argmax(probs).item()
    confidence = probs[pred].item()

    label = "好评" if pred == 1 else "差评"
    return label, confidence


def main():
    parser = argparse.ArgumentParser(description="中文文本情感分类推理")
    parser.add_argument("--model_type", type=str, default="bert",
                        choices=["bert", "bilstm"], help="模型类型 (默认: bert)")
    parser.add_argument("--model_path", type=str, default=None,
                        help="模型权重路径 (默认: ./checkpoints/best_model.pth)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="设备 (默认: cuda)")
    parser.add_argument("--text", type=str, default=None,
                        help="待预测的文本")
    parser.add_argument("--input_file", type=str, default=None,
                        help="批量预测的输入文件 (每行一条文本)")
    parser.add_argument("--output_file", type=str, default=None,
                        help="批量预测结果输出文件 (.csv)")
    parser.add_argument("--interactive", action="store_true",
                        help="交互式逐条预测模式")
    parser.add_argument("--max_length", type=int, default=300,
                        help="最大序列长度 (默认: 300)")

    args = parser.parse_args()

    # ---- 加载配置 ----
    config = Config.from_yaml(
        os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml")
    )

    # ---- 设备 ----
    device = resolve_device(args.device)
    if device.type == "cuda":
        print(f"使用设备: {torch.cuda.get_device_name(0)}")
    else:
        print(f"使用设备: CPU")

    # ---- 模型路径 ----
    if args.model_path is None:
        if args.model_type == "bert":
            args.model_path = os.path.join(
                os.path.dirname(__file__), "..", "checkpoints", "best_model.pth"
            )
        else:
            args.model_path = os.path.join(
                os.path.dirname(__file__), "..", "checkpoints", "best_bilstm.pth"
            )
    args.model_path = os.path.normpath(args.model_path)

    # ---- 加载模型 ----
    print(f"加载模型: {args.model_path}")
    model, tokenizer = load_model(args.model_type, args.model_path, device, config)
    model_size = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {model_size:,}")

    # ================================================================
    # 模式 1: 单条预测
    # ================================================================
    if args.text is not None:
        label, confidence = predict_single(
            model, tokenizer, args.text, device, args.max_length, args.model_type
        )
        print("-" * 50)
        print(f"文本: {args.text[:80]}{'...' if len(args.text) > 80 else ''}")
        print(f"结果: {label}")
        print(f"置信度: {confidence:.4f}")

        # 反向概率
        other_prob = 1.0 - confidence
        other_label = "好评" if label == "差评" else "差评"
        print(f"({other_label} 概率: {other_prob:.4f})")
        print("-" * 50)
        return

    # ================================================================
    # 模式 2: 批量文件预测
    # ================================================================
    if args.input_file is not None:
        if not os.path.exists(args.input_file):
            print(f"错误: 输入文件不存在 - {args.input_file}")
            return

        with open(args.input_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        results = []
        for i, line in enumerate(lines, 1):
            label, confidence = predict_single(
                model, tokenizer, line, device, args.max_length, args.model_type
            )
            results.append((i, line[:50], label, confidence))
            if i % 50 == 0:
                print(f"已处理: {i}/{len(lines)}")

        # 输出到文件
        out_path = args.output_file or "predictions.csv"
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            import csv
            writer = csv.writer(f)
            writer.writerow(["序号", "文本片段", "预测", "置信度"])
            for row in results:
                writer.writerow(row)

        # 统计
        pos_count = sum(1 for r in results if r[2] == "好评")
        neg_count = len(results) - pos_count
        print(f"\n批量预测完成! 共 {len(results)} 条")
        print(f"  好评: {pos_count} ({pos_count/len(results)*100:.1f}%)")
        print(f"  差评: {neg_count} ({neg_count/len(results)*100:.1f}%)")
        print(f"  结果已保存至: {out_path}")
        return

    # ================================================================
    # 模式 3: 交互式预测
    # ================================================================
    if args.interactive:
        print("\n" + "=" * 50)
        print("  中文文本情感分类 — 交互式预测")
        print(f"  模型: {args.model_type}")
        print("  输入 'q' 或 'quit' 退出")
        print("=" * 50)
        while True:
            try:
                text = input("\n输入文本: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n退出.")
                break

            if text.lower() in ("q", "quit", "exit", ""):
                print("退出.")
                break

            label, conf = predict_single(
                model, tokenizer, text, device, args.max_length, args.model_type
            )
            print(f"  → {label} (置信度: {conf:.4f})")
        return

    # ================================================================
    # 无参数: 显示帮助
    # ================================================================
    parser.print_help()


if __name__ == "__main__":
    main()
