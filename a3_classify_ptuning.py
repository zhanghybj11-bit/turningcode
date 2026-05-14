# CUDA_LAUNCH_BLOCKING=1 
import evaluate
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, TrainingArguments, Trainer, AutoModelForCausalLM
from peft import LoraConfig, TaskType
from peft import get_peft_model, PromptTuningInit, PromptTuningConfig, TaskType, PromptEncoderConfig, PrefixTuningConfig, IA3Config
import numpy as np
import torch

# 加载数据集
# data_file = "./Aug_tran_file-test7_ok.csv" # 数据文件路径，数据需要提前下载
data_file = "./file-test7.csv" # 数据文件路径，数据需要提前下载

dataset = load_dataset("csv", data_files=data_file)
dataset = dataset.filter(lambda x: x["review"] is not None)
datasets = dataset["train"].train_test_split(0.2)

# model
# model_name = "Qwen/Qwen2.5-0.5B-Instruct"
# model_name = "Qwen/Qwen2.5-1.5B-Instruct"
model_name = "hfl/chinese-roberta-wwm-ext-large" #参数325M


# 加载分词器--------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="right")
if getattr(tokenizer, "pad_token_id") is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

# 数据集处理
def preprocess_function(examples):
    return tokenizer(examples['review'], truncation=True, padding=True, max_length=128)

col_to_delete = ['ID', 'label_name', 'review']
tokenized_datasets = datasets.map(
    preprocess_function, 
    batched=True, 
    remove_columns=col_to_delete
    )
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")

# 序列填充
data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")

#加载模型
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, 
    num_labels=3
    )
if getattr(model.config, "pad_token_id") is None:
    model.config.pad_token_id = model.config.eos_token_id


#设定
# P-Tuning
tuning_type = "P-Tuning"
peft_config = PromptEncoderConfig(
    task_type=TaskType.SEQ_CLS, 
    num_virtual_tokens=20, 
    encoder_hidden_size=128,
    #encoder_reparameterization_type=PromptEncoderReparameterizationType.LSTM,
    encoder_dropout=0.1, 
    encoder_num_layers=5,
)

# # prefix tuning 
# tuning_type = "PrefixTuning"
# peft_config = PrefixTuningConfig(
#     task_type=TaskType.SEQ_CLS, 
#     num_virtual_tokens=20
#   )

# # prompt tuning
# tuning_type = "PromptTuning"
# prompt_tuning_init_text = "根据内容进行分类，区分其需要建筑工程施工总承包资质是一级、二级、三级.\n"
# peft_config = PromptTuningConfig(
#     task_type=TaskType.SEQ_CLS, 
#     prompt_tuning_init=PromptTuningInit.TEXT,
#     num_virtual_tokens=len(tokenizer(prompt_tuning_init_text)["input_ids"]),
#     prompt_tuning_init_text=prompt_tuning_init_text,
#     tokenizer_name_or_path=model_name,
# )

# tuning_type = "IA3"
# peft_config = IA3Config(
#     task_type=TaskType.SEQ_CLS,
#     inference_mode=False, 
#     )

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
model.to(device)
print(device)

# 设定评估指标
def compute_metrics(eval_pred):
    # HF `evaluate` 包已支持我们所要的所有指标
    precision_metric = evaluate.load("precision")
    recall_metric = evaluate.load("recall")
    f1_metric= evaluate.load("f1")
    accuracy_metric = evaluate.load("accuracy")

    logits, labels = eval_pred
    # eval_pred 是模型返回的预测值和实际值元组
    predictions = np.argmax(logits, axis=-1)
    accuracy = accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"]
    precision = precision_metric.compute(predictions=predictions, references=labels,
                              average="micro")["precision"]
    recall = recall_metric.compute(predictions=predictions, references=labels,
                            average="micro")["recall"]
    f1 = f1_metric.compute(predictions=predictions, references=labels,
                        average="micro")["f1"]
    
    # print("++++++++++++++++++++++++++++++++++")
    # print("precision=%f"% precision + " recall=%f"% recall + " f1=%f"% f1 +" accuracy=%f" % accuracy )
    return {"precision": precision, "recall": recall, "f1-score": f1, 'accuracy': accuracy}


#设置训练参数、训练----------------------------------------
from datetime import datetime
now = datetime.now()
time_str = now.strftime('%H%M%S')
date_str = now.strftime('%m-%d')

training_args = TrainingArguments(
    output_dir=f"./{date_str}", 
    learning_rate=1e-4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=15,
    weight_decay=0.01,
    warmup_ratio= 0.1,
    max_grad_norm= 0.3,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy", #选择最佳模型的度量标准
    logging_strategy = "epoch",
    # report_to="wandb",
    report_to="none",
    fp16=False,
)

from swanlab.integration.transformers import SwanLabCallback
newModelNm =model_name.replace("hfl/chinese-", "").replace("-wwm-ext", "").replace("nghuyong/", "").replace("-xbase-zh", "")
swanlab_callback = SwanLabCallback(project="Tun128_ep15", experiment_name=f"{tuning_type}_{newModelNm}_{time_str}")
from aMetricCaptureCallback import *
metric_callback = MetricCaptureCallback()

trainer = Trainer(
  model,
  training_args,
  train_dataset=tokenized_datasets["train"],  #用于训练的数据集
  eval_dataset=tokenized_datasets["test"],    #用于评估的数据集
  tokenizer=tokenizer,                
  compute_metrics=compute_metrics,   #评估时计算指标的函数
  data_collator=DataCollatorWithPadding(tokenizer=tokenizer)
  ,callbacks=[swanlab_callback, metric_callback]
)

print("-new-------------------------------------------------"+model_name)
# 当前GPU信息
gpu_stats = torch.cuda.get_device_properties(0)
# 当前模型内存占用
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
# GPU最大内存
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
# print
print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"{start_gpu_memory} GB of memory reserved.")

# 训练与评估
trainer_stats = trainer.train()
trainer.evaluate()

# 仅保存了已经训练的增量PEFT权重
# model.save_pretrained(trainer.args.output_dir)
output_dir=f"./Tun128_ep15_{tuning_type}_{newModelNm}/{model_name.split('/')[-1]}{time_str}" #定义临时数据保存路径
print(output_dir)
metric_callback.save_metrics(output_dir)
print("指标已保存到"+output_dir)

# 计算总的GPU使用内存（单位：GB）
used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
# 计算LoRA模型使用的GPU内存（单位：GB）
used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
# 计算总的GPU内存使用百分比
used_percentage = round(used_memory / max_memory * 100, 3)
# 计算LoRA模型的GPU内存使用百分比
lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)

print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
print(f"{round(trainer_stats.metrics['train_runtime'] / 60, 2)} minutes used for training.")
print(f"Peak reserved memory = {used_memory} GB.")
print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
print(f"Peak reserved memory % of max memory = {used_percentage} %.")
print(f"Peak reserved memory for training % of max memory = {lora_percentage} %.")

'''
'''  
