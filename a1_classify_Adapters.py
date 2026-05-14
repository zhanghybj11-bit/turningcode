import evaluate
from datasets import load_dataset
from transformers import (
  AutoModelForSequenceClassification, 
AutoTokenizer, DataCollatorWithPadding, TrainingArguments, 
Trainer, 
HfArgumentParser,
)
from peft import LoraConfig, TaskType, AdaLoraConfig
from peft import get_peft_model
import torch

#数据处理
# data_file = "./Aug_eda_file-test7-ok.csv" # 数据文件路径  Eda
# data_file = "./Aug_model_file-test7-ok.csv" # 数据文件路径 model
# data_file = "./Aug_tran_file-test7_ok.csv" # 数据文件路径  Tran
data_file = "./file-test7.csv" # 数据文件路径 Data128
# 加载数据集
dataset = load_dataset("csv", data_files=data_file)
dataset = dataset.filter(lambda x: x["review"] is not None)
# print(dataset)
datasets = dataset["train"].train_test_split(0.2)
# print(dataset)


#模型
#model_name = "hfl/Chinese-PERT-large" # 参数PyTorch/TensorFlow2- 1.2G  分类任务上，比MacBERT、LERT、RoBERTa-wwm-ext-large略低
#model_name = "hfl/chinese-macbert-large" # 参数 324M  比RoBERTa-wwm-ext-large略微提高0.1-0.5%
#model_name = "hfl/chinese-lert-large" # 参数PyTorch/TensorFlow2- 1.2G Chinese-LERT-large比RoBERTa-wwm-ext-large，单句文本分类上不相上下；句对分类，不同数据集高0.6-0.9%

# model_name = "nghuyong/ernie-3.0-xbase-zh" #	20-layer, 1024-hidden, 16-heads, 296M parameters.  

# model_name = "hfl/chinese-bert-wwm-ext" # 参数110M
# model_name = "hfl/chinese-roberta-wwm-ext" # 参数102M
model_name = "hfl/chinese-roberta-wwm-ext-large" #参数325M

# tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, 
                                          padding=True, 
                                          truncation=True, 
                                          return_tensors="pt")

# 数据集处理
def process_function(examples):
  tokenized_examples = tokenizer(examples["review"], max_length=128, truncation=True, padding=True)
  tokenized_examples["labels"] = examples["label"]
  # print("*************--tokenized_examples-**********")
  # print(tokenized_examples[0])
  return tokenized_examples

col_to_delete = ['ID', 'label_name', 'review', 'label']
tokenized_datasets = datasets.map(process_function, batched=True, remove_columns=col_to_delete)
# print("-----tokenized_datasets-----")
# print(tokenized_datasets['train'][0])

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 构建评估函数
accuracy_metric = evaluate.load("accuracy")
precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")
f1_metric = evaluate.load("f1")
def compute_metrics(eval_pred):

  predictions, labels = eval_pred
  predictions = predictions.argmax(axis=-1)

  accuracy = accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"]
  precision = precision_metric.compute(predictions=predictions, references=labels,
                              average="micro")["precision"]
  recall = recall_metric.compute(predictions=predictions, references=labels,
                            average="micro")["recall"]
  f1 = f1_metric.compute(predictions=predictions, references=labels,
                        average="micro")["f1"]
  print("++++++++++++++++++++++++++++++++++")
  print("precision=%f"% precision + " recall=%f"% recall + " f1=%f"% f1 +" accuracy=%f" % accuracy )
  return {"precision": precision, "recall": recall, "f1": f1,"accuracy": accuracy}
  # return accuracy_metric.compute(predictions=predictions, references=labels)


# 加载模型
from adapters import AutoAdapterModel, DoubleSeqBnConfig, ParBnConfig, AdapterPlusConfig
config = DoubleSeqBnConfig() # Adapter
# config = ParBnConfig()  # Parallel Adapter
# config = AdapterPlusConfig()  # Adapter+

model = AutoAdapterModel.from_pretrained(
        model_name,
        config=config,
)
model.add_classification_head("classify_certification", num_labels=3)
model.add_adapter("classify_certification", config=config)
model.set_active_adapters("classify_certification")
model.train_adapter("classify_certification")

#训练模型
#训练参数设定
from datetime import datetime
now = datetime.now()
time_str = now.strftime('%H%M%S')
date_str = now.strftime('%m%d')

args = TrainingArguments(
  # output_dir=f"./{date_str}/Adapter_epo15_Tran640_{model_name.split('/')[-1]}_{time_str}",  #定义临时数据保存路径
  output_dir=f"./{date_str}",  #定义临时数据保存路径
  learning_rate=1e-4, #定义学习率 2e-5
  per_device_train_batch_size=8, #定义测试和训练时的批次大小
  per_device_eval_batch_size=8,
  num_train_epochs=15,  #定义共训练几个轮次
  weight_decay=0.01,   #加入参数权重衰减，防止过拟合
  warmup_ratio= 0.1,
  max_grad_norm= 0.3,
  # logging_steps=10,
  eval_strategy = "epoch", #训练期间采用的评估策略，可取值为no、epoch、steps   
  save_strategy = "epoch",  #定义模型保存策略，可取值为no、epoch、steps 
  load_best_model_at_end=True,
  metric_for_best_model="accuracy", #选择最佳模型的度量标准
  logging_strategy = "epoch",
  # report_to="wandb",
  report_to="none",
  fp16=False
)

from swanlab.integration.transformers import SwanLabCallback
newModelNm =model_name.replace("hfl/chinese-", "").replace("-wwm-ext", "").replace("nghuyong/", "").replace("-xbase-zh", "")
swanlab_callback = SwanLabCallback(project="Tun128_ep15", experiment_name=f"Adapter_{newModelNm}_{time_str}")
from aMetricCaptureCallback import *
metric_callback = MetricCaptureCallback()

from adapters import AdapterTrainer
trainer = AdapterTrainer(
  model,
  args,
  train_dataset=tokenized_datasets["train"],  #用于训练的数据集
  eval_dataset=tokenized_datasets["test"],    #用于评估的数据集
  processing_class=tokenizer,                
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

# 保存了已经训练的模型全部
# trainer.save_model(trainer.args.output_dir)
# 仅保存了已经训练的增量PEFT权重
# model.save_pretrained(trainer.args.output_dir)

output_dir=f"./Tun128_ep15_Adapter_{newModelNm}/{model_name.split('/')[-1]}{time_str}" #定义临时数据保存路径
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
