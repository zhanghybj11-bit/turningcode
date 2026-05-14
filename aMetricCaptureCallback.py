import json
from transformers import TrainerCallback

# 自定义回调类，用于实时捕获指标
class MetricCaptureCallback(TrainerCallback):
    def __init__(self):
        self.train_metrics = []  # 存储训练指标
        self.eval_metrics = []   # 存储评估指标

    def on_init_end(self, args, state, control, **kwargs):
        # 可以留空，也可以加日志
        # print("Trainer 初始化结束")
        pass

    def on_log(self, args, state, control, logs=None, **kwargs):
        """训练过程中每次日志输出时调用"""
        if logs is None:
            return
        
        '''  '''
        # print(f"训练日志：{logs}")
        # print(f"{args},.{state},.{control},.{kwargs},. ")
        # print(f"{state}")
        # if state.global_step == state.max_steps:
        #     return 
        
        # 区分训练和评估日志
        if 'loss' in logs and 'epoch' in logs and 'eval_loss' not in logs:
            # # 训练日志：提取loss、学习率、epoch等
            # train_log = {
            #     # "step": state.global_step,
            #     "epoch": logs.get("epoch"),
            #     "loss": logs.get("loss"),
            #     "grad_norm": logs.get("grad_norm"),
            #     "learning_rate": logs.get("learning_rate")
            # }
            # self.train_metrics.append(train_log)
            self.train_metrics.append(logs)
        elif 'eval_loss' in logs:
            
            # # 评估日志：提取评估指标
            # eval_log = {
            #     # "step": state.global_step,
            #     "epoch": logs.get("epoch"),
            #     "eval_loss": logs.get("eval_loss"),
            #     "eval_accuracy": logs.get("eval_accuracy"),
            #     "eval_precision": logs.get("eval_precision"),
            #     "eval_recall": logs.get("eval_recall"),
            #     "eval_f1": logs.get("eval_f1")
            # }
            # self.eval_metrics.append(eval_log)
            self.eval_metrics.append(logs)
        
    def save_metrics(self, output_dir: str):
            """保存指标到JSON文件"""
            import os
            os.makedirs(output_dir, exist_ok=True)
            
            with open(f"{output_dir}/train_metrics.json", "w") as f:
                json.dump(self.train_metrics, f, indent=2)
            
            with open(f"{output_dir}/eval_metrics.json", "w") as f:
                json.dump(self.eval_metrics, f, indent=2)