# train.py

import torch
import yaml
import os
from functools import partial
from transformers import Trainer, TrainingArguments, AutoModelForCausalLM, AutoProcessor
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMQFormer, SmolVLMVisionTransformer

from models.long_video_llm import LongVideoLLM
from data.video_dataset import MovieDataset, video_data_collate_fn

def main():
    with open("configs/train_config.yaml", 'r') as f:
        config = yaml.safe_load(f)

    # 1. 加载基础模型和处理器
    print("Loading base models and processor...")
    vision_encoder = SmolVLMVisionTransformer.from_pretrained(os.path.join(config['vision_model_path'], 'vision_encoder'))
    qformer = SmolVLMQFormer.from_pretrained(os.path.join(config['vision_model_path'], 'qformer'))
    llm = AutoModelForCausalLM.from_pretrained(config['model_name_or_path'], torch_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(config['vision_model_path'])
    processor.tokenizer = llm.tokenizer
    
    # 2. 实例化模型
    print("Instantiating LongVideoLLM...")
    model = LongVideoLLM(llm.config, vision_encoder, qformer, llm)
    
    # 3. 准备数据
    print("Loading dataset...")
    train_dataset = MovieDataset(
        annotations_file=config['train_annotations_file'], processor=processor, video_dir=config['video_dir'],
        num_clips=config['num_clips'], frames_per_clip=config['frames_per_clip']
    )
    collate_fn = partial(video_data_collate_fn, processor=processor)
    
    # --- STAGE 1: Train Aggregator & Projector ---
    print("\n" + "="*20 + " STAGE 1 " + "="*20)
    for name, param in model.named_parameters(): param.requires_grad = False
    for name, param in model.aggregator.named_parameters(): param.requires_grad = True
    for name, param in model.video_projector.named_parameters(): param.requires_grad = True
    
    stage1_args = TrainingArguments(
        output_dir=f"{config['output_dir']}/stage1",
        num_train_epochs=config['num_train_epochs_stage1'], learning_rate=config['learning_rate_stage1'],
        per_device_train_batch_size=config['per_device_train_batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'], bf16=config['bf16'],
        optim=config['optim'], lr_scheduler_type=config['lr_scheduler_type'], warmup_ratio=config['warmup_ratio'],
        logging_steps=config['logging_steps'], save_strategy=config['save_strategy'], save_total_limit=config['save_total_limit'],
        report_to=config['report_to'], run_name=config['run_name_stage1'], dataloader_num_workers=config['dataloader_num_workers'],
        remove_unused_columns=False
    )
    
    trainer_stage1 = Trainer(model=model, args=stage1_args, train_dataset=train_dataset, data_collator=collate_fn)
    trainer_stage1.train()
    trainer_stage1.save_model()
    
    # --- STAGE 2: Train Clip Encoder + Stage 1 parts ---
    print("\n" + "="*20 + " STAGE 2 " + "="*20)
    for param in model.clip_encoder.parameters(): param.requires_grad = True
        
    stage2_args = TrainingArguments(
        output_dir=f"{config['output_dir']}/stage2",
        num_train_epochs=config['num_train_epochs_stage2'], learning_rate=config['learning_rate_stage2'],
        per_device_train_batch_size=config['per_device_train_batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'], bf16=config['bf16'],
        optim=config['optim'], lr_scheduler_type=config['lr_scheduler_type'], warmup_ratio=config['warmup_ratio'],
        logging_steps=config['logging_steps'], save_strategy=config['save_strategy'], save_total_limit=config['save_total_limit'],
        report_to=config['report_to'], run_name=config['run_name_stage2'], dataloader_num_workers=config['dataloader_num_workers'],
        remove_unused_columns=False
    )
    
    trainer_stage2 = Trainer(model=model, args=stage2_args, train_dataset=train_dataset, data_collator=collate_fn)
    trainer_stage2.train(resume_from_checkpoint=f"{config['output_dir']}/stage1")
    trainer_stage2.save_model()
    
    print("\nTraining complete!")

if __name__ == "__main__":
    main()