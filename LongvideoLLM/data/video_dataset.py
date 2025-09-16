# data/video_dataset.py

import torch
import cv2
import json
import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

class MovieDataset(Dataset):
    def __init__(self, annotations_file, processor, video_dir, num_clips=10, frames_per_clip=8):
        self.annotations = self._load_annotations(annotations_file)
        self.processor = processor
        self.video_dir = video_dir
        self.num_clips = num_clips
        self.frames_per_clip = frames_per_clip

    def _load_annotations(self, file):
        with open(file, 'r', encoding='utf-8') as f:
            return [json.loads(line) for line in f]

    def _sample_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            return []
        
        # 均匀采样总帧数
        indices = np.linspace(0, total_frames - 1, self.num_clips * self.frames_per_clip, dtype=int)
        
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        return frames

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        item = self.annotations[idx]
        video_path = os.path.join(self.video_dir, item['video_file'])
        
        sampled_frames = self._sample_frames(video_path)
        if not sampled_frames:
            # 如果视频有问题，返回一个空样本，将在collate函数中处理
            return None
        
        clips = [sampled_frames[i:i+self.frames_per_clip] for i in range(0, len(sampled_frames), self.frames_per_clip)]
        
        num_video_tokens = self.processor.vision_processor.qformer.config.num_query_tokens
        video_placeholder = "<|image_pad|>" * num_video_tokens
        
        messages = [
            {"role": "system", "content": "您是一个有帮助的助手。"},
            {"role": "user", "content": f"{video_placeholder}{item['question']}"},
            {"role": "assistant", "content": item["answer"]}
        ]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
        return {"clips": clips, "text": text}

def video_data_collate_fn(batch, processor, max_length=2048):
    batch = [item for item in batch if item is not None] # 过滤掉空样本
    if not batch: return {}
    
    texts = [item["text"] for item in batch]
    inputs = processor(text=texts, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    
    all_clips_processed = []
    for item in batch:
        processed_clips = [processor(images=clip, return_tensors="pt")['pixel_values'] for clip in item['clips'] if clip]
        if processed_clips:
            all_clips_processed.append(torch.cat(processed_clips, dim=0))
    
    # 确保所有样本都有相同数量的片段
    max_clips = max(len(x) for x in all_clips_processed) if all_clips_processed else 0
    padded_clips = []
    if max_clips > 0:
        dummy_clip = torch.zeros_like(all_clips_processed[0][0])
        for clips in all_clips_processed:
            padding_needed = max_clips - len(clips)
            padded = list(clips) + [dummy_clip] * padding_needed
            padded_clips.append(torch.stack(padded))
    
    pixel_values = torch.stack(padded_clips) if padded_clips else torch.empty(0)

    labels = inputs.input_ids.clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    return {
        "pixel_values": pixel_values.to(torch.bfloat16),
        "input_ids": inputs.input_ids,
        "attention_mask": inputs.attention_mask,
        "labels": labels
    }