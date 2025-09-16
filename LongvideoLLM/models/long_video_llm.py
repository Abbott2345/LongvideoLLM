# models/long_video_llm.py

import torch
import torch.nn as nn
from transformers import PreTrainedModel
from .modules import TimeAwareClipEncoder, AdaptiveSpectralBlock

class LongVideoLLM(PreTrainedModel):
    def __init__(self, config, vision_encoder, qformer, llm):
        super().__init__(config)
        self.llm = llm
        self.clip_encoder = TimeAwareClipEncoder(vision_encoder, qformer)
        qformer_hidden_size = qformer.config.hidden_size
        num_clips_placeholder = 32 # 假设最大片段数为32，用于确定频带数
        self.aggregator = AdaptiveSpectralBlock(
            hidden_size=qformer_hidden_size, 
            num_frequency_bands=(num_clips_placeholder // 2) + 1
        )
        self.video_projector = nn.Linear(qformer_hidden_size, self.llm.config.hidden_size)
        self.image_token_id = 151655 # Qwen3 <|image_pad|>

    def forward(self, pixel_values, input_ids, attention_mask=None, labels=None, **kwargs):
        batch_size, num_clips, num_frames, _, _, _ = pixel_values.shape
        
        # 1. 提取所有片段的局部特征
        with torch.no_grad() if not self.clip_encoder.training else torch.enable_grad():
             local_features_list = [self.clip_encoder(pixel_values[:, i, ...]) for i in range(num_clips)]
        local_features_sequence = torch.stack(local_features_list, dim=1)
        
        # 2. 全局聚合
        b, n_clips, n_queries, d = local_features_sequence.shape
        # 为每个查询token的序列进行聚合
        local_features_sequence = local_features_sequence.permute(0, 2, 1, 3).contiguous().view(b * n_queries, n_clips, d)
        global_video_tokens = self.aggregator(local_features_sequence)
        # 将聚合后的序列平均池化，得到每个查询的最终表示
        global_video_tokens = global_video_tokens.mean(dim=1).view(b, n_queries, d)
        
        # 3. 投影到LLM空间
        video_embeds = self.video_projector(global_video_tokens)
        
        # 4. 拼接视觉和文本嵌入
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        final_embeds = text_embeds.clone()
        
        for i in range(batch_size):
            image_token_indices = torch.where(input_ids[i] == self.image_token_id)[0]
            if len(image_token_indices) == 0: continue
            
            # 找到第一个image_token的位置，用video_embeds替换占位符
            start_idx = image_token_indices[0]
            if start_idx + video_embeds.shape[1] <= final_embeds.shape[1]:
                final_embeds[i, start_idx : start_idx + video_embeds.shape[1]] = video_embeds[i]

        # 5. 输入LLM
        return self.llm(
            inputs_embeds=final_embeds,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )