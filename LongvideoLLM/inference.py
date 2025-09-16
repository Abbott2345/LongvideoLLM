# inference.py

import torch
import yaml
import os
from transformers import AutoProcessor, AutoModelForCausalLM
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMQFormer, SmolVLMVisionTransformer

from models.long_video_llm import LongVideoLLM
from data.video_dataset import MovieDataset

def main():
    with open("configs/train_config.yaml", 'r') as f:
        config = yaml.safe_load(f)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("Loading model architecture...")
    vision_encoder = SmolVLMVisionTransformer.from_pretrained(os.path.join(config['vision_model_path'], 'vision_encoder'))
    qformer = SmolVLMQFormer.from_pretrained(os.path.join(config['vision_model_path'], 'qformer'))
    llm = AutoModelForCausalLM.from_pretrained(config['model_name_or_path'])
    processor = AutoProcessor.from_pretrained(config['vision_model_path'])
    processor.tokenizer = llm.tokenizer
    
    model = LongVideoLLM(llm.config, vision_encoder, qformer, llm)
    
    checkpoint_path = f"{config['output_dir']}/stage2"
    print(f"Loading trained weights from {checkpoint_path}...")
    model.load_state_dict(torch.load(os.path.join(checkpoint_path, "pytorch_model.bin"), map_location=device))
    model.to(device).to(torch.bfloat16).eval()
    
    video_path = "dummy_data/videos/dummy_movie.mp4"
    question = "视频的开头是什么内容？"
    
    print(f"\nVideo: {video_path}\nQuestion: {question}")
    
    dataset_helper = MovieDataset(None, processor, None, 
                                  num_clips=config['num_clips'], frames_per_clip=config['frames_per_clip'])
    
    all_frames, _ = dataset_helper._sample_frames(video_path)
    clips = [all_frames[i:i+config['frames_per_clip']] for i in range(0, len(all_frames), config['frames_per_clip'])]
    
    processed_clips = [processor(images=clip, return_tensors="pt")['pixel_values'] for clip in clips if clip]
    pixel_values = torch.stack(processed_clips).unsqueeze(0).to(device, dtype=torch.bfloat16)

    num_video_tokens = qformer.config.num_query_tokens
    video_placeholder = "<|image_pad|>" * num_video_tokens
    messages = [{"role": "user", "content": f"{video_placeholder}{question}"}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            pixel_values=pixel_values,
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=128,
            do_sample=False,
            eos_token_id=processor.tokenizer.eos_token_id
        )
    
    response = processor.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    print("\nModel Answer:\n", response.strip())

if __name__ == "__main__":
    main()