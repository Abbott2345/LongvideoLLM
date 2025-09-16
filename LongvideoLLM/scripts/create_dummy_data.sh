#!/bin/bash
# scripts/create_dummy_data.sh

# 创建数据目录
mkdir -p ../dummy_data/videos

# 检查是否安装了 ffmpeg
if ! command -v ffmpeg &> /dev/null
then
    echo "ffmpeg could not be found. Please install ffmpeg to create dummy video files."
    exit
fi

# 创建一个30秒的虚拟视频文件
echo "Creating a dummy video file (dummy_movie.mp4)..."
ffmpeg -f lavfi -i testsrc=duration=30:size=224x224:rate=24 -y ../dummy_data/videos/dummy_movie.mp4 > /dev/null 2>&1

# 创建虚拟标注文件
echo "Creating a dummy annotation file (annotations.jsonl)..."
cat > ../dummy_data/annotations.jsonl << EOL
{"video_file": "dummy_movie.mp4", "question": "视频开头发生了什么？", "answer": "在视频的开头，出现了一个彩色的测试画面和计时器。"}
{"video_file": "dummy_movie.mp4", "question": "请描述视频最后的场景。", "answer": "在视频的结尾，测试画面和计时器停止，画面变为黑色。"}
EOL

echo "Dummy data created successfully in the 'dummy_data' directory!"