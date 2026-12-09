#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
model_bin="$HOME/.venvs/ros2-vla/bin"
base_dir='Recordings/models/pi05_base'
tokenizer_source="$base_dir/paligemma_tokenizer.model"

mkdir -p "$base_dir"
if [[ ! -s "$tokenizer_source" ]]; then
    curl --fail --location --retry 2 \
        --output "$tokenizer_source.part" \
        https://storage.googleapis.com/big_vision/paligemma_tokenizer.model
    mv "$tokenizer_source.part" "$tokenizer_source"
fi
"$model_bin/hf" download lerobot/pi05_base config.json \
    policy_preprocessor.json policy_postprocessor.json --local-dir "$base_dir"
"$model_bin/python" tools/prepare_gazebo_pi05_tokenizer.py "$base_dir"
"$model_bin/hf" download lerobot/pi05_base model.safetensors --local-dir "$base_dir"

"$model_bin/python" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else "CUDA is required for training Pi0.5.")'
exec "$model_bin/python" tools/load_gazebo_pi05.py \
    --dataset.repo_id=local/rubik_pick_place_v2 \
    --dataset.root=Recordings/datasets/rubik_pick_place_v2 \
    --dataset.video_backend=pyav \
    --policy.type=pi05 --policy.pretrained_path="$base_dir" \
    --policy.device=cuda --policy.dtype=bfloat16 \
    --policy.freeze_vision_encoder=true --policy.train_expert_only=true \
    --policy.gradient_checkpointing=true --policy.push_to_hub=false \
    --batch_size=1 --num_workers=0 --steps=1000 --save_freq=0 --log_freq=10 \
    --output_dir=Recordings/runs/rubik_pi05
