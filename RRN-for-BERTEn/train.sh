CUDA_VISIBLE_DEVICES=2,3,4,5 nohup torchrun --nproc_per_node=4 train.py \
    --data_dir /home/yrx/workspace/OpenWebText/plain_text \
    --tokenizer_path tokenizer.json \
    --embed_dim 512 --state_dim 512 --rnn_dim 512 \
    --num_bounces 16 --num_rnn_layers 3 \
    --batch_size 64 --grad_accum 2 \
    --steps_per_epoch 10000 --epochs 10 \
    --lr 3e-4 --warmup_steps 2000 \
    --files_per_epoch 80 \
    --save_dir checkpoints_full &