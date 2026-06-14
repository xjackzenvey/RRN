CUDA_VISIBLE_DEVICES=4 nohup python3 glue_eval.py \
    --checkpoint checkpoints_phase2b/final_model.pt \
    --ft_epochs 3 --lr 3e-5 --batch_size 32 &