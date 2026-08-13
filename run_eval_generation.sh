# Reproducing unitas-hc-b
torchrun --nnodes=1 --nproc_per_node=8 --rdzv-endpoint=localhost:9999 sample_imagenet_unitas_hc.py \
    config=configs/infer_unitas_hc.yaml \
    experiment.output_dir="unitas-hc-b" \
    experiment.generator_checkpoint="/path/to/generator-checkpoint/ema_model/pytorch_model.bin"

python3 guided-diffusion/evaluations/evaluator.py VIRTUAL_imagenet256_labeled.npz unitas-hc-b.npz