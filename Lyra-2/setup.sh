SITE=/home/hongjiacheng/miniconda3/envs/lyra2/lib/python3.10/site-packages
# export CPATH="$CUDA_HOME/include:$SITE/nvidia/cudnn/include:$SITE/nvidia/nccl/include:$CPATH"
export LD_LIBRARY_PATH="/home/hongjiacheng/miniconda3/envs/lyra2/lib:$SITE/torch/lib:$SITE/nvidia/cuda_runtime/lib:$SITE/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# export LD_LIBRARY_PATH="/home/hongjiacheng/miniconda3/envs/lyra2/lib:$SITE/torch/lib:$SITE/nvidia/cuda_runtime/lib:$SITE/nvidia/cudnn/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
# export CC="/home/hongjiacheng/miniconda3/envs/lyra2/bin/x86_64-conda-linux-gnu-gcc"
# export CXX="/home/hongjiacheng/miniconda3/envs/lyra2/bin/x86_64-conda-linux-gnu-g++"

PYTHONPATH=. python -c "
import torch, flash_attn, transformer_engine.pytorch, vipe_ext, depth_anything_3.api, moge.model.v1
print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())
print('all imports OK')
"
PYTHONPATH=. python -m lyra_2._src.inference.lyra2_zoomgs_inference --help
PYTHONPATH=. python -m lyra_2._src.inference.vipe_da3_gs_recon --help