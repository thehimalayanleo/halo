set -euo pipefail
cd "$HOME/halo-run"
code=$1
shift
image=public.ecr.aws/whitecircle/halo:hopper-1.3.0
docker run --rm --gpus all --shm-size=16g -v "$PWD/$code:/workspace" -v "$PWD/cache:/cache" -v "$(cat hfdir):/cache/hf" -v "$PWD/results:/results" -v "$PWD/probes:/probes:ro" -w /workspace -e HF_HOME=/cache/hf -e HALO_IN_CONTAINER=1 -e HALO_DATA_ROOT=/cache/data -e PYTHONPATH=/workspace -e OMP_NUM_THREADS=4 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HUB_DOWNLOAD_TIMEOUT=120 -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e PYTHONUNBUFFERED=1 --entrypoint /bin/bash "$image" -ec "$*"
