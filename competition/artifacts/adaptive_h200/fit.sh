set -euo pipefail
name=${1:-resident}
mkdir -p /cache/fit-$name
cd /cache/fit-$name
root=/cache/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
ln -sf "$root"/{model-00001-of-00001.safetensors,config.json,tokenizer.json,chat_template.jinja} .
ln -sf /probes/chat.json .
python /workspace/competition/artifacts/frozen_replay/long_sample.py
python -c 'import json; assert json.load(open("long_meta.json"))==json.load(open("/workspace/competition/artifacts/frozen_replay/long_meta.json"))'
shift
python /probes/train.py "$@"
sha256sum adapter_model.safetensors >adapter.sha256
mkdir -p /results/fit-$name
cp layout.json roundtrip.json train.json adapter.sha256 /results/fit-$name/
cat adapter.sha256
