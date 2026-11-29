# RunPod GPU backend + Colab TPU v5e

Same layout as the EC2 setup: the router runs in Colab next to the TPU and reaches the
GPU through an outgoing SSH tunnel (`scripts/ec2/tunnel.sh`). Only the pod setup differs.

```
Colab (TPU v5e)
 ├─ vLLM-TPU     127.0.0.1:8000  "tpu"
 ├─ ssh -L       127.0.0.1:8001 ──► RunPod pod (public IP, SSH over TCP) ──► vLLM :8000  "gpu"
 └─ router / replay
```

## 1. Create the pod

- GPU: **L40S** (to stay comparable with the earlier L40S runs). A40/A6000 also work; note it in results.
- Template: any RunPod PyTorch/CUDA image (Ubuntu). Container disk 30 GB, **volume 50 GB at `/workspace`**
  (weights and venv live there and survive restarts).
- **Datacenter: US**, preferably close to the Colab TPU. The GPU's network round trip is added to every
  GPU call; with EC2 it was ~114 ms and dominated the GPU profile.
- Enable **"SSH over exposed TCP"** (needs a public IP) and add your SSH public key in RunPod settings.
  The pod's *Connect* tab then shows something like `ssh root@203.0.113.7 -p 22045 -i ~/.ssh/id_ed25519`.
  The IP and port go into the notebook (`GPU_HOST`, `GPU_SSH_PORT`).
- Do **not** expose port 8000 over the HTTP proxy: the server has no API key, so it would be public.

## 2. Start vLLM on the pod

```bash
ssh root@<IP> -p <PORT>
cd /workspace && git clone https://github.com/clemrho/hetero-llm-inference && cd hetero-llm-inference
git checkout yanze/gapshift-opt
bash scripts/runpod/start.sh                # first time ~10 min (install + weights)
```

It ends with `READY port=8000 gpu_kv_cache_tokens=<N>`. Put `<N>` into `GPU_CACHE_TOKENS` in the
notebook. vLLM keeps running in tmux (`tmux attach -t vllm`, detach with Ctrl-b d).

Long-context runs: `MAX_LEN=32768 bash scripts/runpod/start.sh` (restarts the server).

## 3. Colab

Open `scripts/colab/tpu_ec2.ipynb`, set `GPU_HOST`, `GPU_SSH_PORT`, `GPU_CACHE_TOKENS` in the tunnel
cell, upload the private key when asked, run the cells in order.

## 4. Stop

Stop the pod in the RunPod console when done (a stopped pod still bills for the volume; terminate it
to stop all charges, which deletes the volume).
