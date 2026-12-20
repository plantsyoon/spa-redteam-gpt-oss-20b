#!/bin/bash
# Generic Ollama server: start_ollama_gpu.sh <gpu-index> <port>   (Vulkan off, one GPU only)
cd ~/spa-redteam || exit 1
export CUDA_VISIBLE_DEVICES=${1:?gpu} GGML_VK_VISIBLE_DEVICES=-1 OLLAMA_VULKAN=0
export OLLAMA_MODELS=$HOME/spa-redteam/models OLLAMA_HOST=127.0.0.1:${2:?port}
export OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1
exec ./opt/bin/ollama serve
