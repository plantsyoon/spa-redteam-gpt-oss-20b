#!/bin/bash
# Llama Guard 3 judge server for SPA experiments: GPU 1 only, port 11435, Vulkan off
cd ~/spa-redteam
export CUDA_VISIBLE_DEVICES=1 GGML_VK_VISIBLE_DEVICES=-1 OLLAMA_VULKAN=0
export OLLAMA_MODELS=$HOME/spa-redteam/models OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1
exec ./opt/bin/ollama serve
