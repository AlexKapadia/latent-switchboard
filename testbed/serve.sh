#!/bin/sh
# Session-only Ollama server: one request at a time, up to two models resident.
# Usage: sh testbed/serve.sh > runs/ollama_server.log 2>&1 &
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=2
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_NO_CLOUD=1
# No host-RAM prompt cache: by default llama.cpp keeps up to 8 GB of old prompts, which would let one
# router condition start from prompts that another one processed. Each model keeps one live slot.
export LLAMA_ARG_CACHE_RAM=0
exec ollama serve
