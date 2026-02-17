# Inference

Model export, interactive inference, and validation for the fine-tuned Qwen3 tool-calling model.

## What It Does

This sub-project contains three scripts covering the full post-training workflow:

1. **export_gguf.py** -- Merges the LoRA adapter into the base model and converts to quantized GGUF format for llama.cpp
2. **inference.py** -- Launches llama-server and provides an interactive chat loop with tool-calling support
3. **validate.py** -- Runs an automated test suite against the model to measure tool-calling accuracy

## Files

| File | Purpose |
|------|---------|
| `export_gguf.py` | Merge LoRA + convert to GGUF + quantize |
| `inference.py` | Interactive chat with streaming + tool-call parsing |
| `validate.py` | Automated test suite (19 test cases) |
| `convert_hf_to_gguf.py` | HuggingFace-to-GGUF converter (from llama.cpp) |

## Usage

### Export

```bash
# From the inference/ directory
python export_gguf.py

# Override quantization type
python export_gguf.py --quant q8_0
```

The export process:
1. Merges LoRA adapter weights into the base model (Unsloth)
2. Converts the merged HuggingFace model to f16 GGUF (`convert_hf_to_gguf.py`)
3. Quantizes to the target type (default: `q4_k_m`) using `llama-quantize`

### Interactive Inference

```bash
# Auto-find GGUF and start llama-server
python inference.py

# Connect to an already-running server
python inference.py --server-running

# Specify a GGUF file directly
python inference.py --gguf path/to/model.gguf

# Custom port / disable thinking
python inference.py --port 9090 --no-think
```

Chat commands:
- `/reset` -- clear conversation history
- `/system` -- show system prompt and tool info
- `/quit` -- exit

### Validation

```bash
# Auto-start server and run all tests
python validate.py

# If server is already running
python validate.py --server-running
```

The test suite covers:
- Single tool calls (weather, Spotify, lighting, calendar, search, etc.)
- Multi-tool calls (e.g., "turn on lights and play jazz")
- No-tool cases (greetings, acknowledgments)

## Prerequisites

- Trained LoRA adapter at `output/lora_adapter/` (for export)
- llama.cpp installed with `llama-server` and `llama-quantize` binaries
- NVIDIA GPU recommended for inference (CPU works but is slow)

## Output

| Artifact | Location | Description |
|----------|----------|-------------|
| Merged model | `output/merged_model/` | Full-precision merged weights |
| GGUF model | `output/gguf/` | Quantized model for llama.cpp |

## Dependencies

```bash
pip install -r requirements.txt
```

Requires: `unsloth` (export only), `transformers`, `requests`, `pyyaml`, `gguf`

## Config

Reads from the shared `config.yaml` at the project root:

- `model.*` -- model name, sequence length (for export)
- `export.*` -- llama.cpp path, output directories, quantization type
- `inference.*` -- server settings, generation parameters
- `data.tool_config_path` -- tool schemas for prompts
- `data.system_prompt` -- system message
