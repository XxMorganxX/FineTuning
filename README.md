# Qwen3 Tool-Calling Fine-Tune

QLoRA fine-tuning pipeline for [Qwen3-4B-Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) that teaches the model to map natural-language requests to structured tool calls. The fine-tuned model learns to select from 12 tools (weather, Spotify, smart lights, calendar, etc.) and produce correctly-formatted JSON arguments, including multi-tool and no-tool cases.

## Project Structure

```
.
├── config.yaml                 # Single source of truth for all parameters
├── run.py                      # Pipeline runner (prepare → train → export → validate)
├── tool_calling_config.json    # Tool schemas (12 tools)
├── requirements.txt            # All dependencies
│
├── data/
│   ├── prepare_dataset.py      # JSONL → Qwen3 tokenized format
│   └── training_data.jsonl     # ~498 training examples
│
├── training/
│   └── train.py                # Unsloth QLoRA training
│
└── inference/
    ├── export_gguf.py          # Merge LoRA adapter → GGUF conversion
    ├── inference.py            # Interactive chat via llama-server
    └── validate.py             # Automated test suite (19 cases)
```

## How It Works

1. **Data preparation** -- Converts raw JSONL training pairs into Qwen3's native chat template with `<tool_call>` tokens. Applies completion-only masking so the model only trains on assistant responses.

2. **Training** -- Loads the base model in 4-bit (NormalFloat) via Unsloth, applies LoRA adapters targeting all attention and MLP projections, and trains with HuggingFace's `Trainer`.

3. **Export** -- Merges the LoRA adapter back into the base model at full precision, then converts to GGUF and quantizes (default `q4_k_m`) for efficient inference with llama.cpp.

4. **Validation** -- Runs 19 test cases against the quantized model covering single-tool, multi-tool, and no-tool scenarios.

## Requirements

- Python 3.10+
- NVIDIA GPU with 16 GB+ VRAM (tested on RTX 4090)
- CUDA toolkit 11.8 or 12.x
- [llama.cpp](https://github.com/ggerganov/llama.cpp) installed locally (for GGUF export and inference)

## Setup

```bash
# Clone the repo
git clone https://github.com/<your-username>/qwen3-tool-calling-finetune.git
cd qwen3-tool-calling-finetune

# Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies (install unsloth first for torch compatibility)
pip install -r requirements.txt
```

Set the path to your llama.cpp installation in `config.yaml`:

```yaml
export:
  llamacpp_path: "C:\\Program Files\\llamacpp"   # adjust to your path
```

## Usage

### Full Pipeline

```bash
python run.py
```

This runs all four stages in sequence: prepare → train → export → validate.

### Individual Stages

```bash
python data/prepare_dataset.py          # 1. Tokenize dataset
python training/train.py                # 2. QLoRA training
python inference/export_gguf.py         # 3. Merge + GGUF export
python inference/validate.py            # 4. Run test suite
```

### Partial Pipeline

```bash
python run.py --start train --stop export   # Skip data prep, stop before validation
python run.py --force                       # Force rebuild dataset cache
python run.py --quant q8_0                  # Override quantization type
```

### Interactive Inference

```bash
python inference/inference.py               # Starts llama-server + chat loop
python inference/inference.py --server-running  # Connect to existing server
python inference/inference.py --no-think    # Disable thinking/reasoning tags
```

Chat commands: `/reset` (clear history), `/system` (show prompt info), `/quit` (exit).

## Training Data Format

Each line in `data/training_data.jsonl` is a JSON object with a `messages` array:

```json
{
  "messages": [
    {"role": "user", "content": "What's the weather tomorrow?"},
    {"role": "assistant", "content": "<think>\nWeather request for a specific date.\n</think>\n[{\"name\": \"weather\", \"arguments\": {\"specific_date\": \"tomorrow\"}}]"}
  ]
}
```

Assistant responses contain an optional `<think>...</think>` reasoning block followed by a JSON array of tool calls (or `[]` for no-tool responses).

## Tools

The 12 tools defined in `tool_calling_config.json`:

| Tool | Description |
|------|-------------|
| `weather` | Weather forecasts (hourly/daily) |
| `spotify_playback` | Spotify control (play, pause, volume, search, shuffle) |
| `kasa_lighting` | Smart light control (on/off, scenes) |
| `calendar_data` | Google Calendar read/write |
| `stickies` | Desktop sticky notes |
| `send_sms` | iMessage text messages |
| `google_search` | Web search |
| `read_clipboard` | System clipboard access |
| `briefing` | Scheduled announcements |
| `get_notifications` | Email/news notifications |
| `system_info` | Internal system documentation |
| `cursor_composer` | Cursor IDE integration |

## Configuration

All parameters live in `config.yaml`. Key settings:

| Section | Parameter | Default | Notes |
|---------|-----------|---------|-------|
| Model | `model_name` | `Qwen/Qwen3-4B-Instruct-2507` | HuggingFace model ID |
| Model | `max_seq_length` | `4096` | Context window |
| Model | `load_in_4bit` | `true` | QLoRA quantization |
| LoRA | `r` | `24` | Rank (~2% trainable params) |
| LoRA | `lora_alpha` | `48` | Scaling factor (2x rank) |
| Training | `learning_rate` | `2.0e-4` | Cosine decay |
| Training | `num_train_epochs` | `5` | ~498 examples, 5 passes |
| Training | `per_device_train_batch_size` | `2` | x8 accumulation = 16 effective |
| Export | `gguf_quant_type` | `q4_k_m` | Good quality/size balance |

## Output Artifacts

After a full pipeline run, the `output/` directory contains:

```
output/
├── lora_adapter/       # LoRA weights + tokenizer + checkpoints
├── merged_model/       # Full-precision merged model (base + LoRA)
└── gguf/               # Quantized GGUF for llama.cpp inference
```

These are excluded from git via `.gitignore` due to their size.

## License

MIT
