# LiteRT: Gemma 3 1B Fine‑Tuning Artifacts

This repository contains artifacts from fine‑tuning the Gemma 3 (1B) model, including:
- A LoRA adapter (`gemma3-1b-sft/`)
- A fully merged model ready for inference (`merged_model/`)
- The original training notebook (`Gemma3_1b_fine_tune.ipynb`)
- A training checkpoint snapshot (`outputs/checkpoint-150/`)

## Repository Structure
- `Gemma3_1b_fine_tune.ipynb`: Notebook used to run the SFT process.
- `gemma3-1b-sft/`: LoRA adapter directory with tokenizer files and `adapter_model.safetensors`.
- `merged_model/`: Full model weights (`.safetensors`) and configs for direct loading in Transformers.
- `outputs/checkpoint-150/`: An example training checkpoint (optimizer, scheduler, adapter weights, trainer state).

## Quickstart

### 1) Environment
Create a Python environment and install dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch transformers peft accelerate safetensors
```

- Tested with recent versions of `transformers`, `peft`, and `torch`. If you run into version issues, try updating them.

### 2) Inference with the Merged Model (no base model required)
Load the locally merged model in `merged_model/`.

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir = "merged_model"

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype="auto",
    device_map="auto",
)

# If your tokenizer directory contains a chat template, you can use it:
prompt = "You are a helpful assistant. Explain diffusion models simply."
messages = [
    {"role": "user", "content": prompt},
]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(
    inputs,
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 3) Inference with the LoRA Adapter (requires the base model)
If you prefer to keep the adapter separate, load the base model and apply the adapter from `gemma3-1b-sft/`.

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Choose the correct base – update to the exact base used for training (e.g., "google/gemma-3-1b" or an instruction-tuned variant)
BASE_MODEL_ID = "google/gemma-3-1b"  # <-- set this to the base you used
ADAPTER_DIR = "gemma3-1b-sft"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype="auto",
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

# Optional: merge LoRA into the base for faster inference
# model = model.merge_and_unload()

messages = [
    {"role": "user", "content": "Summarize the benefits of LoRA fine-tuning."},
]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 4) Resume or Inspect Training
- Check `outputs/checkpoint-150/` for optimizer/scheduler states and adapter weights if you want to resume training in the notebook.
- The `trainer_state.json` can help you inspect training progress and hyperparameters.

## Notes & Tips
- Tokenizer files (including `chat_template.jinja`) are included alongside adapters; `apply_chat_template` should work out of the box.
- If running on GPU, ensure the right CUDA build of PyTorch is installed.
- For CPU or low‑VRAM scenarios, try `torch_dtype=torch.float16` or `bfloat16` if supported and use `device_map="auto"`.
- If you encounter unexpected tokens or formatting, verify that the tokenizer loaded matches the model weights you are using.

## Troubleshooting
- Version mismatches: `pip install -U transformers peft accelerate torch safetensors`.
- Missing base model (adapter path): set `BASE_MODEL_ID` to the exact model you fine‑tuned against.
- OOM errors: reduce `max_new_tokens`, increase `temperature`, or enable 8‑bit/4‑bit loading via `bitsandbytes`.

## Disclaimer
These artifacts are provided for research and educational purposes. Review the base model’s license and use policies and evaluate outputs responsibly.
