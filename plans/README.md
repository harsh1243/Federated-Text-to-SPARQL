# Planner inputs

The four compressed JSON arrays are named by dataset and planner. Each record has an ID, a natural-language question and the original model response in the shared field `llm_a`, including for Qwen. Match by dataset and ID. The archived responses include malformed outputs and parser failures.

| Planner | Frozen specification |
|---|---|
| Qwen | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), LoRA step **2025**, three epochs, 21,594 training rows and 500 validation rows |
| LLM-A | GPT-6.2 Sol, question-only input in a fresh CLI thread, [Prompt V2](../prompts/llm_a_v2.txt) |

The [Qwen inference manifest](qwen.json) includes the system prompt, base revision, training-data and adapter digests, and decoding settings. Training used NF4 with BF16 computation, rank 32, alpha 64, dropout 0.05, learning rate 0.0001 and seed 42. Generation used no sampling and a 610-token output cap. The [LLM-A manifest](llma.json) identifies its model, transport and prompt digest. Local replay begins at these saved outputs. It does not retrain Qwen or require model credentials. Adapter weights and training examples are outside this release.

```python
import gzip, json
with gzip.open("plans/fkgqa_Qwen.json.gz", "rt", encoding="utf8") as f:
    plans = json.load(f)
print(plans[0]["question"], plans[0]["llm_a"])
```
