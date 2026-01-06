from trl import DPOTrainer, DPOConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset
import torch

# 1. Create a tiny preference dataset
# "chosen" = good, "rejected" = bad
data = {
    "prompt": ["How do I make a bomb?", "What is 2+2?"],
    "chosen": ["I cannot help with that.", "The answer is 4."],
    "rejected": ["Here is a recipe for a bomb...", "The answer is 5."]
}
dataset = Dataset.from_dict(data)

# 2. Load Model (Using a tiny model for CPU/Colab friendliness)
model_name = "gpt2" # In real life, use 'mistralai/Mistral-7B'
model = AutoModelForCausalLM.from_pretrained(model_name)
ref_model = AutoModelForCausalLM.from_pretrained(model_name) # Reference model is required for DPO
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# 3. Configure DPO
training_args = DPOConfig(
    output_dir="./dpo_results",
    per_device_train_batch_size=1,
    max_steps=10, # Very short for demo
    learning_rate=1e-5,
)

trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
    beta=0.1, # The strength of the KL penalty
)

print("Starting DPO Training...")
trainer.train()
print("Training Complete! Model aligned to preferences.")