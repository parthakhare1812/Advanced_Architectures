import torch
import time

# Mocking the models for demonstration logic
# In reality, use: target = AutoModel.from_pretrained("gpt2-xl"), draft = AutoModel.from_pretrained("gpt2")

def draft_model_predict(current_tokens, n=3):
    # Simulates a small model guessing the next 3 tokens cheaply
    return torch.cat([current_tokens, torch.tensor([101, 102, 103])])

def target_model_verify(drafted_tokens):
    # Simulates big model verifying. 
    # It returns the PROBABILITIES of what it thinks the tokens should be.
    # If the draft matches the big model's top choice, we keep it.
    return True # Assume success for demo

def speculative_sampling():
    prompt = torch.tensor([1, 2, 3])
    
    start = time.time()
    
    # Standard: Generate 1 by 1 (Slow)
    # [1] -> Model -> [2] -> Model -> [3] ...
    
    # Speculative:
    # 1. Draft generates [101, 102, 103] instantly.
    draft_tokens = draft_model_predict(prompt)
    
    # 2. Target verifies [101, 102, 103] in ONE forward pass.
    # (Because transformers process all tokens in parallel).
    accepted = target_model_verify(draft_tokens)
    
    if accepted:
        print(f"Accepted 3 tokens at once! Time saved.")
    else:
        print("Rejected. Fallback to standard generation.")

if __name__ == "__main__":
    speculative_sampling()