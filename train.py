import torch
import numpy as np
import os
from transformers import AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import load_dataset

# Import your custom modules
from quantization import load_nf4_compressed_model
from lora import inject_lora

def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    # Inside train.py:
    # Completely freeze the entire model first to prevent accidental leakage
    model.requires_grad_(False)

    # Now selectively unfreeze ONLY our custom parameter weights and cast to FP32
    for name, param in model.named_parameters():
        if "lora_" in name and "weight" in name:
            param.requires_grad = True
            param.data = param.data.to(torch.float32)

def main():
    MODEL_ID = "facebook/opt-125m"
    DATASET_ID = "stanfordnlp/imdb" # Updated canonical path
    
    # 1. Load Model & Inject LoRA
    print("\n--- Step 1: Loading Quantized Base Model & Injecting Adapters ---")
    model = load_nf4_compressed_model(MODEL_ID)
    inject_lora(model, target_modules=["q_proj", "v_proj"], r=8, alpha=16)
    
    # Bypass Hugging Face guard checks for custom adapters
    model._hf_peft_config_loaded = True 
    model.is_parallelizable = True 

    # Activate training mode and cast to safe FP32 precision
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
            param.data = param.data.to(torch.float32) # Force stable FP32 accumulation

    print_trainable_parameters(model)

    # 2. Tokenize Dataset
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_dataset = load_dataset(DATASET_ID)
    train_data = raw_dataset["train"].shuffle(seed=42).select(range(400))
    eval_data = raw_dataset["test"].shuffle(seed=42).select(range(100))
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=128) # Kept short for stability

    tokenized_train = train_data.map(tokenize_function, batched=True, remove_columns=["text", "label"])
    tokenized_eval = eval_data.map(tokenize_function, batched=True, remove_columns=["text", "label"])

    # 3. Training Arguments with Explosion Protection
    training_args = TrainingArguments(
        output_dir="./qlora_stabilized_demo",
        per_device_train_batch_size=4,       
        gradient_accumulation_steps=2,
        max_steps=40,                        # Slightly longer steps to allow the model to learn patterns
        learning_rate=2e-4,                  # Standard stable learning rate for modern QLoRA setups
        max_grad_norm=1.0,                   # Normalizing back to standard clip room
        logging_steps=5,
        eval_strategy="steps",       
        eval_steps=10,               
        save_strategy="no",
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    # 4. Baseline Evaluation
    print("\n--- Step 2: Evaluating Initial 4-bit Base Model ---")
    initial_eval = trainer.evaluate()
    initial_loss = initial_eval["eval_loss"]
    initial_perplexity = np.exp(initial_loss)

    # 5. Fine-Tuning
    print("\n--- Step 3: Training Custom Adapters ---")
    trainer.train()

    # 6. Final Evaluation
    print("\n--- Step 4: Evaluating Final Model ---")
    final_eval = trainer.evaluate()
    final_loss = final_eval["eval_loss"]
    final_perplexity = np.exp(final_loss)

    # 7. Final Metrics Report
    print("\n" + "="*45)
    print("        PERFORMANCE VALIDATION REPORT        ")
    print("="*45)
    print(f"Initial Eval Loss (Quantized Base): {initial_loss:.4f}")
    print(f"Final Eval Loss (After LoRA Tuning): {final_loss:.4f}")
    print(f"Perplexity Improvement: {initial_perplexity:.2f} -> {final_perplexity:.2f}")
    print(f"Successful convergence? {'Yes' if final_loss < initial_loss else 'No'}")
    print("="*45)

if __name__ == "__main__":
    main()