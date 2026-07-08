# Implementing QLoRA From Scratch 
A parameter-efficient fine-tuning (PEFT) pipeline engineered from scratch using PyTorch. 
Implemented custom Low-Rank Adaptation matrices and 4-bit NormalFloat (NF4) post-training quantization for model compression.

## Architectural Features 
### LoRA
Scanned the transformer recursively to substitute target modules ('q_proj' and 'v_proj') and replaced them with a custom LoRALinear class. Fine-tuning the standard projection layers would require updating a massive 768x768 matrix. Instead we introduce a rank bottleneck of r=8, drastically reducing trainable parameters to 768x8 + 8x768. Matrix A is initialized by kaiming-uniform distribution and matrix B is zero-initialized. 
### Quantization 
Master copy of base model weights are frozen in NF4, compressing static memory footprint by around 75%. Transformer activations are cast to FP16 while custom adapter parameters use FP32 to prevent gradient underflow during backpropagation updates. 

## Performance Report
| Metric | Initial Value (Quantized Base) | Final Value (After QLoRA Tuning) | Improvement |
**Eval Loss**: 3.6961 to **3.6131** (successful convergence)
**Perplexity**: 40.29 to **37.08** (lower confusion)
**Trainable Params**: **0.47%** global reduction, **97.9%** reduction in target modules

