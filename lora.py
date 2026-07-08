import torch
import torch.nn as nn
import math
import bitsandbytes as bnb

class LoRALinear(nn.Module):
    def __init__(self, original_layer: nn.Module, r: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.original_layer = original_layer
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r

        # Freeze the base layer weights completely
        self.original_layer.requires_grad_(False)
        if hasattr(self.original_layer, "bias") and self.original_layer.bias is not None:
            self.original_layer.bias.requires_grad = False

        # Extract features
        in_feats = original_layer.in_features
        out_feats = original_layer.out_features

        # Define low-rank weights matching standard PyTorch linear layouts: (out_features, in_features)
        self.lora_A_weight = nn.Parameter(torch.zeros(r, in_feats))
        self.lora_B_weight = nn.Parameter(torch.zeros(out_feats, r))

        # Re-initialize: Kaiming Uniform for tracking features, zero-init for B to keep step 0 silent
        nn.init.kaiming_uniform_(self.lora_A_weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Base model calculation (runs via bitsandbytes 4-bit)
        base_output = self.original_layer(x)
        
        # 2. Get the target compute type (Float32 for our trainable variables)
        adapter_dtype = self.lora_A_weight.dtype
        x_typed = x.to(adapter_dtype)
        
        # 3. Clean linear operations mapping out the math: x @ A.T @ B.T
        # This mirrors standard torch.nn.functional.linear dimensions perfectly
        lora_step1 = torch.matmul(x_typed, self.lora_A_weight.t())
        lora_output = torch.matmul(lora_step1, self.lora_B_weight.t())
        
        scaled_lora = lora_output * self.scaling
        
        # Return combined elements safely casted back to FP16 activation standard
        return base_output + scaled_lora.to(base_output.dtype)

def inject_lora(model: nn.Module, target_modules=["q_proj", "v_proj"], r: int = 8, alpha: int = 16):
    # Grab names and children safely via list conversion to prevent mutation errors during traversal
    for name, module in list(model.named_children()):
        if len(list(module.children())) > 0:
            inject_lora(module, target_modules, r, alpha)
            
        if name in target_modules:
            is_standard_linear = isinstance(module, nn.Linear)
            is_4bit_linear = isinstance(module, bnb.nn.Linear4bit)
            
            if is_standard_linear or is_4bit_linear:
                wrapped_layer = LoRALinear(module, r=r, lora_alpha=alpha)
                setattr(model, name, wrapped_layer)