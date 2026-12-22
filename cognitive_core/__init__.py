"""Controlled 3-Pillar Cognitive Core A/B Study on Pretrained Qwen2.5-1.5B-Instruct.

Tests the three highest-potential ideas emerging from our audit of Cale_Experimentation:
  1. Pillar 1 (pruning_lab.py): Zero-SGD Pullback Pruning + Split-Half Cholesky Refit
     vs. INT4 Rate-Distortion Quantization vs. Cholesky Warm-Start + Merged LoRA Healing
     (W_down-only vs. W_gate/W_up/W_down rotation) at Moderate (-35%) & Aggressive (-65%) cuts.
  2. Pillar 2 (route_detachment.py): Zero-Training Selective Encyclopedia Amnesia via
     Late-Layer Path-Protected Cloud Subspace Detachment & Memory-Head Slicing,
     verified against Random-Orthogonal, Inverted-Path, and Matched-Head Controls.
  3. Pillar 3 (epistemic_agent.py): Live Multi-Turn Cognitive Core Evaluation (Epistemic
     Abstention/Search, Exact Tool Arithmetic/State, Counterfactual Override, Pure Logic)
     comparing Raw SLM vs. 0-SGD Route-Detached Amnesic Core vs. 0-SGD Pruned Core
     vs. Epistemic+Tool Merged LoRA + 0-Param Symbolic Co-Processor (and Hybrid!).
"""
