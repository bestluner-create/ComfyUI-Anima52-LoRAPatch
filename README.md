Anima 52 LoRA Patch is a ComfyUI node that applies older Anima LoRAs to a 52-block model (Anima-3.8B and compatible checkpoints).
Stock Load LoRA keeps the original layer indices. A 28-block or 2.9B LoRA then lands on the wrong 3.8B layers. This node remaps the keys onto the 52-block layout first, then patches the model.
Install
Clone into custom_nodes/ComfyUI-Anima52-LoRAPatch and restart ComfyUI.

Search: Anima 52 LoRA Patch.
Usage
textLoad Diffusion Model (3.8B / your 52-block file)
        ↓
Anima 52 LoRA Patch
        ↓
KSampler

lora_name — file from models/loras
strength_model — start at 0.65
skip_gen2 — leave true
clip is optional; keep strength_clip at 0

Stack LoRAs by chaining MODEL into the next Patch node.
Do not also use stock Load LoRA on the same 28/40-block file. Use this node or the stock loader, not both.
Supported LoRAs

original Anima (28 blocks)
Anima-2.9B (40 blocks)
LoRAs already trained on 52 blocks

The node log prints family=28/40/52. If you see family=none, the file has no DiT block keys and almost nothing will be remapped.
What this is
A load-time adapter so existing Anima LoRAs work on 3.8B without converting the LoRA file. It is not a trainer and not a write-up of how any checkpoint was built.
