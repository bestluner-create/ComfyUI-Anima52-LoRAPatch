"""Apply 28 / 40 / 52-block Anima LoRAs onto a 52-block Anima-3.8B model without a global hook."""

from __future__ import annotations

import folder_paths
import comfy.sd
import comfy.utils

from ..anima52_maps import detect_lora_family, remap_lora_keys


class Anima52LoraPatch:
    CATEGORY = "anima/delta_mix"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL", "CLIP", "STRING")
    RETURN_NAMES = ("model", "clip", "log")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": (
                    "FLOAT",
                    {"default": 0.65, "min": -2.0, "max": 2.0, "step": 0.01},
                ),
                "skip_gen2": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Do not write Gen-2 slots (3,7,11,...). Keep Delta_Mix donor-2 intact.",
                    },
                ),
            },
            "optional": {
                "clip": ("CLIP",),
                "strength_clip": (
                    "FLOAT",
                    {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01},
                ),
            },
        }

    def apply(
        self,
        model,
        lora_name,
        strength_model,
        skip_gen2=True,
        clip=None,
        strength_clip=0.0,
    ):
        path = folder_paths.get_full_path("loras", lora_name)
        if not path:
            raise FileNotFoundError(f"LoRA not found: {lora_name}")

        raw = comfy.utils.load_torch_file(path, safe_load=True)
        family = detect_lora_family(raw.keys())
        remapped, stats = remap_lora_keys(raw, family, skip_gen2=bool(skip_gen2))

        if family == "none" and abs(float(strength_model)) > 0:
            log = f"lora={lora_name}\nfamily=none (no DiT blocks.*) — applied unchanged\n"
        else:
            log = (
                f"lora={lora_name}\n"
                f"family={family} skip_gen2={bool(skip_gen2)}\n"
                f"mapped={stats['mapped']} kept={stats['kept']} "
                f"dropped_gen2={stats['dropped_gen2']} "
                f"dropped_unknown={stats['dropped_unknown']} non_dit={stats['non_dit']}\n"
            )

        model_out, clip_out = comfy.sd.load_lora_for_models(
            model,
            clip,
            remapped,
            float(strength_model),
            float(strength_clip) if clip is not None else 0.0,
        )
        if clip is None:
            clip_out = clip

        print(f"[Anima52LoraPatch]\n{log.strip()}")
        return (model_out, clip_out, log)


NODE_CLASS_MAPPINGS = {"Anima52LoraPatch": Anima52LoraPatch}
NODE_DISPLAY_NAME_MAPPINGS = {"Anima52LoraPatch": "Anima 52 LoRA Patch"}
