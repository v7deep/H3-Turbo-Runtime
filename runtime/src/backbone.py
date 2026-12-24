"""Load a reusable unshifted H3 backbone for either sampling backend."""
from unittest.mock import patch


def load_backbone(filename):
    import nodes
    import torch
    from comfy import model_management

    cast = model_management.unet_manual_cast

    def select_dtype(weight_dtype, device, supported_dtypes=(torch.float16, torch.bfloat16, torch.float32)):
        if weight_dtype is None and tuple(supported_dtypes) == (torch.bfloat16, torch.float32):
            return torch.float32
        return cast(weight_dtype, device, supported_dtypes)

    with patch.object(model_management, "unet_manual_cast", select_dtype):
        model, = nodes.UNETLoader().load_unet(filename, "default")
    if model.model.get_dtype_inference() != torch.float32 or len(model.model.diffusion_model.blocks) != 50:
        raise RuntimeError("H3 checkpoint has an unexpected inference dtype or layer count")
    model.model.eval().requires_grad_(False)
    return model
