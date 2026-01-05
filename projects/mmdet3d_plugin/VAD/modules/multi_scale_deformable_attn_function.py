
import torch
from torch.autograd.function import Function
from torch.cuda.amp import custom_bwd, custom_fwd
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttnFunction

class MultiScaleDeformableAttnFunction_fp32(Function):
    @staticmethod
    def forward(ctx, value, value_spatial_shapes, value_level_start_index,
                sampling_locations, attention_weights, im2col_step):
        return MultiScaleDeformableAttnFunction.forward(
            ctx, value, value_spatial_shapes, value_level_start_index,
            sampling_locations, attention_weights, im2col_step)

    @staticmethod
    def backward(ctx, grad_output):
        return MultiScaleDeformableAttnFunction.backward(ctx, grad_output)

class MultiScaleDeformableAttnFunction_fp16(MultiScaleDeformableAttnFunction_fp32):
    pass
