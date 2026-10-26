# BSD 3-Clause License Copyright (c) 2023, Tecorigin Co., Ltd. All rights
# reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
# Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
# Neither the name of the copyright holder nor the names of its contributors
# may be used to endorse or promote products derived from this software
# without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""Hy-MT2-1.8B 重点算子接入（SDAA）。

两个算子均通过启动期 overlay 注入，不修改任何 site-packages / torch / transformers 文件：

- `rmsnorm_fused`：把 transformers 原生 `HunYuanDenseV1RMSNorm.forward` 替换为
  厂商融合算子 `tecoops.rms_norm` 调用。
- `swiglu_fused`：把 `HunYuanDenseV1MLP.forward` 替换为「合并 gate/up 权重单 GEMM
  + 厂商融合算子 `torch.ops.sdaa.swiglu`」实现。
"""

from .rmsnorm_fused import apply_rmsnorm_overlay, fused_rms_norm, remove_rmsnorm_overlay
from .swiglu_fused import (
    apply_swiglu_overlay,
    fused_mlp,
    fused_swiglu,
    remove_swiglu_overlay,
)

__all__ = [
    "apply_rmsnorm_overlay",
    "remove_rmsnorm_overlay",
    "fused_rms_norm",
    "apply_swiglu_overlay",
    "remove_swiglu_overlay",
    "fused_swiglu",
    "fused_mlp",
]
