"""CMCAF network.

Paper:
    CMCAF: Conditional Multi-scale Cross-Modal Adaptive Fusion network for
    RGB-T salient object detection.

The implementation follows the paper terminology and is organized into the
four components introduced in Sec. 3.1:
    1) Shared Swin Backbone (SSB)
    2) Thermal-Conditioned Modulation (TCM)
    3) Scale-Aware Fusion (SAF)
    4) Thermal-Guided Gating Decoder (TGGD)

The same architecture can be retrained for RGB-D SOD by replacing the thermal
input with depth, as described in Sec. 4.4 of the paper.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.swinNet import SwinTransformer


FeaturePyramid = Tuple[Tensor, Tensor, Tensor, Tensor]


class SharedSwinBackbone(nn.Module):
    """Shared Swin Backbone (SSB).

    A single Swin Transformer is called for both modalities, so RGB and
    thermal/depth inputs share exactly the same encoder weights.
    """

    def __init__(self, base_channels: int = 128) -> None:
        super().__init__()
        self.backbone = SwinTransformer(
            embed_dim=base_channels,
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
        )

    def forward(self, x: Tensor) -> FeaturePyramid:
        outputs = self.backbone(x)
        if not isinstance(outputs, (tuple, list)) or len(outputs) < 5:
            raise RuntimeError(
                "SwinTransformer must return at least five feature tensors; "
                "CMCAF uses outputs[1:5] as X1, X2, X3, and X4."
            )
        x1, x2, x3, x4 = outputs[1], outputs[2], outputs[3], outputs[4]
        return x1, x2, x3, x4

    def load_pretrained(self, checkpoint_path: str) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            checkpoint = checkpoint["model"]
        self.backbone.load_state_dict(checkpoint, strict=False)


class ThermalConditionedModulation(nn.Module):
    """Thermal-Conditioned Modulation (TCM), Sec. 3.2 / Fig. 3.

    TCM transforms the deepest RGB feature with three parallel depthwise
    convolution branches and low-dimensional self-attention. The thermal
    bottleneck feature is compressed into a channel-wise reliability gate that
    modulates the RGB semantic representation through residual amplification.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 8,
        attention_dim: int | None = None,
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive")
        if reduction <= 0:
            raise ValueError("reduction must be positive")

        attention_dim = attention_dim or max(8, channels // reduction)
        condition_dim = max(1, channels // reduction)

        # Eq. (1): parallel multi-scale depthwise convolutions.
        self.dwconv3 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1,
            groups=channels, bias=False,
        )
        self.dwconv5 = nn.Conv2d(
            channels, channels, kernel_size=5, padding=2,
            groups=channels, bias=False,
        )
        self.dwconv3_dilated = nn.Conv2d(
            channels, channels, kernel_size=3, padding=2, dilation=2,
            groups=channels, bias=False,
        )

        # Eq. (2): concatenate -> BN -> 1x1 PW projection -> ReLU.
        self.context_projection = nn.Sequential(
            nn.BatchNorm2d(channels * 3),
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )

        # Eqs. (3)-(5): low-dimensional Q/K/V and projection back to C_m.
        self.qkv_projection = nn.Conv2d(
            channels, attention_dim * 3, kernel_size=1, bias=False
        )
        self.local_projection = nn.Conv2d(
            attention_dim, channels, kernel_size=1, bias=False
        )
        self.attention_scale = attention_dim ** -0.5

        # Eq. (7): GAP -> channel reduction -> ReLU -> channel projection.
        self.thermal_condition = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, condition_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(condition_dim, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x_rgb4: Tensor, x_t4: Tensor) -> Tensor:
        if x_rgb4.shape != x_t4.shape:
            raise ValueError(
                "TCM expects aligned RGB and thermal bottleneck features with "
                f"the same shape, got {tuple(x_rgb4.shape)} and {tuple(x_t4.shape)}."
            )

        # Eqs. (1)-(2): multi-scale RGB semantic transformation.
        multi_scale = torch.cat(
            [
                self.dwconv3(x_rgb4),
                self.dwconv5(x_rgb4),
                self.dwconv3_dilated(x_rgb4),
            ],
            dim=1,
        )
        m_tilde = self.context_projection(multi_scale)

        # Eqs. (3)-(4): scaled dot-product attention in a reduced channel space.
        qkv = self.qkv_projection(m_tilde)
        q, k, v = torch.chunk(qkv, chunks=3, dim=1)
        batch_size, attention_dim, height, width = q.shape
        num_tokens = height * width

        q = q.flatten(2).transpose(1, 2)          # B x HW x s
        k = k.flatten(2)                           # B x s x HW
        v = v.flatten(2).transpose(1, 2)          # B x HW x s

        attention = torch.softmax(
            torch.bmm(q, k) * self.attention_scale,
            dim=-1,
        )
        local = torch.bmm(attention, v)            # B x HW x s
        local = local.transpose(1, 2).reshape(
            batch_size, attention_dim, height, width
        )

        # Eqs. (5)-(6): project local attention back and add it to M_tilde.
        local_hat = self.local_projection(local)
        m = m_tilde + local_hat

        # Eqs. (7)-(9): bounded thermal-conditioned residual amplification.
        s_c = self.thermal_condition(x_t4)
        y4 = m * (1.0 + s_c)
        return y4


class ScaleAwareFusion(nn.Module):
    """Scale-Aware Fusion (SAF), Sec. 3.3 / Fig. 4.

    SAF fuses the three non-bottleneck encoder scales {E1, E2, E3}. Each scale
    is projected to the decoder-stage channel dimension, resized to the target
    resolution, and combined with three softmax-normalized learnable weights.
    """

    def __init__(
        self,
        in_channels: Sequence[int] = (128, 256, 512),
        out_channels: int = 128,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError("SAF expects exactly three encoder scales (E1, E2, E3).")

        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for ch in in_channels
            ]
        )
        self.scale_logits = nn.Parameter(torch.ones(3))

    def forward(
        self,
        encoder_features: Sequence[Tensor],
        target_size: Tuple[int, int],
    ) -> Tensor:
        if len(encoder_features) != 3:
            raise ValueError("SAF forward expects exactly three encoder features.")

        aligned = []
        for feature, projection in zip(encoder_features, self.projections):
            feature = projection(feature)
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(
                    feature,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            aligned.append(feature)

        alpha = torch.softmax(self.scale_logits, dim=0)
        return sum(weight * feature for weight, feature in zip(alpha, aligned))


class ThermalGuidedGatingUnit(nn.Module):
    """Thermal-Guided Gating Unit used inside TGGD, Eq. (15)-(16)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden_channels = max(1, channels // reduction)

        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, s_rgb: Tensor, s_t: Tensor) -> Tensor:
        if s_rgb.shape != s_t.shape:
            raise ValueError(
                "Thermal-Guided Gating Unit expects aligned RGB and thermal "
                f"skip features, got {tuple(s_rgb.shape)} and {tuple(s_t.shape)}."
            )

        g_c = self.channel_gate(s_t)
        g_s = self.spatial_gate(s_t)

        # Eq. (16): G^i = (1 + g_c^i) * (1 + g_s^i)
        #             S^i = S_rgb^i * (1 + G^i)
        gating = (1.0 + g_c) * (1.0 + g_s)
        return s_rgb * (1.0 + gating)


class DSConv3x3(nn.Module):
    """Compact 3x3 depthwise-separable convolution used by TGGD."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.depthwise_bn = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.pointwise_bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.activation(self.depthwise_bn(self.depthwise(x)))
        x = self.activation(self.pointwise_bn(self.pointwise(x)))
        return x


class ThermalGuidedGatingDecoder(nn.Module):
    """Thermal-Guided Gating Decoder (TGGD), Sec. 3.4 / Fig. 5."""

    def __init__(
        self,
        decoder_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.gating_unit = ThermalGuidedGatingUnit(skip_channels)
        self.fusion = DSConv3x3(decoder_channels + skip_channels, out_channels)

    def forward(self, y_next: Tensor, s_rgb: Tensor, s_t: Tensor) -> Tensor:
        s = self.gating_unit(s_rgb, s_t)
        y_up = F.interpolate(
            y_next,
            size=s.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.fusion(torch.cat([y_up, s], dim=1))


class DeepSupervisionHead(nn.Module):
    """1x1 prediction head for an intermediate CMCAF feature map."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.predict = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, feature: Tensor, output_size: Tuple[int, int]) -> Tensor:
        prediction = self.predict(feature)
        if prediction.shape[-2:] != output_size:
            prediction = F.interpolate(
                prediction,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        return prediction


class CMCAF(nn.Module):
    """Conditional Multi-scale Cross-Modal Adaptive Fusion network."""

    def __init__(self, base_channels: int = 128) -> None:
        super().__init__()
        if base_channels != 128:
            raise ValueError(
                "The paper configuration uses base_channels=128. "
                "Change this only together with the Swin backbone definition."
            )

        channels = (base_channels, base_channels * 2, base_channels * 4, base_channels * 8)
        c1, c2, c3, c4 = channels
        saf_input_channels = channels[:3]

        # Sec. 3.1: four core CMCAF components.
        self.ssb = SharedSwinBackbone(base_channels=base_channels)
        self.tcm = ThermalConditionedModulation(channels=c4)

        # SAF creates structured RGB and thermal skip connections S_rgb^i / S_t^i.
        self.saf_rgb_s1 = ScaleAwareFusion(saf_input_channels, out_channels=c1)
        self.saf_rgb_s2 = ScaleAwareFusion(saf_input_channels, out_channels=c2)
        self.saf_rgb_s3 = ScaleAwareFusion(saf_input_channels, out_channels=c3)
        self.saf_t_s1 = ScaleAwareFusion(saf_input_channels, out_channels=c1)
        self.saf_t_s2 = ScaleAwareFusion(saf_input_channels, out_channels=c2)
        self.saf_t_s3 = ScaleAwareFusion(saf_input_channels, out_channels=c3)

        self.tggd3 = ThermalGuidedGatingDecoder(
            decoder_channels=c4, skip_channels=c3, out_channels=c3
        )
        self.tggd2 = ThermalGuidedGatingDecoder(
            decoder_channels=c3, skip_channels=c2, out_channels=c2
        )
        self.tggd1 = ThermalGuidedGatingDecoder(
            decoder_channels=c2, skip_channels=c1, out_channels=c1
        )

        # Final high-resolution prediction in Fig. 2.
        self.final_conv = nn.Sequential(
            nn.Conv2d(c1, c1 // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1 // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // 4, 1, kernel_size=1),
        )

        # Four intermediate prediction maps for weighted deep supervision.
        self.deep_supervision_y1 = DeepSupervisionHead(c1)
        self.deep_supervision_y2 = DeepSupervisionHead(c2)
        self.deep_supervision_y3 = DeepSupervisionHead(c3)
        self.deep_supervision_y4 = DeepSupervisionHead(c4)

    def load_pretrained_backbone(self, checkpoint_path: str) -> None:
        """Initialize the SSB with the pretrained Swin Transformer weights."""
        self.ssb.load_pretrained(checkpoint_path)
        print(f"Loaded pretrained Swin backbone: {checkpoint_path}")

    def forward(
        self,
        rgb: Tensor,
        thermal: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if rgb.ndim != 4 or thermal.ndim != 4:
            raise ValueError("CMCAF inputs must be 4D tensors [B, C, H, W].")
        if rgb.shape != thermal.shape:
            raise ValueError(
                "CMCAF expects aligned RGB and thermal/depth inputs with the "
                f"same shape, got {tuple(rgb.shape)} and {tuple(thermal.shape)}."
            )

        output_size = rgb.shape[-2:]

        # Shared-weight dual-modal encoding: X_rgb1...X_rgb4 / X_t1...X_t4.
        x_rgb1, x_rgb2, x_rgb3, x_rgb4 = self.ssb(rgb)
        x_t1, x_t2, x_t3, x_t4 = self.ssb(thermal)

        rgb_scales = (x_rgb1, x_rgb2, x_rgb3)
        thermal_scales = (x_t1, x_t2, x_t3)

        # SAF: decoder-oriented, scale-adaptive structured skip connections.
        s_rgb1 = self.saf_rgb_s1(rgb_scales, x_rgb1.shape[-2:])
        s_rgb2 = self.saf_rgb_s2(rgb_scales, x_rgb2.shape[-2:])
        s_rgb3 = self.saf_rgb_s3(rgb_scales, x_rgb3.shape[-2:])
        s_t1 = self.saf_t_s1(thermal_scales, x_t1.shape[-2:])
        s_t2 = self.saf_t_s2(thermal_scales, x_t2.shape[-2:])
        s_t3 = self.saf_t_s3(thermal_scales, x_t3.shape[-2:])

        # TCM bottleneck and hierarchical TGGD reconstruction (Y4 -> Y1).
        y4 = self.tcm(x_rgb4, x_t4)
        y3 = self.tggd3(y4, s_rgb3, s_t3)
        y2 = self.tggd2(y3, s_rgb2, s_t2)
        y1 = self.tggd1(y2, s_rgb1, s_t1)

        # Final prediction and four deep-supervision predictions.
        final_feature = F.interpolate(
            y1,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        p_final = self.final_conv(final_feature)
        p_y1 = self.deep_supervision_y1(y1, output_size)
        p_y2 = self.deep_supervision_y2(y2, output_size)
        p_y3 = self.deep_supervision_y3(y3, output_size)
        p_y4 = self.deep_supervision_y4(y4, output_size)

        return p_final, p_y1, p_y2, p_y3, p_y4


if __name__ == "__main__":
    model = CMCAF()
    rgb = torch.randn(1, 3, 384, 384)
    thermal = torch.randn(1, 3, 384, 384)
    outputs = model(rgb, thermal)
    print([tuple(output.shape) for output in outputs])
