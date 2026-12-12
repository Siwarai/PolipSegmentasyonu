"""timm swin_tiny_patch4_window7_224 (img_size=512) kodlayıcılı U-Net segmentasyon mimarisi."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpSkipBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UpRefineBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor, target_size: tuple[int, int] | None = None) -> torch.Tensor:
        if target_size is not None:
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv(x)


class SwinUNet(nn.Module):
    """Swin-Tiny kodlayıcı + 4 ölçekli skip-connection U-Net çözücü (ikili segmentasyon)."""

    def __init__(
        self,
        encoder_name: str = "swin_tiny_patch4_window7_224",
        pretrained: bool = True,
        in_channels: int = 3,
        num_classes: int = 1,
        img_size: int = 512,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.img_size = img_size

        self.encoder = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=True,
            img_size=img_size,
        )
        self.enc_channels: list[int] = list(self.encoder.feature_info.channels())
        if len(self.enc_channels) != 4:
            raise ValueError(f"Beklenen 4 kodlayıcı ölçeği yerine {len(self.enc_channels)} alındı.")

        c0, c1, c2, c3 = self.enc_channels  # [96, 192, 384, 768]

        self.dec3 = UpSkipBlock(c3, c2, 384)
        self.dec2 = UpSkipBlock(384, c1, 192)
        self.dec1 = UpSkipBlock(192, c0, 96)
        self.up_half = UpRefineBlock(96, 48)
        self.up_full = UpRefineBlock(48, 24)
        self.head = nn.Conv2d(24, num_classes, kernel_size=1)

    def _to_nchw(self, feat: torch.Tensor, expected_ch: int) -> torch.Tensor:
        # timm Swin modelleri özellikleri NHWC (B, H, W, C) döndürebilir
        if feat.ndim == 4 and feat.shape[-1] == expected_ch and feat.shape[1] != expected_ch:
            return feat.permute(0, 3, 1, 2).contiguous()
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_h, input_w = x.shape[-2], x.shape[-1]
        feats = self.encoder(x)
        f0, f1, f2, f3 = [
            self._to_nchw(f, ch) for f, ch in zip(feats, self.enc_channels)
        ]

        d3 = self.dec3(f3, f2)
        d2 = self.dec2(d3, f1)
        d1 = self.dec1(d2, f0)
        d_half = self.up_half(d1, target_size=(input_h // 2, input_w // 2))
        d_full = self.up_full(d_half, target_size=(input_h, input_w))
        return self.head(d_full)
