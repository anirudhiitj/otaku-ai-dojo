"""
Model Architectures - OTAKU AI DOJO
Supports: ConvNeXt-Large, ViT-Large (EVA02), EfficientNetV2-L, Swin-L
All loaded with ImageNet pretrained weights via timm.
"""
import torch
import torch.nn as nn
import timm


# ------------------------------------------------------------------------------
# ArcFace Head
# ------------------------------------------------------------------------------

class ArcFaceHead(nn.Module):
    """
    Additive Angular Margin Loss head for 630-class discrimination.
    Works as a drop-in replacement for nn.Linear in the classifier.
    """
    def __init__(self, in_features: int, num_classes: int, s: float = 64.0, m: float = 0.3):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

        import math
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None) -> torch.Tensor:
        import torch.nn.functional as F
        import math

        # Normalize features and weights
        x_norm = F.normalize(x, dim=1)
        w_norm = F.normalize(self.weight, dim=1)
        cosine = F.linear(x_norm, w_norm)  # (B, num_classes)

        if labels is None or not self.training:
            return cosine * self.s

        # Add angular margin to the target class
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return output * self.s


# ------------------------------------------------------------------------------
# Generic Backbone Wrapper
# ------------------------------------------------------------------------------

class AnimeClassifier(nn.Module):
    """
    Wraps a timm backbone with either a standard Linear head or ArcFace head.
    Supports feature extraction mode for ensemble/TTA.
    """
    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 630,
        pretrained: bool = True,
        img_size: int = 384,
        drop_path_rate: float = 0.2,
        use_arcface: bool = False,
        arcface_s: float = 64.0,
        arcface_m: float = 0.3,
        embedding_dim: int = 512,
    ):
        super().__init__()
        self.use_arcface = use_arcface
        self.num_classes = num_classes

        # Load backbone, remove classifier head
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,           # remove final head
            img_size=img_size if "vit" in backbone_name or "swin" in backbone_name else None,
            drop_path_rate=drop_path_rate,
        )
        feat_dim = self.backbone.num_features

        if use_arcface:
            self.neck = nn.Sequential(
                nn.Linear(feat_dim, embedding_dim),
                nn.BatchNorm1d(embedding_dim),
            )
            self.head = ArcFaceHead(embedding_dim, num_classes, s=arcface_s, m=arcface_m)
        else:
            self.head = nn.Linear(feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None) -> torch.Tensor:
        feat = self.backbone(x)
        if self.use_arcface:
            emb = self.neck(feat)
            return self.head(emb, labels)
        return self.head(feat)


# ------------------------------------------------------------------------------
# Model Factory
# ------------------------------------------------------------------------------

MODEL_REGISTRY = {
    # -- Tier 1: Best accuracy (H200 143GB) ------------------------
    # EVA02-Large: SOTA fine-grained, MIM+IN22k+IN1k pretrain
    "eva02_large":          "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
    # ConvNeXt-XXLarge: 846M params, LAION-2B+IN22k+IN1k CLIP pretrain
    "convnext_xxlarge":     "convnext_xxlarge.clip_laion2b_soup_ft_in1k",
    # ViT-Huge: 632M params, LAION2B CLIP pretrain, 336px
    "vit_huge":             "vit_huge_patch14_clip_336.laion2b_ft_in12k_in1k",
    # Swin-V2-Giant: 3B param hierarchical ViT, strong on fine-grained
    "swinv2_giant":         "swinv2_giant_patch4_window16_256",

    # -- Tier 2: Strong + faster ------------------------------------
    "convnext_large":       "convnext_large.fb_in22k_ft_in1k_384",
    "convnext_xlarge":      "convnext_xlarge.fb_in22k_ft_in1k_384",
    "vit_large":            "vit_large_patch16_384",
    "eva02_base":           "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
    "swin_large":           "swin_large_patch4_window12_384",

    # -- Tier 3: Fast baseline --------------------------------------
    "efficientnetv2_s":     "tf_efficientnetv2_s.in21k_ft_in1k",
    "efficientnetv2_l":     "tf_efficientnetv2_l.in21k_ft_in1k",
    "convnext_base":        "convnext_base.fb_in22k_ft_in1k_384",
}


def build_model(
    model_key: str,
    num_classes: int = 630,
    pretrained: bool = True,
    img_size: int = 384,
    drop_path_rate: float = 0.2,
    use_arcface: bool = False,
) -> AnimeClassifier:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_key}'. Available: {list(MODEL_REGISTRY)}")
    backbone_name = MODEL_REGISTRY[model_key]
    print(f"Building model: {backbone_name} (pretrained={pretrained})")
    return AnimeClassifier(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained=pretrained,
        img_size=img_size,
        drop_path_rate=drop_path_rate,
        use_arcface=use_arcface,
    )


def load_checkpoint(model: AnimeClassifier, ckpt_path: str, device: str = "cuda") -> AnimeClassifier:
    """Load a saved checkpoint, handling DataParallel prefix if present."""
    state = torch.load(ckpt_path, map_location=device)
    sd = state.get("model_state_dict", state)
    # Strip DataParallel 'module.' prefix
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    print(f"Loaded checkpoint: {ckpt_path}")
    return model


if __name__ == "__main__":
    # Quick sanity check
    model = build_model("convnext_large", num_classes=630, pretrained=False, img_size=384)
    x = torch.randn(2, 3, 384, 384)
    out = model(x)
    print(f"Output shape: {out.shape}")  # should be (2, 630)
