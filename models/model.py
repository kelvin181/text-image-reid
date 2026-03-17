import torch
import torch.nn as nn
import torchvision.transforms as transforms
import clip

from models.clip import VisionTransformer_clip
from models.bert import Bert


def _weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1 and m.affine:
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0.0)


class _ClipLanguageModel:
    """Adapter so retrieval.py can call model.language_model.pre_process([text])."""

    def pre_process(self, texts):
        tokens = clip.tokenize(texts, truncate=True)
        return tokens, None, None, None


class _BertLanguageModel:
    """Adapter wrapping Bert.pre_process for the retrieval pipeline."""

    def __init__(self, bert: Bert):
        self._bert = bert

    def pre_process(self, texts):
        return self._bert.pre_process(texts)


class ClipWrapper(nn.Module):
    """Zero-shot CLIP (ViT-B/16): both image and text encoders share a 512-dim space.

    This is the working zero-shot baseline — no fine-tuning required.
    Measured mAP on CUHK-PEDES (500 queries): 0.0479, Recall@1: 0.05.
    """

    def __init__(self, device='cpu'):
        super().__init__()
        self.clip_model, self.preprocess = clip.load("ViT-B/16", device=device)
        self.clip_model.float()
        self.language_model = _ClipLanguageModel()

    def encode_image(self, images):
        """Returns [B, 1, 512]."""
        feats = self.clip_model.encode_image(images).float()
        return feats.unsqueeze(1)

    def encode_text(self, tokens, segments=None, input_masks=None):
        """Returns [B, 1, 512]."""
        feats = self.clip_model.encode_text(tokens).float()
        return feats.unsqueeze(1)

    def forward(self, images, tokens, segments=None, input_masks=None):
        return self.encode_image(images), self.encode_text(tokens)


class CFineBaselineWrapper(nn.Module):
    """+CLIP baseline from CFine (Table IV ablation, row No.1).

    Architecture:
    - Image encoder: CLIP ViT-B/16 with projection head removed → [B, 197, 768]
    - Text encoder:  BERT-base-uncased → [B, 100, 768]
    - Global feature: CLS token (index 0) from each encoder
    - BatchNorm1d(768) applied to both global features

    NOTE: This model requires fine-tuning with CMPM + CMPC + Triplet losses on
    CUHK-PEDES to be useful. Without trained weights it performs near-randomly.
    The paper reports 65.56% Rank-1 after 50 epochs of training.
    """

    def __init__(self, device='cpu'):
        super().__init__()

        # Image encoder: CLIP ViT-B/16 with projection head removed
        clip_model, _ = clip.load('ViT-B/16', device=device)
        state_dict = clip_model.visual.state_dict()
        vision_width = state_dict['conv1.weight'].shape[0]
        vision_layers = len(
            [k for k in state_dict if k.startswith('transformer.') and k.endswith('.attn.in_proj_weight')]
        )
        vision_patch_size = state_dict['conv1.weight'].shape[-1]
        grid_size = round((state_dict['positional_embedding'].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
        vision_heads = vision_width // 64
        self.image_model = VisionTransformer_clip(
            input_resolution=image_resolution,
            patch_size=vision_patch_size,
            width=vision_width,
            layers=vision_layers,
            heads=vision_heads,
        )
        if 'proj' in state_dict:
            del state_dict['proj']
        self.image_model.load_state_dict(state_dict)
        self.image_model.float()

        # Text encoder: BERT-base-uncased
        self.language_model = _BertLanguageModel(Bert())

        # BatchNorm bottlenecks (Kaiming init, bias frozen — as per CFine)
        self.bottleneck_image = nn.BatchNorm1d(768)
        self.bottleneck_image.bias.requires_grad_(False)
        self.bottleneck_image.apply(_weights_init_kaiming)

        self.bottleneck_text = nn.BatchNorm1d(768)
        self.bottleneck_text.bias.requires_grad_(False)
        self.bottleneck_text.apply(_weights_init_kaiming)

        # ImageNet normalisation (matches CFine training preprocessing)
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def encode_image(self, images):
        """Returns [B, 1, 768]."""
        image_feats, _ = self.image_model(images)
        global_feat = self.bottleneck_image(image_feats[:, 0, :])
        return global_feat.unsqueeze(1)

    def encode_text(self, tokens, segments=None, input_masks=None):
        """Returns [B, 1, 768]."""
        bert = self.language_model._bert
        text_feats, _ = bert(tokens, segments, input_masks)
        global_feat = self.bottleneck_text(text_feats[:, 0, :])
        return global_feat.unsqueeze(1)

    def forward(self, images, tokens, segments=None, input_masks=None):
        return self.encode_image(images), self.encode_text(tokens, segments, input_masks)


_MODELS = {
    'clip-vit-b-16': ClipWrapper,
    'cfine-baseline': CFineBaselineWrapper,
}


def load_model(device='cpu', model_name='clip-vit-b-16') -> nn.Module:
    if model_name not in _MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(_MODELS)}")
    model = _MODELS[model_name](device=device)
    model.to(device)
    model.eval()
    return model
