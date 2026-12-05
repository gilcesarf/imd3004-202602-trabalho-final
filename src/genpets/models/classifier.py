"""Classificador multitarefa ResNet50 (raça + espécie).

Adaptado de imd1114 notebooks/search-modelo.ipynb (TransferMultiTaskCNN).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models


def get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"activation desconhecida: {name}")


@dataclass
class MultiTaskCNNConfig:
    model_family: str = "transfer"
    channels: list[int] | None = None
    pool_after_block: list[bool] | None = None
    activation: str = "relu"
    use_batch_norm: bool = True
    use_global_avg_pool: bool = False
    transfer_backbone: str | None = "resnet50"
    use_pretrained_weights: bool = True
    freeze_backbone: bool = True
    unfreeze_last_n_blocks: int = 3
    species_dropout: float = 0.3
    breed_dropout: float = 0.4
    head_hidden_dim: int | None = 256
    optimizer: str = "adamw"
    lr: float = 1e-4
    epochs: int = 30
    batch_size: int = 32
    weight_decay: float = 1e-3
    w_species: float = 0.5
    w_breed: float = 1.0
    label_smoothing_species: float = 0.05
    label_smoothing_breed: float = 0.10


class MultiTaskHeadBuilder:
    @staticmethod
    def build_head(
        input_dim: int,
        output_dim: int,
        dropout: float,
        hidden_dim: int | None,
        activation: str,
    ) -> nn.Module:
        layers: list[nn.Module] = []
        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))
        if hidden_dim is None:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            layers.append(nn.Linear(hidden_dim, output_dim))
        return nn.Sequential(*layers)


class TransferMultiTaskCNN(nn.Module):
    def __init__(self, num_breeds: int, config: MultiTaskCNNConfig):
        super().__init__()
        self.config = config
        if config.transfer_backbone is None:
            raise ValueError("transfer_backbone obrigatório")
        backbone, feature_dim = self._build_transfer_backbone(config)
        self.backbone = backbone
        self.feature_dim = feature_dim
        if config.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        if config.unfreeze_last_n_blocks > 0:
            self._unfreeze_last_blocks(config.unfreeze_last_n_blocks)
        self.species_head = MultiTaskHeadBuilder.build_head(
            feature_dim, 2, config.species_dropout, config.head_hidden_dim, config.activation
        )
        self.breed_head = MultiTaskHeadBuilder.build_head(
            feature_dim,
            num_breeds,
            config.breed_dropout,
            config.head_hidden_dim,
            config.activation,
        )

    def _build_transfer_backbone(self, config: MultiTaskCNNConfig):
        if config.transfer_backbone != "resnet50":
            raise ValueError("Só resnet50 suportado neste projeto")
        weights = models.ResNet50_Weights.DEFAULT if config.use_pretrained_weights else None
        model = models.resnet50(weights=weights)
        feature_dim = model.fc.in_features
        backbone = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
            model.avgpool,
            nn.Flatten(),
        )
        return backbone, feature_dim

    def _unfreeze_last_blocks(self, n_blocks: int) -> None:
        children = list(self.backbone.children())
        n_blocks = min(n_blocks, len(children))
        for child in children[-n_blocks:]:
            for p in child.parameters():
                p.requires_grad = True

    def forward(self, x: torch.Tensor):
        feats = self.backbone(x)
        return self.species_head(feats), self.breed_head(feats)


FINAL_CONFIG = MultiTaskCNNConfig(
    model_family="transfer",
    transfer_backbone="resnet50",
    use_pretrained_weights=True,
    freeze_backbone=True,
    unfreeze_last_n_blocks=3,
    species_dropout=0.3,
    breed_dropout=0.4,
    head_hidden_dim=256,
    lr=1e-4,
    weight_decay=1e-3,
    w_species=0.5,
    w_breed=1.0,
)


def build_classifier(num_breeds: int = 10, pretrained_backbone: bool = True) -> TransferMultiTaskCNN:
    cfg = MultiTaskCNNConfig(**{**asdict(FINAL_CONFIG), "use_pretrained_weights": pretrained_backbone})
    return TransferMultiTaskCNN(num_breeds=num_breeds, config=cfg)


def save_classifier_checkpoint(path: Path, model: TransferMultiTaskCNN, meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": asdict(model.config),
        "num_breeds": model.breed_head[-1].out_features
        if isinstance(model.breed_head[-1], nn.Linear)
        else 10,
        "meta": meta or {},
    }
    # breed head last linear
    for m in reversed(list(model.breed_head.modules())):
        if isinstance(m, nn.Linear):
            payload["num_breeds"] = m.out_features
            break
    torch.save(payload, path)


def load_classifier_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> TransferMultiTaskCNN:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(payload, TransferMultiTaskCNN):
        return payload
    if isinstance(payload, dict) and "state_dict" in payload:
        cfg = MultiTaskCNNConfig(**payload.get("config", asdict(FINAL_CONFIG)))
        # não baixar pesos ImageNet ao carregar checkpoint próprio
        cfg.use_pretrained_weights = False
        model = TransferMultiTaskCNN(num_breeds=int(payload.get("num_breeds", 10)), config=cfg)
        model.load_state_dict(payload["state_dict"])
        return model
    raise ValueError(f"Formato de checkpoint não suportado: {type(payload)}")
