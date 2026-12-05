# Insumos externos (assets/)

## Trimaps

- Caminho: `assets/trimaps/*.png` (2000 arquivos do subconjunto)
- Integridade: `assets/trimaps/SHA256SUMS`
- Origem: anotações do Oxford-IIIT Pet (copiadas na preparação do repositório)

Verificação:

```bash
cd assets/trimaps && shasum -a 256 -c SHA256SUMS | tail
```

## Pesos do classificador

| Arquivo | SHA256 | Notas |
|---|---|---|
| `assets/weights/classifier_resnet50_multitask_016.pt` | `1b3e4340e62a6242fddda80473c959d54fb1c02799885281b78f3ef45be1bc62` | Cópia do checkpoint IMD1114 (`model_state_dict`) |
| `assets/weights/classifier_frozen.pt` | `847eaadcac0d8bed069c6d01ec9f587cfab3b1cb4a0bd282d123c0e1ef8048d3` | Checkpoint local congelado (val F1≈0.57; teste adiado para a etapa 8) |
| `assets/weights/fashion_classifier_frozen.pt` | `05ef455ca9651868fcb4b0379bb7c3b0fdea9dec1b4e9d62fe11a6b0376b63ac` | FashionCNN congelado (Fréchet/PRDC/aderência Fashion) |

Verificação: `shasum -a 256 -c assets/weights/SHA256SUMS`

## Pesos torchvision (download automático em cache)

- DeepLabV3-ResNet50 COCO (`torchvision`)
- Inception-v3 ImageNet (`torchvision`) — usado como **variante interna** de Fréchet
- ResNet50 ImageNet (backbone do classificador se for reconstruído)

Os repositórios IMD3004/IMD1114 não são necessários em runtime.
