# Insumos externos (assets/)

## Trimaps

- Ruta: `assets/trimaps/*.png` (2000 archivos del subset)
- Integridad: `assets/trimaps/SHA256SUMS`
- Origen: Oxford-IIIT Pet annotations (copiados en la preparacion del repo)

Verificacion:

```bash
cd assets/trimaps && shasum -a 256 -c SHA256SUMS | tail
```

## Pesos del clasificador

| Archivo | SHA256 | Notas |
|---|---|---|
| `assets/weights/classifier_resnet50_multitask_016.pt` | `1b3e4340e62a6242fddda80473c959d54fb1c02799885281b78f3ef45be1bc62` | Copia del checkpoint IMD1114 (`model_state_dict`) |
| `assets/weights/classifier_frozen.pt` | `847eaadcac0d8bed069c6d01ec9f587cfab3b1cb4a0bd282d123c0e1ef8048d3` | Checkpoint local congelado (val F1≈0.57; test diferido a etapa 8) |
| `assets/weights/fashion_classifier_frozen.pt` | `05ef455ca9651868fcb4b0379bb7c3b0fdea9dec1b4e9d62fe11a6b0376b63ac` | FashionCNN congelado (Frechet/PRDC/adh Fashion) |

Verificacion: `shasum -a 256 -c assets/weights/SHA256SUMS`

## Pesos torchvision (descarga automatica en cache)

- DeepLabV3-ResNet50 COCO (`torchvision`)
- Inception-v3 ImageNet (`torchvision`) — usado como **variante interna** de Frechet
- ResNet50 ImageNet (backbone del clasificador si se reconstruye)

No se requieren los repositorios IMD3004/IMD1114 en runtime.
