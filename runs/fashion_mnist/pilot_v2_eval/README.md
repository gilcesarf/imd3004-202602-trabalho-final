# Piloto Fashion-MNIST v2 — grades por classe

Versão Markdown do [`index.html`](index.html) para visualização no GitHub (sem zoom ao clicar).

Eval no split **val** · 40 fakes por modelo (1 real + 4 geradas por grade).

## Resumo do eval

| Métrica | ae | vae | cgan | ddpm_unet | flow_ms |
|---|---:|---:|---:|---:|---:|
| Fréchet ↓ | 12.51 | 20.59 | 15.42 | 9.34 | 48.66 |
| adh_acc | 0.875 | 0.825 | 1.000 | 0.825 | 0.575 |
| Prec.(P) | 0.975 | 0.900 | 0.900 | 0.950 | 0.925 |
| Rec.(R) | 0.960 | 0.917 | 0.854 | 0.998 | 0.718 |

### Legenda das métricas

- **Fréchet ↓** — distância de Fréchet entre as distribuições de features reais e geradas (CNN Fashion); menor é melhor.
- **adh_acc** — fração de fakes cuja classe pedida o classificador confirma.
- **Prec.(P)** — MPR / precisão de variedades (lab 4; Kynkäänniemi et al. 2019 via `prdc`, k=5): fração das fakes que caem na hiperesfera do k-ésimo vizinho de algum real (realismo / fidelidade). Não é Precision÷Recall — MPR é o *par* (P, R).
- **Rec.(R)** — MPR / revocação de variedades (mesmo cálculo, k=5): fração dos reais cobertos pela hiperesfera do k-ésimo vizinho de alguma fake (cobertura / diversidade).

Documento completo do protocolo: [`../../../RESULTADOS_FASHION.md`](../../../RESULTADOS_FASHION.md).

## `t_shirt_top`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae t_shirt_top](ae/grid_t_shirt_top.png) | ![vae t_shirt_top](vae/grid_t_shirt_top.png) | ![cgan t_shirt_top](cgan/grid_t_shirt_top.png) | ![ddpm_unet t_shirt_top](ddpm_unet/grid_t_shirt_top.png) | ![flow_ms t_shirt_top](flow_ms/grid_t_shirt_top.png) |

## `trouser`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae trouser](ae/grid_trouser.png) | ![vae trouser](vae/grid_trouser.png) | ![cgan trouser](cgan/grid_trouser.png) | ![ddpm_unet trouser](ddpm_unet/grid_trouser.png) | ![flow_ms trouser](flow_ms/grid_trouser.png) |

## `pullover`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae pullover](ae/grid_pullover.png) | ![vae pullover](vae/grid_pullover.png) | ![cgan pullover](cgan/grid_pullover.png) | ![ddpm_unet pullover](ddpm_unet/grid_pullover.png) | ![flow_ms pullover](flow_ms/grid_pullover.png) |

## `dress`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae dress](ae/grid_dress.png) | ![vae dress](vae/grid_dress.png) | ![cgan dress](cgan/grid_dress.png) | ![ddpm_unet dress](ddpm_unet/grid_dress.png) | ![flow_ms dress](flow_ms/grid_dress.png) |

## `coat`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae coat](ae/grid_coat.png) | ![vae coat](vae/grid_coat.png) | ![cgan coat](cgan/grid_coat.png) | ![ddpm_unet coat](ddpm_unet/grid_coat.png) | ![flow_ms coat](flow_ms/grid_coat.png) |

## `sandal`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae sandal](ae/grid_sandal.png) | ![vae sandal](vae/grid_sandal.png) | ![cgan sandal](cgan/grid_sandal.png) | ![ddpm_unet sandal](ddpm_unet/grid_sandal.png) | ![flow_ms sandal](flow_ms/grid_sandal.png) |

## `shirt`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae shirt](ae/grid_shirt.png) | ![vae shirt](vae/grid_shirt.png) | ![cgan shirt](cgan/grid_shirt.png) | ![ddpm_unet shirt](ddpm_unet/grid_shirt.png) | ![flow_ms shirt](flow_ms/grid_shirt.png) |

## `sneaker`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae sneaker](ae/grid_sneaker.png) | ![vae sneaker](vae/grid_sneaker.png) | ![cgan sneaker](cgan/grid_sneaker.png) | ![ddpm_unet sneaker](ddpm_unet/grid_sneaker.png) | ![flow_ms sneaker](flow_ms/grid_sneaker.png) |

## `bag`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae bag](ae/grid_bag.png) | ![vae bag](vae/grid_bag.png) | ![cgan bag](cgan/grid_bag.png) | ![ddpm_unet bag](ddpm_unet/grid_bag.png) | ![flow_ms bag](flow_ms/grid_bag.png) |

## `ankle_boot`

| ae | vae | cgan | ddpm_unet | flow_ms |
|---|---|---|---|---|
| **ae**<br/>Fréchet 12.5 · adh 0.88 · P=0.97 · R=0.96 | **vae**<br/>Fréchet 20.6 · adh 0.82 · P=0.90 · R=0.92 | **cgan**<br/>Fréchet 15.4 · adh 1.00 · P=0.90 · R=0.85 | **ddpm_unet**<br/>Fréchet 9.3 · adh 0.82 · P=0.95 · R=1.00 | **flow_ms**<br/>Fréchet 48.7 · adh 0.57 · P=0.93 · R=0.72 |
| ![ae ankle_boot](ae/grid_ankle_boot.png) | ![vae ankle_boot](vae/grid_ankle_boot.png) | ![cgan ankle_boot](cgan/grid_ankle_boot.png) | ![ddpm_unet ankle_boot](ddpm_unet/grid_ankle_boot.png) | ![flow_ms ankle_boot](flow_ms/grid_ankle_boot.png) |

