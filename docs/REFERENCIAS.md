# Referências e adaptações

Código adaptado para módulos locais em `src/genpets/`. O pipeline não importa nem vincula os repositórios IMD3004/IMD1114 em runtime.

## IMD3004 (consulta)

| Destino local | Origem | Adaptação |
|---|---|---|
| `models/cgan.py` | `imd3004-202602/labs/[TAREFA]_lab_3A_Conditional_DCGANs.ipynb` | one-hot -> embedding; 64x64 RGB |
| `models/wgan.py` (ainda não incluído; cGAN estável no piloto) | `labs/[TAREFA]_lab_3B_WGANs_resolucao.ipynb` | reservado se houver instabilidade |
| `models/ae.py` | `entregas-unidade-2/TAREFA_lab_7_AEs_resolucao.ipynb` | decoder condicionado + prior empírico por raça |
| `models/vae.py` | `entregas-unidade-2/TAREFA_lab_8_VAEs_resolucao.ipynb` | encoder/decoder condicionados |
| `models/ddpm.py` | labs 9/10 + `diffusion_utils.py` / `diffusion_hf_utils.py` | U-Net pequena + embed de raça (família `ddpm`, T tipicamente 40 no piloto Fashion) |
| `models/ddpm_unet.py` | mesma base DDPM + U-Net nível A | família `ddpm_unet`: skips + FiLM + base=64, T=1000 (Ho et al.); evidência separada de `ddpm` |
| `models/flow.py` | `labs/[TAREFA]_lab_11_NFs_resolucao.ipynb` + `flow_utils.py` | RealNVP simples (família `flow`); partição por canais |
| `models/flow_ms.py` | RealNVP/Glow (Dinh et al.) + lab NF | família `flow_ms`: logit+dequant, ActNorm, zero-init s/t, full-res antes do squeeze, multi-scale, grad clip / lr 1e-3 |
| `eval/prdc_metrics.py` | `labs/[TAREFA]_lab_4_MPR_resolucao.ipynb` | `prdc` com features Inception alinhadas ao Fréchet interno |
| `data/fashion.py` + `scripts/02b_prepare_fashion.py` | `torchvision.datasets.FashionMNIST` + labs 2B/3A/4 (carga) | pad 28→32, replicate 1→3, val estratificada, sem segmentação |
| `models/fashion_classifier.py` | `labs/[TAREFA]_lab_4_MPR_resolucao.ipynb` (CNN 32→64→128 + pool) | entrada 32x32 RGB; features `proj` para Fréchet/PRDC Fashion |
| métricas `*_fashion_clf` | lab 4 MPR + Fréchet genérico em `eval/fid.py` | extrator FashionCNN congelado (não Inception) |

PDFs consultados (teoria): `04._GANs_1.pdf`, `05._GANs_2.pdf`, `06._Avaliao_de_Qualidade_em_Modelos_Generativos_*.pdf`, `10._AEs.pdf`, `11._VAEs.pdf`, `12._DDPM_1.pdf`, `13._DDPM_2.pdf`, `15._NFs.pdf`.

## IMD1114 (consulta)

| Destino local | Origem | Adaptação |
|---|---|---|
| `models/classifier.py` | `notebooks/search-modelo.ipynb` (`TransferMultiTaskCNN`) | classes locais + checkpoint `state_dict` |
| `assets/weights/classifier_resnet50_multitask_016.pt` | `notebooks/search_results/final/final_phase_c_transfer_finetune_016.pt` | cópia local |
| `assets/trimaps/` | `Oxford-IIIT-Pet-Dataset/annotations/trimaps/` (subconjunto 2000) | cópia + `SHA256SUMS` |

## Implementado localmente (sem lab)

- Auditoria, segmentação DeepLabV3, composição em fundo branco, elegibilidade por fração de área
- Fréchet interno (`eval/fid.py`), Friedman/Nemenyi, retomada por época, scripts CLI
- Segundo dataset Fashion-MNIST: preparação, classificador próprio, runs em `runs/fashion_mnist/`, orquestrador `run_pipeline_fashion.sh`
