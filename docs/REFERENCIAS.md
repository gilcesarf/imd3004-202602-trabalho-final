# Referencias y adaptaciones

Codigo adaptado a modulos locales en `src/genpets/`. El pipeline no importa ni enlaza los repositorios IMD3004/IMD1114 en runtime.

## IMD3004 (consulta)

| Destino local | Origen | Adaptacion |
|---|---|---|
| `models/cgan.py` | `imd3004-202602/labs/[TAREFA]_lab_3A_Conditional_DCGANs.ipynb` | one-hot -> embedding; 64x64 RGB |
| `models/wgan.py` (no incluido aun; cGAN estable en piloto) | `labs/[TAREFA]_lab_3B_WGANs_resolucao.ipynb` | reservado si inestabilidad |
| `models/ae.py` | `entregas-unidade-2/TAREFA_lab_7_AEs_resolucao.ipynb` | decoder condicionado + prior empirico por raza |
| `models/vae.py` | `entregas-unidade-2/TAREFA_lab_8_VAEs_resolucao.ipynb` | encoder/decoder condicionados |
| `models/ddpm.py` | labs 9/10 + `diffusion_utils.py` / `diffusion_hf_utils.py` | U-Net pequena + embed de raza |
| `models/flow.py` | `labs/[TAREFA]_lab_11_NFs_resolucao.ipynb` + `flow_utils.py` | RealNVP en imagen + condicion en acoplamientos |
| `eval/prdc_metrics.py` | `labs/[TAREFA]_lab_4_MPR_resolucao.ipynb` | `prdc` con features Inception alineadas al Frechet interno |

PDFs consultados (teoria): `04._GANs_1.pdf`, `05._GANs_2.pdf`, `06._Avaliao_de_Qualidade_em_Modelos_Generativos_*.pdf`, `10._AEs.pdf`, `11._VAEs.pdf`, `12._DDPM_1.pdf`, `13._DDPM_2.pdf`, `15._NFs.pdf`.

## IMD1114 (consulta)

| Destino local | Origen | Adaptacion |
|---|---|---|
| `models/classifier.py` | `notebooks/search-modelo.ipynb` (`TransferMultiTaskCNN`) | clases locales + checkpoint `state_dict` |
| `assets/weights/classifier_resnet50_multitask_016.pt` | `notebooks/search_results/final/final_phase_c_transfer_finetune_016.pt` | copia local |
| `assets/trimaps/` | `Oxford-IIIT-Pet-Dataset/annotations/trimaps/` (subset 2000) | copia + `SHA256SUMS` |

## Implementado localmente (sin lab)

- Auditoria, segmentacion DeepLabV3, composicion fondo blanco, elegibilidad por fraccion de area
- Frechet interno (`eval/fid.py`), Friedman/Nemenyi, retomada por epoca, scripts CLI
