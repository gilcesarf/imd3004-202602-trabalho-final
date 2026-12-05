"""Loops de treinamento por família com retomada por época."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from genpets.common.device import resolve_device
from genpets.common.paths import assets_dir
from genpets.data.dataset import (
    build_dataset,
    is_fashion_dataset,
    load_dataset_config,
    resolve_class_names,
    resolve_dataset_id,
    tensor_to_rgb_uint8,
)
from genpets.eval.adherence import adherence_report, predict_fashion_classes
from genpets.eval.fid import frechet_from_features
from genpets.models.fashion_classifier import FashionFeatureExtractor, load_fashion_classifier
from genpets.models.ae import ConditionalAE
from genpets.models.cgan import ConditionalCGAN
from genpets.models.ddpm import CondDDPM
from genpets.models.ddpm_unet import CondDDPMUnet
from genpets.models.flow import CondRealNVP
from genpets.models.flow_ms import CondRealNVPMS
from genpets.models.vae import CondVAE, vae_loss
from genpets.train.checkpoint import load_checkpoint, save_checkpoint
from genpets.train.fashion_protocol import is_better_frechet, parse_gen_eval_cfg
from genpets.train.history import TrainingHistory
from genpets.train.seeds import set_seed
from genpets.train.stopctl import stop_requested, write_pipeline_state
import math


def make_loaders(dataset_dir: Path, batch_size: int, num_workers: int = 0, image_size: int | None = None):
    train_ds = build_dataset(dataset_dir, "train", eligible_only=True, image_size=image_size)
    val_ds = build_dataset(dataset_dir, "val", eligible_only=True, image_size=image_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def _progress(loader: Iterable, *, desc: str, leave: bool = True) -> Iterable:
    """Barra tqdm sobre batches (treino/validação)."""
    return tqdm(loader, desc=desc, leave=leave, dynamic_ncols=True)


def fit_and_write_ae_prior(
    model: ConditionalAE,
    ckpt_path: Path,
    train_loader: DataLoader,
    device: torch.device,
) -> None:
    """Ajusta prior empírico com o encoder do checkpoint e grava só nesse arquivo."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        return
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.fit_empirical_prior(train_loader, device)
    ckpt["model"] = model.state_dict()
    ckpt["prior_fitted"] = True
    save_checkpoint(ckpt_path, ckpt)


def _fashion_val_uint8(val_loader: DataLoader) -> np.ndarray:
    imgs: list[np.ndarray] = []
    for batch in tqdm(
        val_loader, desc="fashion val->uint8", leave=False, dynamic_ncols=True
    ):
        for i in range(batch["image"].size(0)):
            imgs.append(
                tensor_to_rgb_uint8(batch["image"][i], value_range="minus_one_one")
            )
    return np.stack(imgs, axis=0)


def _fashion_generative_val_metrics(
    model,
    *,
    extractor: FashionFeatureExtractor,
    clf: torch.nn.Module,
    real_features: np.ndarray,
    class_names: list[str],
    n_per_class: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Fréchet + aderência para qualquer gerador com ``generate``."""
    fakes: list[np.ndarray] = []
    req: list[int] = []
    for ci in tqdm(
        range(len(class_names)),
        desc="fashion gen_eval",
        leave=False,
        dynamic_ncols=True,
    ):
        gen = model.generate(ci, n_per_class, seed=seed + ci, device=device)
        for j in range(n_per_class):
            fakes.append(
                tensor_to_rgb_uint8(gen[j].detach().cpu(), value_range="minus_one_one")
            )
            req.append(ci)
    fake_np = np.stack(fakes, axis=0)
    fake_f = extractor.extract_from_uint8(fake_np, device)
    frechet = float(frechet_from_features(real_features, fake_f))
    pred = predict_fashion_classes(clf, fake_np, device)
    adh = adherence_report(np.asarray(req), pred, class_names=class_names)
    return {
        "val_frechet_fashion_clf": frechet,
        "val_adh_acc": float(adh["accuracy"]),
        "val_adh_f1": float(adh["f1_macro"]),
    }


def _infer_flow_n_layers(state_dict: dict[str, Any], default: int = 6) -> int:
    idxs = {int(k.split(".")[1]) for k in state_dict if k.startswith("layers.")}
    return (max(idxs) + 1) if idxs else default


def build_model(family: str, image_size: int = 128, num_breeds: int = 10, **kwargs):
    family = family.lower()
    if family in ("cgan", "gan"):
        kw = {k: v for k, v in kwargs.items() if k in ("z_dim",)}
        return ConditionalCGAN(num_breeds=num_breeds, image_size=image_size, **kw)
    if family == "ae":
        kw = {k: v for k, v in kwargs.items() if k in ("latent_dim",)}
        return ConditionalAE(num_breeds=num_breeds, image_size=image_size, **kw)
    if family == "vae":
        kw = {k: v for k, v in kwargs.items() if k in ("latent_dim",)}
        return CondVAE(num_breeds=num_breeds, image_size=image_size, **kw)
    if family == "ddpm":
        # Legado (CondUNetSmall); piloto Fashion usou T=40 via extra
        return CondDDPM(
            num_breeds=num_breeds,
            image_size=image_size,
            timesteps=int(kwargs.get("timesteps", 100)),
        )
    if family in ("ddpm_unet", "ddpm-unet"):
        # U-Net nível A + T=1000 por padrão (não pisa a família ddpm)
        kw = {k: v for k, v in kwargs.items() if k in ("timesteps", "base")}
        kw.setdefault("timesteps", 1000)
        kw.setdefault("base", 64)
        return CondDDPMUnet(num_breeds=num_breeds, image_size=image_size, **kw)
    if family in ("flow", "realnvp", "nf"):
        return CondRealNVP(
            num_breeds=num_breeds,
            image_size=image_size,
            n_layers=int(kwargs.get("n_layers", 6)),
        )
    if family in ("flow_ms", "flow-ms", "flow_ms_masks"):
        # flow_ms_masks: mesma arquitetura; run dir separado para ablação de máscaras
        kw = {
            k: v
            for k, v in kwargs.items()
            if k
            in (
                "embed_dim",
                "hidden",
                "n_scales",
                "couplings_per_scale",
                "n_fullres_couplings",
                "logit_alpha",
            )
        }
        kw.setdefault("embed_dim", 32)
        kw.setdefault("hidden", 96)
        kw.setdefault("n_scales", 3)
        kw.setdefault("couplings_per_scale", 4)
        kw.setdefault("n_fullres_couplings", 4)
        return CondRealNVPMS(num_breeds=num_breeds, image_size=image_size, **kw)
    raise ValueError(f"família desconhecida: {family}")


def _is_ddpm_family(family: str) -> bool:
    return family.lower() in ("ddpm", "ddpm_unet", "ddpm-unet")


def _is_flow_family(family: str) -> bool:
    return family.lower().replace("-", "_") in (
        "flow",
        "realnvp",
        "nf",
        "flow_ms",
        "flow_ms_masks",
    )


def default_family_extra(family: str) -> dict[str, Any]:
    """Extras de treino por família (piloto/main/04_train)."""
    fam = family.lower().replace("-", "_")
    if fam == "ddpm":
        return {"timesteps": 40}
    if fam == "ddpm_unet":
        return {"timesteps": 1000, "base": 64}
    if fam in ("flow", "realnvp", "nf"):
        return {"n_layers": 6}
    if fam in ("flow_ms", "flow_ms_masks"):
        return {
            "embed_dim": 32,
            "hidden": 96,
            "n_scales": 3,
            "couplings_per_scale": 4,
            "n_fullres_couplings": 4,
            "lr": 1e-3,
            "grad_clip": 5.0,
            # num_workers>0 no Mac+MPS costuma ser instavel; velocidade vem do modelo menor
            "num_workers": 0,
        }
    return {}


def dataset_run_metadata(dataset_dir: Path, image_size: int, seed: int) -> dict[str, Any]:
    cfg = load_dataset_config(dataset_dir)
    return {
        "dataset_id": resolve_dataset_id(dataset_dir),
        "dataset_dir": str(dataset_dir),
        "class_names": resolve_class_names(dataset_dir),
        "num_classes": len(resolve_class_names(dataset_dir)),
        "channels": int(cfg.get("channels", 3)),
        "resolution": image_size,
        "preprocess": {
            "pad_to": cfg.get("pad_to"),
            "channel_mode": cfg.get("channel_mode"),
            "norm": cfg.get("norm", [-1.0, 1.0]),
        },
        "seed": seed,
        "is_fashion": is_fashion_dataset(dataset_dir),
    }


def train_family(
    family: str,
    dataset_dir: Path,
    run_dir: Path,
    *,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 2e-4,
    seed: int = 0,
    device: str | None = None,
    resume: bool = True,
    image_size: int = 128,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    extra = extra or {}
    if "lr" in extra:
        lr = float(extra["lr"])
    set_seed(seed)
    device_t = resolve_device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(dataset_dir)
    ds_meta = dataset_run_metadata(dataset_dir, image_size=image_size, seed=seed)
    num_breeds = int(ds_meta["num_classes"])
    num_workers = int(extra.get("num_workers", 0))
    train_loader, val_loader = make_loaders(
        dataset_dir, batch_size, num_workers=num_workers, image_size=None
    )

    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    hist_path = run_dir / "history.csv"

    # Retoma de flow antigo: inferir n_layers do checkpoint se nao veio no extra
    if (
        resume
        and last_path.exists()
        and family.lower() in ("flow", "realnvp", "nf")
        and "n_layers" not in extra
    ):
        peek = load_checkpoint(last_path, map_location="cpu")
        extra = {**extra, "n_layers": _infer_flow_n_layers(peek.get("model") or {})}

    model = build_model(family, image_size=image_size, num_breeds=num_breeds, **extra).to(device_t)

    history = TrainingHistory()
    start_epoch = 0
    best_metric = float("inf")
    best_epoch: int | None = None
    best_adh_f1 = float("-inf")
    global_step = 0
    protocol_id = str(extra.get("protocol_id") or "")

    # Fréchet Fashion para TODAS as famílias (não pets)
    fashion_gen_eval: dict[str, Any] | None = None
    gen_eval_epochs: set[int] = set()
    if bool(ds_meta.get("is_fashion")):
        clf_path = Path(
            extra.get("fashion_classifier")
            or (assets_dir() / "weights" / "fashion_classifier_frozen.pt")
        )
        clf, _clf_meta = load_fashion_classifier(clf_path, map_location=device_t)
        clf.eval().to(device_t)
        extractor = FashionFeatureExtractor(clf)
        tqdm.write("[train] extraindo features reais Fashion (val) para Fréchet…")
        real_uint8 = _fashion_val_uint8(val_loader)
        real_features = extractor.extract_from_uint8(real_uint8, device_t)
        fashion_gen_eval = {
            "clf": clf,
            "extractor": extractor,
            "real_features": real_features,
            "class_names": list(ds_meta["class_names"]),
            "n_per_class": int(extra.get("val_gen_per_class", 4)),
        }
        gen_eval_epochs = parse_gen_eval_cfg(extra, epochs)

    if family in ("cgan", "gan"):
        opt_g = torch.optim.Adam(model.G.parameters(), lr=lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(model.D.parameters(), lr=lr, betas=(0.5, 0.999))
        bce = nn.BCEWithLogitsLoss()
        optimizers = {"g": opt_g, "d": opt_d}
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        optimizers = {"opt": opt}

    if resume and last_path.exists():
        ckpt = load_checkpoint(last_path, map_location=device_t)
        model.load_state_dict(ckpt["model"])
        for name, opt_ in optimizers.items():
            opt_.load_state_dict(ckpt["optimizers"][name])
        start_epoch = int(ckpt["epoch"])  # próxima época a executar (retoma repetindo incompleta)
        # convenção: gravamos epoch completa; ao retomar começamos em epoch
        # Se interromper no meio, repetimos a época gravada como incompleta:
        # gravamos no FINAL de cada época, assim start_epoch = epoch+1.
        # Se resume de last após época k completa, start = k+1.
        start_epoch = int(ckpt.get("next_epoch", ckpt["epoch"] + 1))
        global_step = int(ckpt.get("global_step", 0))
        best_metric = float(ckpt.get("best_metric", best_metric))
        if ckpt.get("best_epoch") is not None:
            best_epoch = int(ckpt["best_epoch"])
        if ckpt.get("best_adh_f1") is not None:
            best_adh_f1 = float(ckpt["best_adh_f1"])
        if "history" in ckpt:
            history.load_state_dict(ckpt["history"])
        elif hist_path.exists():
            history = TrainingHistory.load_csv(hist_path)

    t0 = time.time()
    stopped = False
    stopped_after_epoch: int | None = None
    tqdm.write(
        f"[train] family={family} device={device_t} epochs={start_epoch}..{epochs - 1} "
        f"batch_size={batch_size} lr={lr} run_dir={run_dir}"
    )
    for epoch in range(start_epoch, epochs):
        model.train()
        train_metrics: dict[str, float] = {}
        train_desc = f"{family} train {epoch + 1}/{epochs}"
        if family in ("cgan", "gan"):
            loss_g_sum = loss_d_sum = 0.0
            n = 0
            for batch in _progress(train_loader, desc=train_desc):
                x = batch["image"].to(device_t)
                b = batch["breed_idx"].to(device_t)
                bs = x.size(0)
                # D
                opt_d.zero_grad()
                real_logits = model.D(x, b)
                loss_real = bce(real_logits, torch.ones_like(real_logits))
                z = torch.randn(bs, model.z_dim, device=device_t)
                fake = model.G(z, b).detach()
                fake_logits = model.D(fake, b)
                loss_fake = bce(fake_logits, torch.zeros_like(fake_logits))
                loss_d = loss_real + loss_fake
                loss_d.backward()
                opt_d.step()
                # G
                opt_g.zero_grad()
                z = torch.randn(bs, model.z_dim, device=device_t)
                fake = model.G(z, b)
                loss_g = bce(model.D(fake, b), torch.ones_like(real_logits))
                loss_g.backward()
                opt_g.step()
                loss_g_sum += float(loss_g.item())
                loss_d_sum += float(loss_d.item())
                n += 1
                global_step += 1
            train_metrics = {"loss_g": loss_g_sum / max(n, 1), "loss_d": loss_d_sum / max(n, 1)}
        elif family == "ae":
            total = 0.0
            n = 0
            for batch in _progress(train_loader, desc=train_desc):
                x = batch["image"].to(device_t)
                b = batch["breed_idx"].to(device_t)
                opt.zero_grad()
                recon, _ = model(x, b)
                loss = nn.functional.mse_loss(recon, x)
                loss.backward()
                opt.step()
                total += float(loss.item())
                n += 1
                global_step += 1
            train_metrics = {"recon": total / max(n, 1)}
        elif family == "vae":
            tot = recon_s = kl_s = 0.0
            n = 0
            beta = float(extra.get("beta", 1.0))
            for batch in _progress(train_loader, desc=train_desc):
                x = batch["image"].to(device_t)
                b = batch["breed_idx"].to(device_t)
                opt.zero_grad()
                recon, mu, logvar = model(x, b)
                loss, rl, kl = vae_loss(recon, x, mu, logvar, beta=beta)
                loss.backward()
                opt.step()
                tot += float(loss.item())
                recon_s += float(rl.item())
                kl_s += float(kl.item())
                n += 1
                global_step += 1
            train_metrics = {
                "loss_total": tot / max(n, 1),
                "recon": recon_s / max(n, 1),
                "kl": kl_s / max(n, 1),
            }
        elif _is_ddpm_family(family):
            total = 0.0
            n = 0
            for batch in _progress(train_loader, desc=train_desc):
                x = batch["image"].to(device_t)
                b = batch["breed_idx"].to(device_t)
                opt.zero_grad()
                loss, _ = model.p_losses(x, b)
                loss.backward()
                opt.step()
                total += float(loss.item())
                n += 1
                global_step += 1
            train_metrics = {"noise_mse": total / max(n, 1)}
        elif _is_flow_family(family):
            total = 0.0
            n = 0
            grad_clip = extra.get("grad_clip")
            for batch in _progress(train_loader, desc=train_desc):
                x = batch["image"].to(device_t)
                b = batch["breed_idx"].to(device_t)
                opt.zero_grad(set_to_none=True)
                loss = model.nll(x, b)
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                opt.step()
                total += float(loss.item())
                n += 1
                global_step += 1
            train_metrics = {"nll": total / max(n, 1)}
        else:
            raise ValueError(family)

        # validação: perdas nativas + Fréchet Fashion em épocas candidatas
        model.eval()
        val_metrics: dict[str, float] = {}
        val_desc = f"{family} val {epoch + 1}/{epochs}"
        native_metric: float | None = None
        with torch.no_grad():
            if family == "ae":
                total = n = 0
                for batch in _progress(val_loader, desc=val_desc, leave=False):
                    x = batch["image"].to(device_t)
                    b = batch["breed_idx"].to(device_t)
                    recon, _ = model(x, b)
                    total += float(nn.functional.mse_loss(recon, x).item())
                    n += 1
                val_metrics = {"val_recon": total / max(n, 1)}
                native_metric = val_metrics["val_recon"]
            elif family == "vae":
                tot = recon_s = kl_s = 0.0
                n = 0
                beta = float(extra.get("beta", 1.0))
                for batch in _progress(val_loader, desc=val_desc, leave=False):
                    x = batch["image"].to(device_t)
                    b = batch["breed_idx"].to(device_t)
                    recon, mu, logvar = model(x, b)
                    loss, rl, kl = vae_loss(recon, x, mu, logvar, beta=beta)
                    tot += float(loss.item())
                    recon_s += float(rl.item())
                    kl_s += float(kl.item())
                    n += 1
                val_metrics = {
                    "val_loss_total": tot / max(n, 1),
                    "val_recon": recon_s / max(n, 1),
                    "val_kl": kl_s / max(n, 1),
                }
                native_metric = val_metrics["val_loss_total"]
            elif _is_ddpm_family(family):
                total = n = 0
                g = torch.Generator(device="cpu")
                g.manual_seed(1234)
                for batch in _progress(val_loader, desc=val_desc, leave=False):
                    x = batch["image"].to(device_t)
                    b = batch["breed_idx"].to(device_t)
                    bs = x.size(0)
                    t = torch.randint(
                        0, model.timesteps, (bs,), generator=g, device="cpu"
                    ).to(device_t)
                    noise = torch.randn(x.shape, generator=g).to(device_t)
                    xt = model.q_sample(x, t, noise)
                    pred = model.unet(xt, t, b)
                    total += float(nn.functional.mse_loss(pred, noise).item())
                    n += 1
                val_metrics = {"val_noise_mse": total / max(n, 1)}
                native_metric = val_metrics["val_noise_mse"]
            elif _is_flow_family(family):
                total = n = 0
                for batch in _progress(val_loader, desc=val_desc, leave=False):
                    x = batch["image"].to(device_t)
                    b = batch["breed_idx"].to(device_t)
                    total += float(model.nll(x, b).item())
                    n += 1
                val_metrics = {"val_nll": total / max(n, 1)}
                native_metric = val_metrics["val_nll"]
            else:  # gan — perda nativa só fora de Fashion ou como log
                val_metrics = {"val_loss_g": train_metrics.get("loss_g", 0.0)}
                native_metric = val_metrics["val_loss_g"]

        do_gen_eval = fashion_gen_eval is not None and epoch in gen_eval_epochs
        gen_score: float | None = None
        gen_f1 = float("-inf")
        if do_gen_eval:
            assert fashion_gen_eval is not None
            tqdm.write(f"[epoch {epoch + 1}/{epochs}] gen_eval Fréchet Fashion…")
            # AE: prior empírico com encoder desta época ANTES de gerar
            if family == "ae":
                model.fit_empirical_prior(train_loader, device_t)
            gen_m = _fashion_generative_val_metrics(
                model,
                extractor=fashion_gen_eval["extractor"],
                clf=fashion_gen_eval["clf"],
                real_features=fashion_gen_eval["real_features"],
                class_names=fashion_gen_eval["class_names"],
                n_per_class=fashion_gen_eval["n_per_class"],
                seed=seed,
                device=device_t,
            )
            val_metrics.update(gen_m)
            gen_score = float(gen_m["val_frechet_fashion_clf"])
            gen_f1 = float(gen_m["val_adh_f1"])

        # Critério de best: Fréchet Fashion se houver eval; senão, métrica nativa (pets / épocas sem gen)
        use_frechet_select = fashion_gen_eval is not None
        improved = False
        if use_frechet_select:
            if do_gen_eval and gen_score is not None and math.isfinite(gen_score):
                improved = is_better_frechet(
                    gen_score,
                    gen_f1,
                    epoch,
                    best_frechet=best_metric,
                    best_f1=best_adh_f1,
                    best_epoch=best_epoch if best_epoch is not None else 10**9,
                )
                if improved:
                    best_metric = gen_score
                    best_adh_f1 = gen_f1
                    best_epoch = epoch
        else:
            assert native_metric is not None
            if native_metric < best_metric:
                best_metric = native_metric
                best_epoch = epoch
                improved = True

        row = {**{f"train_{k}": v for k, v in train_metrics.items()}, **val_metrics}
        history.log(epoch, row)
        history.save_csv(hist_path)
        history.save_jsonl(run_dir / "history.jsonl")
        metrics_txt = " ".join(f"{k}={v:.6g}" for k, v in row.items())
        best_txt = f"{best_metric:.6g}" if math.isfinite(best_metric) else "inf"
        tqdm.write(f"[epoch {epoch + 1}/{epochs}] {metrics_txt} best={best_txt}")

        state = {
            "model": model.state_dict(),
            "optimizers": {k: v.state_dict() for k, v in optimizers.items()},
            "epoch": epoch,
            "next_epoch": epoch + 1,
            "global_step": global_step,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "best_adh_f1": best_adh_f1 if math.isfinite(best_adh_f1) else None,
            "protocol_id": protocol_id,
            "history": history.state_dict(),
            "family": family,
            "seed": seed,
            "config": {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "image_size": image_size,
                "num_breeds": num_breeds,
                "extra": extra,
                **ds_meta,
            },
        }
        # last.pt: pesos desta época + metadados do best (sem copiar pesos do best)
        save_checkpoint(last_path, state)
        if improved:
            save_checkpoint(best_path, state)

        # Parada controlada: só após checkpoint da época (retomável)
        if stop_requested():
            stopped = True
            stopped_after_epoch = int(epoch)
            write_pipeline_state(
                run_dir,
                stage="train_family",
                family=family,
                status="stopped",
                stopped_after_epoch=stopped_after_epoch,
                next_epoch=epoch + 1,
                target_epochs=epochs,
            )
            break

    # prior empírico AE por checkpoint (não misturar best/last)
    if family == "ae":
        for path in (best_path, last_path):
            if not path.exists():
                continue
            fit_and_write_ae_prior(model, path, train_loader, device_t)
            if stopped:
                ckpt = load_checkpoint(path, map_location=device_t)
                ckpt["stopped"] = True
                ckpt["stopped_after_epoch"] = stopped_after_epoch
                save_checkpoint(path, ckpt)

    elapsed = time.time() - t0
    summary = {
        "family": family,
        "epochs": epochs,
        "seed": seed,
        "best_metric": best_metric if math.isfinite(best_metric) else None,
        "best_epoch": best_epoch,
        "best_adh_f1": best_adh_f1 if math.isfinite(best_adh_f1) else None,
        "protocol_id": protocol_id or None,
        "global_step": global_step,
        "seconds": elapsed,
        "device": str(device_t),
        "run_dir": str(run_dir),
        "stopped": stopped,
        "stopped_after_epoch": stopped_after_epoch,
        **ds_meta,
    }
    (run_dir / "summary.json").write_text(
        __import__("json").dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_generator_for_eval(family: str, ckpt_path: Path, device: torch.device | None = None, image_size: int = 128):
    device = resolve_device(device)
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    extra = {}
    num_breeds = 10
    cfg = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else {}
    if isinstance(cfg, dict):
        extra = dict(cfg.get("extra") or {})
        image_size = int(cfg.get("image_size", image_size))
        num_breeds = int(cfg.get("num_breeds") or cfg.get("num_classes") or 10)
    fam = family.lower()
    # Checkpoints antigos de flow podem nao gravar n_layers no extra
    if fam in ("flow", "realnvp", "nf") and "n_layers" not in extra:
        extra["n_layers"] = _infer_flow_n_layers(ckpt.get("model") or {})
    model = build_model(family, image_size=image_size, num_breeds=num_breeds, **extra)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model
