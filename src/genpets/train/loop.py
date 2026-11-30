"""Bucles de entrenamiento por familia con retomada por epoca."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from genpets.common.device import resolve_device
from genpets.data.dataset import SegmentedPetDataset
from genpets.models.ae import ConditionalAE
from genpets.models.cgan import ConditionalCGAN
from genpets.models.ddpm import CondDDPM
from genpets.models.flow import CondRealNVP
from genpets.models.vae import CondVAE, vae_loss
from genpets.train.checkpoint import load_checkpoint, save_checkpoint
from genpets.train.history import TrainingHistory
from genpets.train.seeds import set_seed


def make_loaders(dataset_dir: Path, batch_size: int, num_workers: int = 0):
    train_ds = SegmentedPetDataset(dataset_dir, "train", eligible_only=True)
    val_ds = SegmentedPetDataset(dataset_dir, "val", eligible_only=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def build_model(family: str, image_size: int = 128, **kwargs):
    family = family.lower()
    if family in ("cgan", "gan"):
        return ConditionalCGAN(image_size=image_size, **{k: v for k, v in kwargs.items() if k in ("z_dim",)})
    if family == "ae":
        return ConditionalAE(image_size=image_size, **{k: v for k, v in kwargs.items() if k in ("latent_dim",)})
    if family == "vae":
        return CondVAE(image_size=image_size, **{k: v for k, v in kwargs.items() if k in ("latent_dim",)})
    if family == "ddpm":
        return CondDDPM(
            image_size=image_size,
            timesteps=int(kwargs.get("timesteps", 100)),
        )
    if family in ("flow", "realnvp", "nf"):
        return CondRealNVP(image_size=image_size, n_layers=int(kwargs.get("n_layers", 4)))
    raise ValueError(f"familia desconocida: {family}")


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
    set_seed(seed)
    device_t = resolve_device(device)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = make_loaders(dataset_dir, batch_size)
    model = build_model(family, image_size=image_size, **extra).to(device_t)

    history = TrainingHistory()
    start_epoch = 0
    best_metric = float("inf")
    global_step = 0

    if family in ("cgan", "gan"):
        opt_g = torch.optim.Adam(model.G.parameters(), lr=lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(model.D.parameters(), lr=lr, betas=(0.5, 0.999))
        bce = nn.BCEWithLogitsLoss()
        optimizers = {"g": opt_g, "d": opt_d}
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        optimizers = {"opt": opt}

    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    hist_path = run_dir / "history.csv"

    if resume and last_path.exists():
        ckpt = load_checkpoint(last_path, map_location=device_t)
        model.load_state_dict(ckpt["model"])
        for name, opt_ in optimizers.items():
            opt_.load_state_dict(ckpt["optimizers"][name])
        start_epoch = int(ckpt["epoch"])  # proxima epoca a ejecutar (retoma repitiendo incompleta)
        # convencion: guardamos epoch completada; al retomar empezamos en epoch
        # Si se interrumpe a mitad, repetimos la epoca guardada como incompleta:
        # guardamos al FINAL de cada epoca, asi start_epoch = epoch+1.
        # Si resume de last tras epoca k completada, start = k+1.
        start_epoch = int(ckpt.get("next_epoch", ckpt["epoch"] + 1))
        global_step = int(ckpt.get("global_step", 0))
        best_metric = float(ckpt.get("best_metric", best_metric))
        if "history" in ckpt:
            history.load_state_dict(ckpt["history"])
        elif hist_path.exists():
            history = TrainingHistory.load_csv(hist_path)

    t0 = time.time()
    for epoch in range(start_epoch, epochs):
        model.train()
        train_metrics: dict[str, float] = {}
        if family in ("cgan", "gan"):
            loss_g_sum = loss_d_sum = 0.0
            n = 0
            for batch in train_loader:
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
            for batch in train_loader:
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
            for batch in train_loader:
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
        elif family == "ddpm":
            total = 0.0
            n = 0
            for batch in train_loader:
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
        elif family in ("flow", "realnvp", "nf"):
            total = 0.0
            n = 0
            for batch in train_loader:
                x = batch["image"].to(device_t)
                b = batch["breed_idx"].to(device_t)
                opt.zero_grad()
                loss = model.nll(x, b)
                loss.backward()
                opt.step()
                total += float(loss.item())
                n += 1
                global_step += 1
            train_metrics = {"nll": total / max(n, 1)}
        else:
            raise ValueError(family)

        # validacion
        model.eval()
        val_metrics: dict[str, float] = {}
        with torch.no_grad():
            if family == "ae":
                total = n = 0
                for batch in val_loader:
                    x = batch["image"].to(device_t)
                    b = batch["breed_idx"].to(device_t)
                    recon, _ = model(x, b)
                    total += float(nn.functional.mse_loss(recon, x).item())
                    n += 1
                val_metrics = {"val_recon": total / max(n, 1)}
                metric = val_metrics["val_recon"]
            elif family == "vae":
                tot = recon_s = kl_s = 0.0
                n = 0
                beta = float(extra.get("beta", 1.0))
                for batch in val_loader:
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
                metric = val_metrics["val_loss_total"]
            elif family == "ddpm":
                # protocolo fijo de timesteps/ruido en validacion
                total = n = 0
                g = torch.Generator(device="cpu")
                g.manual_seed(1234 + epoch)
                for batch in val_loader:
                    x = batch["image"].to(device_t)
                    b = batch["breed_idx"].to(device_t)
                    bs = x.size(0)
                    t = torch.arange(bs, device=device_t) % model.timesteps
                    noise = torch.randn(x.shape, generator=g).to(device_t)
                    xt = model.q_sample(x, t, noise)
                    pred = model.unet(xt, t, b)
                    total += float(nn.functional.mse_loss(pred, noise).item())
                    n += 1
                val_metrics = {"val_noise_mse": total / max(n, 1)}
                metric = val_metrics["val_noise_mse"]
            elif family in ("flow", "realnvp", "nf"):
                total = n = 0
                for batch in val_loader:
                    x = batch["image"].to(device_t)
                    b = batch["breed_idx"].to(device_t)
                    total += float(model.nll(x, b).item())
                    n += 1
                val_metrics = {"val_nll": total / max(n, 1)}
                metric = val_metrics["val_nll"]
            else:  # gan: proxy = - (no usamos FID aqui por coste); usamos loss_g
                val_metrics = {"val_loss_g": train_metrics.get("loss_g", 0.0)}
                metric = val_metrics["val_loss_g"]

        history.log(epoch, {**{f"train_{k}": v for k, v in train_metrics.items()}, **val_metrics})
        history.save_csv(hist_path)
        history.save_jsonl(run_dir / "history.jsonl")

        state = {
            "model": model.state_dict(),
            "optimizers": {k: v.state_dict() for k, v in optimizers.items()},
            "epoch": epoch,
            "next_epoch": epoch + 1,
            "global_step": global_step,
            "best_metric": best_metric,
            "history": history.state_dict(),
            "family": family,
            "seed": seed,
            "config": {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "image_size": image_size,
                "extra": extra,
            },
        }
        save_checkpoint(last_path, state)
        if metric < best_metric:
            best_metric = metric
            state["best_metric"] = best_metric
            save_checkpoint(best_path, state)

    # prior empirico AE
    if family == "ae":
        model.fit_empirical_prior(train_loader, device_t)
        ckpt = load_checkpoint(best_path if best_path.exists() else last_path, map_location=device_t)
        ckpt["model"] = model.state_dict()
        ckpt["prior_fitted"] = True
        save_checkpoint(best_path, ckpt)
        save_checkpoint(last_path, ckpt)

    elapsed = time.time() - t0
    summary = {
        "family": family,
        "epochs": epochs,
        "seed": seed,
        "best_metric": best_metric,
        "global_step": global_step,
        "seconds": elapsed,
        "device": str(device_t),
        "run_dir": str(run_dir),
    }
    (run_dir / "summary.json").write_text(
        __import__("json").dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_generator_for_eval(family: str, ckpt_path: Path, device: torch.device | None = None, image_size: int = 128):
    device = resolve_device(device)
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    extra = {}
    cfg = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else {}
    if isinstance(cfg, dict):
        extra = dict(cfg.get("extra") or {})
        image_size = int(cfg.get("image_size", image_size))
    model = build_model(family, image_size=image_size, **extra)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model
