"""Helpers do protocolo Fashion (famílias, N_f, agenda de eval Fréchet)."""

from __future__ import annotations

from typing import Any

FASHION_DEFAULT_FAMILIES = ["ae", "vae", "cgan", "ddpm_unet", "flow_ms"]
FASHION_LEGACY_REPLACEMENTS = {
    "ddpm": "ddpm_unet",
    "flow": "flow_ms",
    "realnvp": "flow_ms",
    "nf": "flow_ms",
}


def parse_family_epochs(spec: str | None, families: list[str], default_epochs: int) -> dict[str, int]:
    """Parseia 'ae=50,cgan=40' e preenche o restante com default_epochs."""
    out = {f: int(default_epochs) for f in families}
    if not spec or not str(spec).strip():
        return out
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"family-epochs inválido (esperado fam=N): {part!r}")
        fam, raw = part.split("=", 1)
        fam = fam.strip().lower()
        n = int(raw.strip())
        if n < 1:
            raise ValueError(f"epochs deve ser >= 1; got {n} para {fam}")
        out[fam] = n
    return out


def resolve_fashion_families(families: list[str], *, fashion: bool) -> list[str]:
    """Rejeita ddpm/flow simples em Fashion; pets sem mudança."""
    if not fashion:
        return families
    resolved: list[str] = []
    for fam in families:
        key = fam.strip().lower()
        if key in FASHION_LEGACY_REPLACEMENTS:
            alt = FASHION_LEGACY_REPLACEMENTS[key]
            raise ValueError(
                f"família Fashion '{fam}' retirada; use '{alt}' no lugar"
            )
        resolved.append(fam.strip())
    return resolved


def gen_eval_candidate_epochs(
    n_epochs: int,
    *,
    every: int | None = None,
    epochs: list[int] | None = None,
) -> set[int]:
    """Épocas 0..n_epochs-1 candidatas a Fréchet. Sempre inclui a última."""
    if n_epochs < 1:
        return set()
    last = n_epochs - 1
    cands: set[int] = {last}
    if epochs is not None:
        for e in epochs:
            ei = int(e)
            if 0 <= ei <= last:
                cands.add(ei)
    if every is not None:
        k = max(1, int(every))
        for e in range(0, n_epochs, k):
            cands.add(e)
    if every is None and epochs is None:
        # default piloto: cada época
        cands = set(range(n_epochs))
    return cands


def parse_gen_eval_cfg(extra: dict[str, Any], n_epochs: int) -> set[int]:
    """Lê extra['gen_eval'] = {every: k} | {epochs: [...]}."""
    cfg = extra.get("gen_eval")
    if cfg is None:
        return gen_eval_candidate_epochs(n_epochs, every=1)
    if not isinstance(cfg, dict):
        raise ValueError("gen_eval deve ser um dict")
    every = cfg.get("every")
    epochs = cfg.get("epochs")
    if every is not None and epochs is not None:
        # união de ambos + última
        return gen_eval_candidate_epochs(n_epochs, every=int(every), epochs=list(epochs))
    if epochs is not None:
        return gen_eval_candidate_epochs(n_epochs, epochs=list(epochs))
    if every is not None:
        return gen_eval_candidate_epochs(n_epochs, every=int(every))
    return gen_eval_candidate_epochs(n_epochs, every=1)


def is_better_frechet(
    frechet: float,
    adh_f1: float,
    epoch: int,
    *,
    best_frechet: float,
    best_f1: float,
    best_epoch: int,
) -> bool:
    """True se (frechet, f1, epoch) melhora o best atual (min Fréchet)."""
    import math

    if not math.isfinite(frechet):
        return False
    if frechet < best_frechet:
        return True
    if frechet > best_frechet:
        return False
    # empate Fréchet
    if adh_f1 > best_f1:
        return True
    if adh_f1 < best_f1:
        return False
    return epoch < best_epoch
