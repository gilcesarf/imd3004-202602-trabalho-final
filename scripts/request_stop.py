#!/usr/bin/env python3
"""Pede parada controlada do treino (cria sentinela STOP; nao mata processos)."""

from __future__ import annotations

import argparse

from genpets.train.stopctl import clear_stop, default_stop_path, request_stop, stop_requested


def main() -> None:
    p = argparse.ArgumentParser(description="Cria ou remove a sentinela STOP do GenPets")
    p.add_argument("--path", default=None, help="Caminho do STOP (default: GENPETS_STOP_FILE ou runs/STOP)")
    p.add_argument("--clear", action="store_true", help="Remove a sentinela")
    p.add_argument("--reason", default="manual")
    args = p.parse_args()

    if args.clear:
        existed = clear_stop(args.path)
        print(f"clear={'ok' if existed else 'absent'} path={default_stop_path() if args.path is None else args.path}")
        return

    path = request_stop(args.path, reason=args.reason)
    print(f"STOP solicitado: {path} (ativo={stop_requested(path)})")
    print("O treino em curso so obedece apos carregar o codigo novo; na retoma, use --clear-stop ou limpe a sentinela.")


if __name__ == "__main__":
    main()
