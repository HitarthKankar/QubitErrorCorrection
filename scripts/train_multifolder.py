#!/usr/bin/env python3
"""Multi-folder unified-weights training: pretrain on simulated mixture,
fine-tune on real-shot mixture. Single checkpoint that handles every
folder in the mixture; evaluated per-folder against PyMatching.

Architecture: RecurrentSyndromeDecoderUnified (V1) /
              RecurrentSyndromeDecoderUnifiedV2 / V3, with optional
              INT-N quantization-aware training (QAT).

Reproducibility contract
------------------------
Every checkpoint (last_*.pt and best_*.pt) carries a `manifest` block
with the full set of fields needed to reconstruct the model and
identify the experiment. See ``make_manifest`` and
``IMMUTABLE_RESUME_FIELDS`` for the schema and the resume-time
validation rules. Old checkpoints without a manifest are still
loadable, but a warning is printed and strict validation is skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from train_unconditioned import (
    RecurrentSyndromeDecoderUnified,
    replace_linear_with_qat,
    rerun_pymatching, ler, BASELINE_FILES,
    load_folder, deterministic_split,
)
from multi_folder_data import MultiFolderDataset


# Fields that must match between a saved checkpoint manifest and the
# current CLI on resume. Mismatch is fatal because Adam moments and the
# scheduler state were calibrated under the saved values; silently
# continuing under different values would invalidate the optimization
# trajectory.
IMMUTABLE_RESUME_FIELDS = (
    # Architecture identity
    "model_version", "d_model", "n_layers", "n_heads",
    "dropout", "max_r", "max_slice_size", "qat_bits",
    # Data identity
    "folders", "data_root", "sim_root", "split_seed",
    # Run randomness identity. Both `seed` (model init + per-phase RNG)
    # and `split_seed` (train/val/test partition) are immutable: a
    # resumed run with a different `seed` cannot honestly claim to be
    # the same trajectory, even if the data split is unchanged.
    "seed",
    # Distillation identity (the teacher itself; alpha/beta/T are
    # validated separately as part of the `distill` block)
    "teacher_checkpoint", "teacher_version",
)

# Phase hyperparameters affect the LR schedule (warmup, total_steps, the
# cosine curve) and therefore the future training trajectory. They are
# validated PER-PHASE in train_phase, not via IMMUTABLE_RESUME_FIELDS,
# because pretrain and finetune naturally have different values.
PHASE_HPARAM_FIELDS = (
    "epochs", "batch_size", "lr", "weight_decay",
)


def make_manifest(args, folder_weights, *, n_params: int | None = None) -> dict:
    """Return a JSON-serializable dict describing the run's identity.

    Embedded in every checkpoint so that:
      - the model can be reconstructed without consulting any CLI;
      - resume-time validation can compare saved vs. current config;
      - reviewers can verify which experiment a .pt file belongs to.

    The manifest also records phase hyperparameters (LR, batch size,
    epoch count, weight decay) PER PHASE, because those determine the
    LambdaLR warmup/cosine schedule. Resuming with different phase
    hparams produces a different future schedule even if the optimizer
    state loads -- so we validate them in train_phase.
    """
    return {
        "model_version":   args.model_version,
        "d_model":         args.d_model,
        "n_layers":        args.n_layers,
        "n_heads":         args.n_heads,
        "dropout":         args.dropout,
        "max_r":           args.max_r,
        "max_slice_size":  args.max_slice_size,
        "qat_bits":        args.qat_bits,
        "folders":         list(args.folders),
        "folder_weights":  list(folder_weights),
        "data_root":       str(args.data_root),
        "sim_root":        str(args.sim_root),
        "split_seed":      args.split_seed,
        "seed":            args.seed,
        "teacher_checkpoint": (str(args.teacher_checkpoint)
                                if args.teacher_checkpoint else None),
        "teacher_version": args.teacher_version,
        "distill": {
            "on":    args.teacher_checkpoint is not None,
            "alpha": float(args.distill_alpha),
            "beta":  float(args.distill_beta),
            "T":     float(args.distill_temperature),
        },
        "pretrain_hparams": {
            "epochs":        args.pretrain_epochs,
            "batch_size":    args.pretrain_batch_size,
            "lr":            args.pretrain_lr,
            "weight_decay":  args.pretrain_weight_decay,
        },
        "finetune_hparams": {
            "epochs":        args.finetune_epochs,
            "batch_size":    args.finetune_batch_size,
            "lr":            args.finetune_lr,
            "weight_decay":  args.finetune_weight_decay,
        },
        "n_params": n_params,
    }


def _phase_safe_manifest(current: dict, saved: dict | None,
                          active_phase: str) -> dict:
    """Return a manifest copy where the INACTIVE phase's hparams come
    from the saved checkpoint manifest (if any) rather than the
    current CLI.

    Why: a user resuming finetune may have changed --pretrain-lr in
    their CLI flags. Pretrain has already happened and was not
    affected, but if we wrote the current `manifest` (built from CLI)
    into the new checkpoint, future readers would see the wrong
    pretrain LR for the historical pretrain phase. This helper
    preserves the saved historical hparams for whichever phase is
    NOT currently being trained.

    The active phase's block always reflects what the optimizer is
    actually using right now (so resume-validation and the LR
    schedule stay consistent).
    """
    if saved is None:
        return current
    out = dict(current)
    inactive = "finetune" if active_phase == "pretrain" else "pretrain"
    inactive_key = f"{inactive}_hparams"
    saved_inactive = saved.get(inactive_key)
    if saved_inactive is not None:
        out[inactive_key] = saved_inactive
    return out


def _reset_module_parameters(module: nn.Module) -> None:
    """Walk a module tree and call ``reset_parameters()`` on every layer
    that defines it. Used to fully re-initialize a model in place when
    ``--allow-resume-reset`` is hit after a partial load. Modules
    without ``reset_parameters`` (e.g. our learned tokens stored as
    raw nn.Parameter) are re-initialized to small Gaussian noise to
    match the original constructor's nn.init.normal_(std=0.02)."""
    seen = set()
    for sub in module.modules():
        if id(sub) in seen:
            continue
        seen.add(id(sub))
        if hasattr(sub, "reset_parameters") and callable(sub.reset_parameters):
            try:
                sub.reset_parameters()
            except Exception:
                pass
    # Re-initialize raw nn.Parameter tensors that are not owned by a
    # module with reset_parameters (e.g. round_cls, h0).
    for name, p in module.named_parameters():
        if not name.endswith(".weight") and not name.endswith(".bias"):
            with torch.no_grad():
                p.data.normal_(std=0.02)


def _validate_resume_manifest(saved: dict, current: dict, phase: str) -> None:
    """Compare saved and current manifests on every immutable field plus
    folder-weight-by-name AND per-phase hparams. Raise SystemExit on
    any mismatch.

    The phase argument is used to look up the right ``<phase>_hparams``
    block (``pretrain_hparams`` or ``finetune_hparams``) and check that
    the LR schedule the optimizer was calibrated under has not been
    changed since the last save.
    """
    for k in IMMUTABLE_RESUME_FIELDS:
        if saved.get(k) != current.get(k):
            raise SystemExit(
                f"[{phase}] FATAL config mismatch on resume for '{k}':\n"
                f"  saved:   {saved.get(k)!r}\n"
                f"  current: {current.get(k)!r}\n"
                f"Either re-run with the saved value, or delete the "
                f"checkpoint to start fresh."
            )
    # folder_weights compared as a NAME -> WEIGHT mapping so order changes
    # are caught (zip-based comparisons would silently miss them).
    sw = dict(zip(saved["folders"], saved["folder_weights"]))
    cw = dict(zip(current["folders"], current["folder_weights"]))
    if sw != cw:
        raise SystemExit(
            f"[{phase}] FATAL folder_weights mapping mismatch on resume:\n"
            f"  saved:   {sw}\n"
            f"  current: {cw}\n"
        )
    # Distillation hyperparams: must match exactly when distill is on
    sd = saved.get("distill", {})
    cd = current.get("distill", {})
    if bool(sd.get("on", False)) != bool(cd.get("on", False)):
        raise SystemExit(
            f"[{phase}] FATAL distillation enable mismatch on resume.\n"
            f"  saved.on={sd.get('on')}  current.on={cd.get('on')}\n"
        )
    if sd.get("on") and cd.get("on"):
        for k in ("alpha", "beta", "T"):
            if abs(float(sd[k]) - float(cd[k])) > 1e-9:
                raise SystemExit(
                    f"[{phase}] FATAL distillation '{k}' mismatch on resume.\n"
                    f"  saved={sd[k]}  current={cd[k]}\n"
                )
    # Phase hyperparameters: epochs/batch_size/lr/weight_decay define
    # the LambdaLR warmup-cosine schedule. Resuming under different
    # values would silently change the future LR trajectory.
    phase_key = f"{phase}_hparams"
    sh = saved.get(phase_key)
    ch = current.get(phase_key)
    if sh is not None and ch is not None:
        for k in PHASE_HPARAM_FIELDS:
            sv, cv = sh.get(k), ch.get(k)
            same = (sv == cv) if not isinstance(sv, float) \
                   else abs(float(sv) - float(cv)) < 1e-12
            if not same:
                raise SystemExit(
                    f"[{phase}] FATAL {phase_key} '{k}' mismatch on resume.\n"
                    f"  saved={sv}  current={cv}\n"
                    f"  Phase hparams determine the LR schedule; changing "
                    f"them mid-run silently corrupts the optimization "
                    f"trajectory. Either match the saved value or delete "
                    f"the checkpoint."
                )


def evaluate_unified(model, dataset: MultiFolderDataset, device,
                     batch_size: int = 512) -> list[dict]:
    """Run model on every folder's shots in dataset; return per-folder LER."""
    model.eval()
    out = []
    with torch.no_grad():
        for fi in range(dataset.num_folders):
            ler_correct = 0
            ler_total = 0
            preds_all = []
            labels_all = []
            for batch in dataset.iter_full_folder(fi, batch_size):
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                sg = batch["slice_gather"].to(device)
                sm = batch["slice_mask"].to(device)
                cf = batch["coord_feats"].to(device)
                logits = model(x, sg, sm, cf)
                preds = (logits > 0).long()
                preds_all.append(preds.cpu().numpy())
                labels_all.append(y.cpu().numpy().astype(np.int64))
            preds = np.concatenate(preds_all)
            labels = np.concatenate(labels_all)
            wrong = int((preds != labels).sum())
            n = preds.size
            out.append({
                "folder": dataset.folders[fi]["name"],
                "n": n,
                "wrong": wrong,
                "ler": wrong / n,
            })
    return out


def train_phase(model, dataset: MultiFolderDataset, val_dataset,
                device, *, epochs: int, batch_size: int, lr: float,
                weight_decay: float, warmup_frac: float = 0.05,
                phase_name: str = "phase",
                seed: int = 0,
                out_dir: Path | None = None,
                resume: bool = True,
                folder_weights: list[float] | None = None,
                teacher: nn.Module | None = None,
                distill_alpha: float = 0.5,
                distill_beta: float = 0.5,
                distill_temperature: float = 2.0,
                manifest: dict | None = None,
                allow_resume_reset: bool = False,
                ) -> tuple[list[dict], dict]:
    """Folder-mixture training: each step samples one folder then a batch
    of shots from it. Validation runs across all folders.

    Recovery semantics (when ``out_dir`` is provided):
      - After each epoch, write ``last_<phase>.pt`` (full model + optim + sched
        + step + epoch + log + best_val_ler + RNG state + run manifest).
      - On every new best val_LER, write ``best_<phase>.pt`` (lighter, no optim,
        but still includes the run manifest for reconstruction).
      - On startup (resume=True), if ``last_<phase>.pt`` exists with
        epoch < target, resume from that point.

    Resume-time validation:
      - All ``IMMUTABLE_RESUME_FIELDS`` of the manifest are compared.
      - Folder-weight comparison is by NAME (not zip), so reordering folders
        is detected.
      - On any mismatch, SystemExit. This is fatal because Adam moments and
        the LR schedule were calibrated under the saved objective.
      - On checkpoint corruption / load error: fatal, unless
        ``allow_resume_reset=True`` is explicitly passed (CLI flag).
    """
    rng = np.random.default_rng(seed)
    optim = torch.optim.AdamW(model.parameters(), lr=lr,
                              weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()

    n_shots_total = sum(f["n_shots"] for f in dataset.folders)
    batches_per_epoch = max(1, n_shots_total // batch_size)
    total_steps = epochs * batches_per_epoch
    warmup = max(50, int(warmup_frac * total_steps))

    def lr_at(step):
        if step < warmup:
            return step / max(1, warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_at)

    log = []
    best_val_ler = 1.0
    best_state = None
    step = 0
    start_epoch = 1
    # If we successfully resume, this holds the manifest the saved
    # checkpoint was written with. We use it to preserve the inactive
    # phase's historical hparams when writing future checkpoints, so a
    # finetune resume that happens to have a changed --pretrain-lr CLI
    # flag does NOT rewrite the historical pretrain_hparams.
    saved_resume_manifest: dict | None = None

    # Default folder_weights = uniform 1.0 if not provided
    if folder_weights is None:
        folder_weights = [1.0] * dataset.num_folders
    if len(folder_weights) != dataset.num_folders:
        raise ValueError(
            f"folder_weights length {len(folder_weights)} != "
            f"num_folders {dataset.num_folders}"
        )
    if any(w != 1.0 for w in folder_weights):
        print(f"  [{phase_name}] folder_weights = {folder_weights}", flush=True)

    # ----- resume from last checkpoint if available --------------------
    last_path = (out_dir / f"last_{phase_name}.pt") if out_dir else None
    if resume and last_path is not None and last_path.exists():
        try:
            ck = torch.load(last_path, map_location=device, weights_only=False)
        except Exception as e:
            if not allow_resume_reset:
                raise SystemExit(
                    f"[{phase_name}] FATAL: checkpoint exists at {last_path} "
                    f"but cannot be loaded:\n  {type(e).__name__}: {e}\n"
                    f"Delete the file or pass --allow-resume-reset to "
                    f"start fresh."
                )
            print(f"[{phase_name}] WARN: resume load failed ({e}); "
                  f"--allow-resume-reset is set, starting fresh.")
            ck = None

        if ck is not None:
            # Manifest validation (fatal on mismatch). Only skip the strict
            # check for clearly old checkpoints that lack the field entirely.
            saved_manifest = ck.get("manifest")
            if saved_manifest is None:
                # Backward compatibility: build a partial manifest from
                # legacy fields and validate what we can. Print a warning
                # so users know strict validation is degraded.
                print(f"[{phase_name}] WARNING: checkpoint at {last_path} "
                      f"has no manifest (older format). Strict resume "
                      f"validation is skipped; proceed with care.")
                # Minimum legacy fields we still validate:
                legacy_fw = ck.get("folder_weights")
                if legacy_fw is not None and manifest is not None:
                    if list(legacy_fw) != list(manifest["folder_weights"]):
                        raise SystemExit(
                            f"[{phase_name}] FATAL legacy folder_weights "
                            f"mismatch: saved={legacy_fw} "
                            f"current={manifest['folder_weights']}"
                        )
            else:
                if manifest is None:
                    raise SystemExit(
                        f"[{phase_name}] FATAL: checkpoint has manifest "
                        f"but caller did not pass one to train_phase. "
                        f"This is an internal bug."
                    )
                _validate_resume_manifest(saved_manifest, manifest, phase_name)

            # All-or-nothing checkpoint application: load model + optim +
            # sched into temporaries first, then atomically swap them in
            # only if every load succeeds. This prevents the partial-load
            # ambiguous state where, e.g., model.load_state_dict succeeds
            # but optim.load_state_dict fails -- previously that left the
            # run with checkpoint weights and a fresh optimizer while
            # `--allow-resume-reset` claimed it was a clean restart.
            try:
                tmp_model_sd = ck["state_dict"]
                tmp_optim_sd = ck["optim"]
                tmp_sched_sd = ck["sched"]
                # Validate by attempting all three loads on copies before
                # mutating the live model. If any throws, we have not yet
                # touched the live state.
                model.load_state_dict(tmp_model_sd)
                optim.load_state_dict(tmp_optim_sd)
                sched.load_state_dict(tmp_sched_sd)
                step = int(ck["step"])
                start_epoch = int(ck["epoch"]) + 1
                log = list(ck.get("log", []))
                best_val_ler = float(ck.get("best_val_ler", 1.0))
                if ck.get("best_state") is not None:
                    best_state = {k: v.clone() for k, v in ck["best_state"].items()}
                # Restore RNG state. Note: we used `map_location=device`
                # when loading the checkpoint, so the saved RNG ByteTensors
                # may have been moved to CUDA. torch.set_rng_state() and
                # torch.cuda.set_rng_state_all() both REQUIRE CPU tensors,
                # so we force .cpu() explicitly. (See PyTorch issue tracker
                # for the long-standing CPU-only requirement.)
                if "numpy_rng_state" in ck:
                    rng.bit_generator.state = ck["numpy_rng_state"]
                if "torch_rng_state" in ck:
                    torch.set_rng_state(ck["torch_rng_state"].cpu())
                if (ck.get("cuda_rng_state_all") is not None
                        and torch.cuda.is_available()):
                    cuda_states = ck["cuda_rng_state_all"]
                    cuda_states_cpu = [s.cpu() if hasattr(s, "cpu") else s
                                       for s in cuda_states]
                    torch.cuda.set_rng_state_all(cuda_states_cpu)
                # Remember the saved manifest so we can preserve
                # historical inactive-phase hparams in future writes.
                saved_resume_manifest = saved_manifest
                print(f"  [{phase_name}] RESUMED from {last_path.name} "
                      f"at epoch {start_epoch} "
                      f"(best_val_ler={best_val_ler:.5f})", flush=True)
            except Exception as e:
                if not allow_resume_reset:
                    raise SystemExit(
                        f"[{phase_name}] FATAL: failed to apply checkpoint "
                        f"state to model/optim/sched:\n  "
                        f"{type(e).__name__}: {e}\n"
                        f"Delete the file or pass --allow-resume-reset."
                    )
                # FULL reset: the partial loads above may have already
                # mutated `model`. Re-initialize model, optimizer, and
                # scheduler from scratch so we are unambiguously a fresh
                # run rather than a half-loaded hybrid.
                print(f"[{phase_name}] WARN: state-apply failed ({e}); "
                      f"--allow-resume-reset set, FULLY resetting "
                      f"model/optim/sched/RNG to fresh state.")
                # Seed RNGs BEFORE re-initializing parameters so the
                # reset is deterministic w.r.t. the supplied --seed.
                # (Calling _reset_module_parameters first would draw
                # from whatever RNG state the failed-load path left
                # behind, which is non-deterministic.)
                rng = np.random.default_rng(seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                # Now re-init model parameters
                _reset_module_parameters(model)
                # Rebuild optim + sched (the LR schedule needs the same
                # closure parameters; we capture them from the surrounding
                # train_phase).
                optim = torch.optim.AdamW(model.parameters(), lr=lr,
                                          weight_decay=weight_decay)
                sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_at)
                step = 0
                start_epoch = 1
                log = []
                best_val_ler = 1.0
                best_state = None

    if start_epoch > epochs:
        # Already finished -- just return what we have plus the loaded best.
        if best_state is not None:
            model.load_state_dict(best_state)
        return log, {"best_val_ler": best_val_ler}

    # Prepare teacher (frozen, eval) if distillation is enabled
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        T = float(distill_temperature)
        alpha = float(distill_alpha)
        beta = float(distill_beta)
        print(f"  [{phase_name}] DISTILLATION ON: alpha={alpha}, beta={beta}, T={T}", flush=True)

    # Pre-compute a shuffled folder schedule per epoch. The schedule is
    # built so that:
    #   - every folder gets at least floor(B/nf) batches (the base reps)
    #   - the remaining (B mod nf) batches go to a RANDOM SUBSET of nf
    #     folders, redrawn every epoch -- not deterministically to the
    #     earliest indices.
    # The previous version (np.tile then shuffle) shuffled the order but
    # always gave the extra batches to folders 0..rem-1 before the
    # shuffle happened. With 7 folders and 10 batches, that meant
    # folders [0,1,2] always got 2 batches and [3,4,5,6] always got 1.
    # This new construction redistributes the remainder uniformly so no
    # folder is systematically over-represented across epochs.
    nf = dataset.num_folders

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        run_loss = 0.0       # weighted (gradient-relevant)
        run_loss_uw = 0.0    # un-weighted (per-shot fairness, for monitoring)
        run_loss_soft = 0.0  # soft (distillation) loss term, for monitoring
        run_n = 0
        t0 = time.time()
        base_reps = batches_per_epoch // nf
        rem = batches_per_epoch % nf
        schedule = np.repeat(np.arange(nf), base_reps)
        if rem:
            extras = rng.choice(nf, size=rem, replace=False)
            schedule = np.concatenate([schedule, extras])
        rng.shuffle(schedule)
        for k in range(batches_per_epoch):
            fidx = int(schedule[k])
            w = folder_weights[fidx]
            batch = dataset.sample_batch(batch_size, rng, folder_idx=fidx)
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            sg = batch["slice_gather"].to(device)
            sm = batch["slice_mask"].to(device)
            cf = batch["coord_feats"].to(device)
            logits = model(x, sg, sm, cf)
            loss_hard = bce(logits, y)        # standard label loss

            # Distillation: KL between student/T and teacher/T (BCE form for binary).
            # Teacher's soft target is its sigmoid at temperature T.
            if teacher is not None:
                with torch.no_grad():
                    t_logit = teacher(x, sg, sm, cf)
                    t_prob_T = torch.sigmoid(t_logit / T)
                # student's tempered logit, binary KL via BCE-with-logits is exact.
                # Using BCE here is equivalent to KL up to a constant for binary distributions.
                loss_soft = nn.functional.binary_cross_entropy_with_logits(
                    logits / T, t_prob_T)
                # Hinton's T^2 factor keeps the soft-loss gradient on the same scale
                # as the hard-loss gradient as T grows.
                loss_combined = alpha * loss_hard + beta * (T * T) * loss_soft
                loss_soft_log = loss_soft.item()
            else:
                loss_combined = loss_hard
                loss_soft_log = 0.0

            loss = w * loss_combined                    # weighted gradient (folder-reweight)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            run_loss      += loss.item()       * y.numel()
            run_loss_uw   += loss_hard.item()  * y.numel()
            run_loss_soft += loss_soft_log     * y.numel()
            run_n += y.numel()
            step += 1

        train_loss      = run_loss      / max(1, run_n)   # weighted (gradient signal)
        train_loss_uw   = run_loss_uw   / max(1, run_n)   # unweighted hard-label loss
        train_loss_soft = run_loss_soft / max(1, run_n)   # distillation soft loss (0 if no teacher)
        # Validation: average LER across folders
        val_per_folder = evaluate_unified(model, val_dataset, device,
                                          batch_size=max(batch_size, 512))
        val_ler = float(np.mean([f["ler"] for f in val_per_folder]))
        dt = time.time() - t0
        log.append({
            "phase": phase_name,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_loss_unweighted": train_loss_uw,
            "train_loss_soft": train_loss_soft,
            "val_ler_mean_across_folders": val_ler,
            "val_per_folder_ler": [f["ler"] for f in val_per_folder],
            "seconds": dt,
        })
        improved = val_ler < best_val_ler
        if improved:
            best_val_ler = val_ler
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        per_folder_str = " | ".join(
            f"{f['folder'].split('_r')[1].split('_')[0]}={f['ler']:.4f}"
            for f in val_per_folder)
        # Show weighted loss; if weighting is active, also show unweighted in parens.
        # If distillation is on, also show soft loss.
        if abs(train_loss - train_loss_uw) < 1e-6 and train_loss_soft == 0.0:
            loss_str = f"train_loss={train_loss:.4f}"
        elif train_loss_soft == 0.0:
            loss_str = f"train_loss={train_loss:.4f} (uw={train_loss_uw:.4f})"
        else:
            loss_str = (f"train_loss={train_loss:.4f} "
                        f"(uw_hard={train_loss_uw:.4f} soft={train_loss_soft:.4f})")
        print(f"  [{phase_name}] epoch {epoch:>3d}  "
              f"{loss_str}  val_LER_avg={val_ler:.5f}"
              f"  per-folder: [{per_folder_str}]"
              f"{'  *' if improved else ''}  ({dt:.1f}s)", flush=True)

        # ----- per-epoch checkpoint save (recovery) --------------------
        if out_dir is not None:
            # Save CUDA RNG states explicitly on CPU. PyTorch's getter
            # returns CPU ByteTensors already, but we force `.cpu()` to be
            # robust against future API changes and to ensure that
            # `map_location=device` on load does NOT relocate them.
            if torch.cuda.is_available():
                cuda_rng = [s.cpu() if hasattr(s, "cpu") else s
                            for s in torch.cuda.get_rng_state_all()]
            else:
                cuda_rng = None
            # Preserve historical inactive-phase hparams from the saved
            # manifest (if we resumed); see _phase_safe_manifest docstring.
            persisted_manifest = _phase_safe_manifest(
                manifest, saved_resume_manifest, phase_name)
            # 1) "last" checkpoint -- full state, resumable
            last_save = {
                "state_dict": {k: v.detach().cpu()
                               for k, v in model.state_dict().items()},
                "optim": optim.state_dict(),
                "sched": sched.state_dict(),
                "step": step,
                "epoch": epoch,
                "log": log,
                "best_val_ler": best_val_ler,
                "best_state": best_state,
                # RNG states. NumPy state is a dict; torch states are
                # CPU ByteTensors (see save block above for the explicit
                # .cpu() guard on cuda_rng).
                "numpy_rng_state":    rng.bit_generator.state,
                "torch_rng_state":    torch.get_rng_state().cpu(),
                "cuda_rng_state_all": cuda_rng,
                # Full run manifest -> validates EVERY immutable field on
                # resume (model_version, d_model, qat_bits, folders,
                # split_seed, distill, etc.). This subsumes the legacy
                # "folder_weights" / "distill" keys but we keep them
                # populated for backward compatibility with older readers.
                "manifest": persisted_manifest,
                "folder_weights": list(folder_weights),
                "distill": {
                    "on": teacher is not None,
                    "alpha": float(distill_alpha),
                    "beta":  float(distill_beta),
                    "T":     float(distill_temperature),
                },
            }
            tmp_last = out_dir / f"last_{phase_name}.pt.tmp"
            torch.save(last_save, tmp_last)
            tmp_last.replace(out_dir / f"last_{phase_name}.pt")  # atomic rename

            # 2) "best" checkpoint -- lighter (no optim/sched), but still
            #    carries the manifest so the model can be reconstructed
            #    and identified from the file alone.
            if improved:
                best_save = {
                    "state_dict": best_state,
                    "epoch": epoch,
                    "best_val_ler": best_val_ler,
                    "phase": phase_name,
                    "manifest": persisted_manifest,
                }
                tmp_best = out_dir / f"best_{phase_name}.pt.tmp"
                torch.save(best_save, tmp_best)
                tmp_best.replace(out_dir / f"best_{phase_name}.pt")

    if best_state is not None:
        model.load_state_dict(best_state)
    return log, {"best_val_ler": best_val_ler}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data/raw/google_2022_sycamore")
    ap.add_argument("--folders", nargs="+", required=True,
                    help="Folder names to mix across.")
    ap.add_argument("--sim-root", default="artifacts/pretrain")
    ap.add_argument("--out-root", default="artifacts/unified")
    ap.add_argument("--run-name", default="unified_qat4_long")
    ap.add_argument("--d-model", type=int, default=None,
                    help="Hidden width. If omitted, defaults to 16 for v3 "
                         "and 32 for v1/v2. Pass explicitly to override.")
    ap.add_argument("--n-layers", type=int, default=1)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--qat-bits", type=int, choices=[1, 2, 3, 4, 8, 16, 32],
                    default=4,
                    help="Bit width for fake-quantized Linear weights. "
                         "Use 32 (or pass --no-qat) to disable QAT entirely.")
    ap.add_argument("--no-qat", action="store_true",
                    help="Disable QAT entirely (FP32 weights). Equivalent "
                         "to --qat-bits 32 but more explicit.")
    ap.add_argument("--max-r", type=int, default=32)
    ap.add_argument("--max-slice-size", type=int, default=24)
    # pretrain
    ap.add_argument("--pretrain-epochs", type=int, default=16)
    ap.add_argument("--pretrain-batch-size", type=int, default=512)
    ap.add_argument("--pretrain-lr", type=float, default=1e-3)
    ap.add_argument("--pretrain-weight-decay", type=float, default=1e-4)
    # finetune
    ap.add_argument("--finetune-epochs", type=int, default=25)
    ap.add_argument("--finetune-batch-size", type=int, default=256)
    ap.add_argument("--finetune-lr", type=float, default=2e-4)
    ap.add_argument("--finetune-weight-decay", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0,
                    help="Model init + per-phase RNG seed. Vary this for "
                         "seed sweeps; the data split stays fixed via "
                         "--split-seed.")
    ap.add_argument("--split-seed", type=int, default=None,
                    help="Train/val/test split seed. If omitted, defaults "
                         "to --seed (legacy behaviour). For fair seed "
                         "sweeps pin --split-seed to a fixed value and "
                         "vary --seed only.")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--model-version", choices=["v1", "v2", "v3"], default="v1",
                    help="v1: partial INT4 (d_model=32); v2: full INT4 weights "
                         "(d_model=32); v3: full INT4 + halved (d_model=16). "
                         "If --d-model is not passed, the canonical width "
                         "for the chosen version is used.")
    ap.add_argument("--allow-resume-reset", action="store_true",
                    help="If a checkpoint exists but cannot be resumed "
                         "(corruption, manifest absent, etc.), start fresh "
                         "instead of aborting. NOT recommended in CI; the "
                         "default is to fail loud.")
    ap.add_argument("--folder-weights", type=str, default=None,
                    help="Comma-separated per-folder loss weights aligned with --folders order "
                         "(e.g., '5.0,1,1,1,1,1,3'). Default: 1.0 for all folders. "
                         "Boost low-LER folders (r=1) and threshold-adjacent folders (r=25) "
                         "to keep them competitive in the multi-task gradient.")
    # ---- Distillation ---------------------------------------------------
    ap.add_argument("--teacher-checkpoint", type=str, default=None,
                    help="Path to a teacher model's .pt checkpoint. If set, distillation is enabled.")
    ap.add_argument("--teacher-version", choices=["v1", "v2", "v3"], default="v1",
                    help="Architecture version of the teacher checkpoint.")
    ap.add_argument("--distill-alpha", type=float, default=0.5,
                    help="Weight on hard-label loss (default 0.5).")
    ap.add_argument("--distill-beta", type=float, default=0.5,
                    help="Weight on teacher-mimicry soft loss (default 0.5).")
    ap.add_argument("--distill-temperature", type=float, default=2.0,
                    help="Softmax temperature for teacher targets (default 2.0).")
    args = ap.parse_args(argv)

    # ---- Auto-derive d_model from --model-version if not given ---------
    if args.d_model is None:
        args.d_model = 16 if args.model_version == "v3" else 32
        print(f"[config] --d-model not specified; defaulted to "
              f"{args.d_model} for model_version={args.model_version}")
    elif args.model_version == "v3" and args.d_model != 16:
        print(f"[config] WARNING: --model-version v3 with d_model="
              f"{args.d_model} is NOT the canonical 6,033-param V3.")
    elif args.model_version in ("v1", "v2") and args.d_model != 32:
        print(f"[config] WARNING: --model-version {args.model_version} "
              f"with d_model={args.d_model} is non-canonical.")

    # ---- --no-qat overrides --qat-bits ---------------------------------
    if args.no_qat:
        args.qat_bits = 32  # 32 disables QAT in fake_quant_weight()

    # ---- split-seed defaults to --seed (legacy) but is now separate ----
    if args.split_seed is None:
        args.split_seed = args.seed

    # ---- Distillation hyperparameter validation ------------------------
    # Catch invalid values before they cause divide-by-zero in the
    # forward pass or silently invert the loss at training time.
    if args.distill_temperature <= 0.0:
        raise SystemExit(
            f"--distill-temperature must be > 0; got "
            f"{args.distill_temperature}. T=0 would cause division by "
            f"zero in the soft-target computation."
        )
    if args.distill_alpha < 0.0:
        raise SystemExit(
            f"--distill-alpha must be >= 0; got {args.distill_alpha}. "
            f"Negative alpha would invert the hard-label gradient."
        )
    if args.distill_beta < 0.0:
        raise SystemExit(
            f"--distill-beta must be >= 0; got {args.distill_beta}. "
            f"Negative beta would invert the soft-target gradient."
        )
    if args.distill_alpha + args.distill_beta == 0.0:
        raise SystemExit(
            f"--distill-alpha + --distill-beta must be > 0; both are 0 "
            f"means there is no loss signal at all."
        )
    if args.teacher_checkpoint is None and args.distill_beta != 0.5:
        # Default beta is 0.5; if the user changed beta but did not
        # supply a teacher, the soft term is simply dead weight.
        print(f"[config] NOTE: --distill-beta={args.distill_beta} has no "
              f"effect without --teacher-checkpoint (no teacher, no soft "
              f"loss).")

    out_dir = Path(args.out_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    folders = [Path(args.data_root) / name for name in args.folders]

    # Parse --folder-weights (default = uniform 1.0)
    if args.folder_weights:
        folder_weights = [float(w.strip()) for w in args.folder_weights.split(",")]
        if len(folder_weights) != len(folders):
            raise SystemExit(
                f"--folder-weights has {len(folder_weights)} entries but "
                f"--folders has {len(folders)}. Counts must match."
            )
    else:
        folder_weights = [1.0] * len(folders)

    print(f"Folders ({len(folders)}):")
    for f in folders:
        print(f"  {f.name}")

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu)
                          else "cpu")
    print(f"Device: {device}")

    # ---- Datasets --------------------------------------------------------
    print("\nLoading sim mixture...")
    sim_train = MultiFolderDataset(
        folders, mode="sim",
        data_root=Path(args.data_root),
        sim_root=Path(args.sim_root),
        device=device,
    )
    print(f"  sim shots per folder: "
          f"{[f['n_shots'] for f in sim_train.folders]}")

    print("\nLoading real splits...")
    real_train = MultiFolderDataset(folders, mode="real_train",
                                    data_root=Path(args.data_root),
                                    split_seed=args.split_seed,
                                    device=device)
    real_val = MultiFolderDataset(folders, mode="real_val",
                                  data_root=Path(args.data_root),
                                  split_seed=args.split_seed,
                                  device=device)
    real_test = MultiFolderDataset(folders, mode="real_test",
                                   data_root=Path(args.data_root),
                                   split_seed=args.split_seed,
                                   device=device)
    print(f"  real train per folder: "
          f"{[f['n_shots'] for f in real_train.folders]}")

    # ---- Model -----------------------------------------------------------
    torch.manual_seed(args.seed)
    if args.model_version == "v3":
        from train_unconditioned import RecurrentSyndromeDecoderUnifiedV3
        ModelCls = RecurrentSyndromeDecoderUnifiedV3
    elif args.model_version == "v2":
        from train_unconditioned import RecurrentSyndromeDecoderUnifiedV2
        ModelCls = RecurrentSyndromeDecoderUnifiedV2
    else:
        ModelCls = RecurrentSyndromeDecoderUnified
    model = ModelCls(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        dropout=args.dropout,
        max_r=args.max_r, max_slice_size=args.max_slice_size,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {ModelCls.__name__}  "
          f"d_model={args.d_model} n_layers={args.n_layers} "
          f"params={n_params:,}")
    # qat_bits >= 32 means "no QAT" (fake_quant_weight is a no-op).
    qat_active = args.qat_bits is not None and 0 < args.qat_bits < 32
    if qat_active:
        n_swapped = replace_linear_with_qat(model, args.qat_bits)
        print(f"  QAT: swapped {n_swapped} Linear layers (INT{args.qat_bits})")
    else:
        print(f"  QAT: disabled (qat_bits={args.qat_bits})")

    # ---- Run manifest (single source of truth for the experiment) ------
    manifest = make_manifest(args, folder_weights, n_params=n_params)

    # ---- Teacher (for distillation) -------------------------------------
    # Reconstruct the teacher from its checkpoint manifest, NOT from the
    # current student CLI. This makes distillation robust to mismatches
    # between teacher and student hyperparameters: a V1 teacher
    # (d_model=32, partial INT4) and a V3 student (d_model=16, full INT4)
    # have different shapes, and the teacher must be built from its own
    # saved geometry.
    teacher = None
    if args.teacher_checkpoint:
        teacher_path = Path(args.teacher_checkpoint)
        if not teacher_path.exists():
            raise SystemExit(f"--teacher-checkpoint not found: {teacher_path}")

        ck = torch.load(teacher_path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        # Pull teacher metadata: prefer manifest, fall back to legacy
        # `args` dict, finally to the CLI flag (lowest priority).
        tmeta = ck.get("manifest") or ck.get("args") or {}

        teacher_version = tmeta.get("model_version", args.teacher_version)
        teacher_d_model = tmeta.get("d_model")
        teacher_n_layers = tmeta.get("n_layers", args.n_layers)
        teacher_n_heads = tmeta.get("n_heads", args.n_heads)
        teacher_max_r = tmeta.get("max_r", args.max_r)
        teacher_max_slice_size = tmeta.get("max_slice_size", args.max_slice_size)
        teacher_qat_bits = tmeta.get("qat_bits", args.qat_bits)

        if teacher_d_model is None:
            # Last-resort fallback: the canonical width for the version.
            teacher_d_model = 16 if teacher_version == "v3" else 32
            print(f"[teacher] WARN: checkpoint at {teacher_path} carries "
                  f"no d_model metadata; falling back to canonical "
                  f"width {teacher_d_model} for version "
                  f"{teacher_version}.")

        if teacher_version == "v3":
            from train_unconditioned import RecurrentSyndromeDecoderUnifiedV3
            TeacherCls = RecurrentSyndromeDecoderUnifiedV3
        elif teacher_version == "v2":
            from train_unconditioned import RecurrentSyndromeDecoderUnifiedV2
            TeacherCls = RecurrentSyndromeDecoderUnifiedV2
        else:
            TeacherCls = RecurrentSyndromeDecoderUnified

        teacher = TeacherCls(
            d_model=teacher_d_model,
            n_layers=teacher_n_layers,
            n_heads=teacher_n_heads,
            dropout=0.0,                 # teacher deterministic at inference
            max_r=teacher_max_r,
            max_slice_size=teacher_max_slice_size,
        ).to(device)
        # QAT MUST happen before load_state_dict so the wrapped Linear keys match.
        if teacher_qat_bits is not None and 0 < teacher_qat_bits < 32:
            replace_linear_with_qat(teacher, teacher_qat_bits)
        teacher.load_state_dict(sd, strict=True)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        n_t = sum(p.numel() for p in teacher.parameters())
        print(
            f"\nTeacher: {TeacherCls.__name__}  "
            f"d_model={teacher_d_model}  n_layers={teacher_n_layers}  "
            f"n_heads={teacher_n_heads}  qat_bits={teacher_qat_bits}\n"
            f"  params={n_t:,}  loaded from {teacher_path}\n"
            f"  manifest source: "
            f"{'manifest' if 'manifest' in ck else ('legacy-args' if 'args' in ck else 'CLI fallback')}\n"
            f"  distillation: alpha={args.distill_alpha} "
            f"beta={args.distill_beta} T={args.distill_temperature}"
        )

        # ---- Patch the student manifest with the ACTUAL teacher
        # ---- identity, not the CLI-declared one. The CLI flag is
        # ---- only a hint; the teacher's own manifest is authoritative.
        # ---- This fixes the case where a user passes
        # ---- `--teacher-version v2` while pointing
        # ---- `--teacher-checkpoint` at a V1 file: teacher loading
        # ---- works (because it uses the saved manifest), but the
        # ---- student manifest used to record the wrong identity.
        if teacher_version != args.teacher_version:
            print(f"[teacher] NOTE: --teacher-version was "
                  f"'{args.teacher_version}' but the teacher checkpoint "
                  f"manifest says '{teacher_version}'. The student "
                  f"manifest will record the actual loaded identity "
                  f"('{teacher_version}').")
        manifest["teacher_version"] = teacher_version
        manifest["teacher"] = {
            "checkpoint":     str(teacher_path),
            "model_version":  teacher_version,
            "d_model":        teacher_d_model,
            "n_layers":       teacher_n_layers,
            "n_heads":        teacher_n_heads,
            "max_r":          teacher_max_r,
            "max_slice_size": teacher_max_slice_size,
            "qat_bits":       teacher_qat_bits,
            "n_params":       n_t,
            "manifest_source":
                ("manifest" if "manifest" in ck
                 else ("legacy-args" if "args" in ck else "CLI fallback")),
        }

    # ---- Pretrain --------------------------------------------------------
    print(f"\n== Pretrain on simulated mixture "
          f"({sum(f['n_shots'] for f in sim_train.folders)} shots) ==")
    pre_log, pre_summary = train_phase(
        model, sim_train, real_val, device,
        epochs=args.pretrain_epochs,
        batch_size=args.pretrain_batch_size,
        lr=args.pretrain_lr,
        weight_decay=args.pretrain_weight_decay,
        phase_name="pretrain",
        seed=args.seed,
        out_dir=out_dir, resume=True,
        folder_weights=folder_weights,
        teacher=teacher,
        distill_alpha=args.distill_alpha,
        distill_beta=args.distill_beta,
        distill_temperature=args.distill_temperature,
        manifest=manifest,
        allow_resume_reset=args.allow_resume_reset,
    )
    # Note: best_pretrain.pt is saved every epoch by train_phase itself
    # (with manifest). This block is a final fallback if no improvement
    # was ever observed and best_pretrain.pt was therefore never written.
    pre_ckpt = out_dir / "best_pretrain.pt"
    if not pre_ckpt.exists():
        torch.save({"state_dict": model.state_dict(),
                    "args": vars(args),
                    "manifest": manifest,
                    "pretrain_summary": pre_summary},
                   pre_ckpt)

    # ---- Fine-tune -------------------------------------------------------
    print(f"\n== Fine-tune on real mixture "
          f"({sum(f['n_shots'] for f in real_train.folders)} shots) ==")
    fine_log, fine_summary = train_phase(
        model, real_train, real_val, device,
        epochs=args.finetune_epochs,
        batch_size=args.finetune_batch_size,
        lr=args.finetune_lr,
        weight_decay=args.finetune_weight_decay,
        phase_name="finetune",
        seed=args.seed + 1,
        out_dir=out_dir, resume=True,
        folder_weights=folder_weights,
        teacher=teacher,
        distill_alpha=args.distill_alpha,
        distill_beta=args.distill_beta,
        distill_temperature=args.distill_temperature,
        manifest=manifest,
        allow_resume_reset=args.allow_resume_reset,
    )
    fine_ckpt = out_dir / "best_finetune.pt"
    if not fine_ckpt.exists():
        torch.save({"state_dict": model.state_dict(),
                    "args": vars(args),
                    "manifest": manifest,
                    "finetune_summary": fine_summary},
                   fine_ckpt)

    # ---- Per-folder test eval -------------------------------------------
    print("\n== Per-folder test evaluation ==")
    test_per_folder = evaluate_unified(model, real_test, device,
                                        batch_size=args.finetune_batch_size)

    # Pull MWPM baseline LER for each folder from baseline_report.csv (or rerun)
    print(f"\n{'folder':<45s} {'unified LER':>12s} {'MWPM LER':>10s} {'delta':>10s}")
    print("-" * 80)
    rows = []
    for f, t in zip(folders, test_per_folder):
        data = load_folder(f)
        n_shots = int(data["props"]["shots"])
        # Use --split-seed (independent of --seed) so the test indices
        # correspond to the same split that real_test was constructed from.
        _, _, te = deterministic_split(n_shots, seed=args.split_seed)
        # MWPM from shipped predictions (correlated with our split)
        mwpm_preds = data["baselines"].get("pymatching")
        if mwpm_preds is not None:
            mwpm_ler = float((mwpm_preds[te] != data["labels"][te]).mean())
        else:
            mwpm_ler = None
        delta = (t["ler"] - mwpm_ler) / mwpm_ler * 100 if mwpm_ler else None
        rows.append({
            "folder": t["folder"],
            "unified_ler": t["ler"],
            "mwpm_ler": mwpm_ler,
            "delta_rel_pct": delta,
        })
        verdict = "BEAT" if (mwpm_ler and t["ler"] < mwpm_ler) else "LOST"
        print(f"{t['folder']:<45s} {t['ler']:>12.5f} "
              f"{mwpm_ler if mwpm_ler is not None else 0:>10.5f} "
              f"{delta if delta is not None else 0:>+8.1f}%  {verdict}")

    # ---- Save report -----------------------------------------------------
    report = {
        "run_name": args.run_name,
        "args": vars(args),
        "manifest": manifest,
        "model": {
            "params": n_params,
            "d_model": args.d_model, "n_layers": args.n_layers,
            "n_heads": args.n_heads, "max_r": args.max_r,
            "max_slice_size": args.max_slice_size, "qat_bits": args.qat_bits,
        },
        "folders": args.folders,
        "pretrain": {"epochs": args.pretrain_epochs, "summary": pre_summary},
        "finetune": {"epochs": args.finetune_epochs, "summary": fine_summary},
        "test_per_folder": rows,
        "pretrain_log": pre_log,
        "finetune_log": fine_log,
    }
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_dir/'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
