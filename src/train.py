"""
Training Script - OTAKU AI DOJO  (H200 143 GB edition)
Full training loop optimised for H200 SXM5 (141 GB HBM3e):
  - torch.compile()            -> +20-30% throughput
  - bfloat16 AMP               -> H200's native precision
  - Large batch sizes           -> up to 256 depending on model
  - Rich live terminal display  -> epoch / batch / loss / F1 / ETA / VRAM

Usage (see run.sh for ready-made one-liners):
  python src/train.py \
      --data_dir /data/otaku-ai-dojo \
      --label_map eda_output/label_map.json \
      --model eva02_large \
      --img_size 448 \
      --epochs 60 \
      --batch_size 96 \
      --output_dir runs/eva02_large
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from sklearn.metrics import f1_score
from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.progress import (
    Progress, BarColumn, TextColumn, TimeRemainingColumn,
    TimeElapsedColumn, MofNCompleteColumn, SpinnerColumn,
)
from rich.panel import Panel
from rich.columns import Columns
from rich import box

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent))
from dataset import build_dataloaders, mixup_data, cutmix_data, mixup_cutmix_criterion
from model import build_model, load_checkpoint
from losses import build_loss
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

console = Console()


# ------------------------------------------------------------------------------
# H200 Tuning
# ------------------------------------------------------------------------------

def setup_h200():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    os.environ.setdefault("NCCL_ALGO", "Tree")


def setup_ddp():
    """Initialize DDP if launched via torchrun."""
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return dist.get_rank(), dist.get_world_size(), local_rank
    return 0, 1, 0


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def gpu_mem_str(dev=None) -> str:
    if not torch.cuda.is_available():
        return "N/A"
    if dev is None:
        dev = torch.cuda.current_device()
    used  = torch.cuda.memory_allocated(dev) / 1e9
    total = torch.cuda.get_device_properties(dev).total_memory / 1e9
    return f"{used:.1f}/{total:.1f}GB"


# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float,
                    backbone_lr_scale: float = 0.1) -> torch.optim.Optimizer:
    """Differential LR: head 10x backbone for fast head adaptation."""
    backbone_params, head_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in ("head", "neck", "classifier", "fc")):
            head_params.append(p)
        else:
            backbone_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * backbone_lr_scale},
            {"params": head_params,     "lr": lr},
        ],
        weight_decay=weight_decay,
    )


def build_scheduler(optimizer, epochs: int, warmup_epochs: int, steps_per_epoch: int):
    from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
    warmup = warmup_epochs * steps_per_epoch
    total  = epochs * steps_per_epoch
    return SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup),
            CosineAnnealingLR(optimizer, T_max=total - warmup, eta_min=1e-7),
        ],
        milestones=[warmup],
    )


# ------------------------------------------------------------------------------
# Train / Validate
# ------------------------------------------------------------------------------

def train_epoch(
    model, loader, criterion, optimizer, scheduler, scaler,
    device, mixup_alpha: float, cutmix_alpha: float, use_arcface: bool,
    progress=None, task_id=None,
) -> dict:
    model.train()
    total_loss = 0.0
    correct = 0
    total   = 0
    t0 = time.perf_counter()

    for step, (imgs, labels) in enumerate(loader):
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if random.random() < 0.5:
            if random.random() < 0.5:
                imgs, ya, yb, lam = mixup_data(imgs, labels, mixup_alpha)
            else:
                imgs, ya, yb, lam = cutmix_data(imgs, labels, cutmix_alpha)
            mixed = True
        else:
            ya, yb, lam = labels, labels, 1.0
            mixed = False

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(imgs, labels if (use_arcface and not mixed) else None)
            loss   = (mixup_cutmix_criterion(criterion, logits, ya, yb, lam)
                      if mixed else criterion(logits, labels))

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        if not mixed:
            correct += (logits.argmax(1) == labels).sum().item()
            total   += labels.size(0)

        if progress is not None and task_id is not None:
            elapsed = time.perf_counter() - t0
            imgs_done = (step + 1) * imgs.size(0)
            speed = imgs_done / max(elapsed, 1e-9)
            lr_now = optimizer.param_groups[-1]["lr"]
            progress.update(
                task_id, advance=1,
                description=(
                    f"[cyan]Train[/cyan] "
                    f"loss=[yellow]{loss.item():.4f}[/yellow] "
                    f"lr=[green]{lr_now:.2e}[/green] "
                    f"VRAM=[magenta]{gpu_mem_str()}[/magenta] "
                    f"[white]{speed:.0f}img/s[/white]"
                ),
            )

    return {
        "train_loss": total_loss / len(loader),
        "train_acc":  correct / max(total, 1),
    }


@torch.no_grad()
def validate(model, loader, criterion, device, progress=None, task_id=None) -> dict:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for imgs, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(imgs)
            loss   = criterion(logits, labels)
        total_loss += loss.item()
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        if progress is not None and task_id is not None:
            progress.update(task_id, advance=1, description="[blue]Val[/blue]")

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    acc       = np.mean(np.array(all_preds) == np.array(all_labels))
    return {
        "val_loss":  total_loss / len(loader),
        "macro_f1":  macro_f1,
        "val_acc":   acc,
    }


# ------------------------------------------------------------------------------
# Rich history table
# ------------------------------------------------------------------------------

def make_history_table(history: list) -> Table:
    t = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold white")
    t.add_column("Epoch",   style="cyan",        justify="right", width=6)
    t.add_column("TrLoss",  style="yellow",       justify="right", width=8)
    t.add_column("VaLoss",  style="yellow",       justify="right", width=8)
    t.add_column("MacroF1", style="green bold",   justify="right", width=9)
    t.add_column("ValAcc",  style="green",        justify="right", width=8)
    t.add_column("LR",      style="magenta",      justify="right", width=10)
    t.add_column("VRAM",    style="white",        justify="right", width=12)
    t.add_column("Time",    style="white",        justify="right", width=7)
    for h in (history[-10:] if len(history) > 10 else history):
        mark = " *" if h.get("best") else ""
        t.add_row(
            str(h["epoch"]),
            f"{h['train_loss']:.4f}",
            f"{h['val_loss']:.4f}",
            f"[bold green]{h['macro_f1']:.5f}{mark}[/bold green]",
            f"{h.get('val_acc', 0):.4f}",
            f"{h['lr']:.2e}",
            h.get("vram", ""),
            f"{h['time_s']:.0f}s",
        )
    return t


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

def train(args):
    rank, world_size, local_rank = setup_ddp()
    distributed = world_size > 1
    setup_h200()
    set_seed(args.seed + rank)
    device = torch.device(f"cuda:{local_rank}")

    if is_main():
        console.rule(f"[bold yellow]OTAKU AI DOJO - {args.model.upper()}[/bold yellow]")
        console.print(f"  GPU     : [cyan]{torch.cuda.get_device_name(local_rank)}[/cyan]")
        console.print(f"  VRAM    : [cyan]{gpu_mem_str()}[/cyan]")
        console.print(f"  DDP     : [cyan]{world_size} GPU(s)[/cyan]")
        console.print(f"  Model   : [green]{args.model}[/green]   img={args.img_size}px  bs={args.batch_size}x{world_size}")
        console.print(f"  Epochs  : {args.epochs}   warmup={args.warmup_epochs}   patience={args.patience}")

    out_dir = Path(args.output_dir)
    if is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()

    # -- Data ------------------------------------------------------
    if is_main():
        console.print("\n[bold]Building dataloaders...[/bold]")
    train_loader, val_loader = build_dataloaders(
        train_dir=str(Path(args.data_dir) / "train"),
        label_map_path=args.label_map,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        use_weighted_sampler=args.weighted_sampler,
        rand_augment_n=args.rand_augment_n,
        rand_augment_m=args.rand_augment_m,
        seed=args.seed,
        distributed=distributed,
    )
    if is_main():
        console.print(f"  Train batches: [green]{len(train_loader)}[/green]  "
                      f"Val batches: [green]{len(val_loader)}[/green]")

    # -- Model -----------------------------------------------------
    with open(args.label_map) as f:
        label_map = json.load(f)
    num_classes = len(label_map["label2id"])

    if is_main():
        console.print(f"\n[bold]Loading {args.model} ({num_classes} classes)...[/bold]")
    model = build_model(
        model_key=args.model,
        num_classes=num_classes,
        pretrained=True,
        img_size=args.img_size,
        drop_path_rate=args.drop_path_rate,
        use_arcface=args.use_arcface,
    )

    # Resume checkpoint
    start_epoch = 1
    best_f1_resume = 0.0
    ckpt_optim_sd = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt)
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_f1_resume = ckpt.get("best_f1", 0.0)
        ckpt_optim_sd = ckpt.get("optimizer_state_dict", None)
        if is_main():
            console.print(f"  [green]Resumed from epoch {start_epoch - 1}, best F1={best_f1_resume:.5f}[/green]")

    model = model.to(device)

    if args.compile:
        if is_main():
            console.print("  [yellow]torch.compile(max-autotune)...[/yellow]", end="")
        model = torch.compile(model, mode="max-autotune")
        if is_main():
            console.print(" [green]done[/green]")

    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    if is_main():
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        console.print(f"  Trainable params: [green]{n_params / 1e6:.1f}M[/green]")
        console.print(f"  VRAM after load : [magenta]{gpu_mem_str()}[/magenta]")

    # -- Loss, optim, scheduler -------------------------------------
    criterion = build_loss(
        loss_type=args.loss,
        num_classes=num_classes,
        smoothing=args.label_smoothing,
    ).to(device)
    optimizer = build_optimizer(
        model, lr=args.lr, weight_decay=args.weight_decay,
        backbone_lr_scale=args.backbone_lr_scale,
    )
    if ckpt_optim_sd is not None:
        try:
            optimizer.load_state_dict(ckpt_optim_sd)
            if is_main():
                console.print("  [green]Optimizer state restored[/green]")
        except Exception:
            if is_main():
                console.print("  [yellow]Could not restore optimizer state, starting fresh[/yellow]")
    scheduler = build_scheduler(
        optimizer, args.epochs, args.warmup_epochs, len(train_loader)
    )
    if start_epoch > 1:
        for _ in range((start_epoch - 1) * len(train_loader)):
            scheduler.step()
        if is_main():
            console.print(f"  [green]Scheduler fast-forwarded to epoch {start_epoch}[/green]")
    scaler = GradScaler(device="cuda")

    # -- Training loop ---------------------------------------------
    best_f1, patience_ctr, best_ckpt = best_f1_resume, 0, None
    history = []

    if is_main():
        epoch_progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description}"),
            BarColumn(bar_width=30),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            refresh_per_second=4,
        )
        batch_progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(bar_width=45),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=console,
            refresh_per_second=10,
        )
        epoch_task = epoch_progress.add_task(
            f"[bold yellow]Epoch 0/{args.epochs}[/bold yellow]", total=args.epochs,
            completed=start_epoch - 1,
        )
        console.print()
        live = Live(console=console, refresh_per_second=6)
        live.start()

    for epoch in range(start_epoch, args.epochs + 1):
        if distributed and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)

        if is_main():
            epoch_progress.update(
                epoch_task,
                description=f"[bold yellow]Epoch {epoch}/{args.epochs} - best F1 {best_f1:.5f}[/bold yellow]",
            )
            live.update(Panel(
                Columns([epoch_progress, batch_progress]),
                title=f"[bold yellow]OTAKU AI DOJO - {args.model.upper()}[/bold yellow]",
                subtitle=f"VRAM {gpu_mem_str()}  DDPx{world_size}",
            ))

        t0 = time.perf_counter()
        if is_main():
            tr_task = batch_progress.add_task("[cyan]Train[/cyan]", total=len(train_loader))
        tr_m = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            device, args.mixup_alpha, args.cutmix_alpha, args.use_arcface,
            batch_progress if is_main() else None,
            tr_task if is_main() else None,
        )
        if is_main():
            batch_progress.remove_task(tr_task)

        if is_main():
            vl_task = batch_progress.add_task("[blue]Val[/blue]", total=len(val_loader))
        vl_m = validate(model, val_loader, criterion, device,
                        batch_progress if is_main() else None,
                        vl_task if is_main() else None)
        if is_main():
            batch_progress.remove_task(vl_task)
        elapsed = time.perf_counter() - t0

        lr_now  = optimizer.param_groups[-1]["lr"]
        is_best = vl_m["macro_f1"] > best_f1
        log = {
            "epoch":      epoch,
            "train_loss": round(tr_m["train_loss"], 5),
            "train_acc":  round(tr_m["train_acc"],  4),
            "val_loss":   round(vl_m["val_loss"],   5),
            "macro_f1":   round(vl_m["macro_f1"],   5),
            "val_acc":    round(vl_m["val_acc"],     4),
            "lr":         round(lr_now, 8),
            "time_s":     round(elapsed, 1),
            "vram":       gpu_mem_str(),
            "best":       is_best,
        }
        history.append(log)

        if is_best:
            best_f1       = vl_m["macro_f1"]
            patience_ctr  = 0
            inner = model
            if hasattr(inner, "module"):
                inner = inner.module
            if hasattr(inner, "_orig_mod"):
                inner = inner._orig_mod
            best_ckpt = {
                "epoch":              epoch,
                "model_state_dict":   inner.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_f1":            best_f1,
                "args":               vars(args),
            }
            if is_main():
                torch.save(best_ckpt, out_dir / "best_model.pth")
                console.log(
                    f"  [green bold]* Epoch {epoch:03d}[/green bold]  "
                    f"tr_loss={tr_m['train_loss']:.4f}  "
                    f"vl_loss={vl_m['val_loss']:.4f}  "
                    f"macro_f1=[green bold]{best_f1:.5f}[/green bold]  "
                    f"acc={vl_m['val_acc']:.4f}  "
                    f"VRAM={gpu_mem_str()}  {elapsed:.0f}s"
                )
        else:
            patience_ctr += 1
            if is_main():
                console.log(
                    f"  Epoch {epoch:03d}  "
                    f"tr_loss={tr_m['train_loss']:.4f}  "
                    f"vl_loss={vl_m['val_loss']:.4f}  "
                    f"macro_f1=[cyan]{vl_m['macro_f1']:.5f}[/cyan]  "
                    f"best={best_f1:.5f}  "
                    f"{elapsed:.0f}s  (pat {patience_ctr}/{args.patience})"
                )
            if args.patience > 0 and patience_ctr >= args.patience:
                if is_main():
                    console.print(f"\n[red]Early stop at epoch {epoch}[/red]")
                break

        if distributed:
            dist.barrier()
        if is_main():
            epoch_progress.advance(epoch_task)

    if is_main():
        live.stop()
        console.print()
        console.print(make_history_table(history))
        torch.save(best_ckpt or {"model_state_dict": model.state_dict()},
                   out_dir / "last_model.pth")
        with open(out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)
        console.rule(f"[green bold]Done - Best Macro F1: {best_f1:.5f}[/green bold]")
        console.print(f"Saved -> {out_dir / 'best_model.pth'}")
    cleanup_ddp()


# ------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train anime classifier - H200 edition")
    p.add_argument("--data_dir",          required=True)
    p.add_argument("--label_map",         default="eda_output/label_map.json")
    p.add_argument("--output_dir",        default="runs/model")
    p.add_argument("--resume",            default=None)
    p.add_argument("--model",             default="eva02_large")
    p.add_argument("--img_size",          type=int,   default=448)
    p.add_argument("--drop_path_rate",    type=float, default=0.3)
    p.add_argument("--use_arcface",       action="store_true")
    p.add_argument("--compile",           action="store_true", default=True)
    p.add_argument("--no_compile",        dest="compile", action="store_false")
    p.add_argument("--epochs",            type=int,   default=60)
    p.add_argument("--batch_size",        type=int,   default=96)
    p.add_argument("--lr",                type=float, default=5e-4)
    p.add_argument("--backbone_lr_scale", type=float, default=0.1)
    p.add_argument("--weight_decay",      type=float, default=1e-2)
    p.add_argument("--warmup_epochs",     type=int,   default=5)
    p.add_argument("--mixup_alpha",       type=float, default=0.4)
    p.add_argument("--cutmix_alpha",      type=float, default=1.0)
    p.add_argument("--label_smoothing",   type=float, default=0.1)
    p.add_argument("--loss",              default="label_smoothing",
                   choices=["label_smoothing", "focal", "ce"])
    p.add_argument("--val_split",         type=float, default=0.1)
    p.add_argument("--weighted_sampler",  action="store_true", default=True)
    p.add_argument("--rand_augment_n",    type=int,   default=2)
    p.add_argument("--rand_augment_m",    type=int,   default=9)
    p.add_argument("--patience",          type=int,   default=12)
    p.add_argument("--num_workers",       type=int,   default=16)
    p.add_argument("--seed",              type=int,   default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
