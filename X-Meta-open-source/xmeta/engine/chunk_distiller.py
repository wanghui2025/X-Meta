import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast


def _reduce_mean(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    if world_size < 2:
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor / world_size


class ChunkDistillationTrainer:
    """
    Thin trainer wrapper for chunk-to-MAE distillation.

    Handles train/val loops, logging, and checkpointing while staying DDP friendly.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: torch.nn.Module,
        scheduler,
        device: torch.device,
        scaler: GradScaler,
        teacher_latent_fn,
        save_dir: Path,
        rank: int = 0,
        world_size: int = 1,
        amp: bool = True,
        grad_clip: float = 1.0,
        log_interval: int = 300,
        save_every: int = 1,
        save_best: bool = True,
        best_loss: float = float("inf"),
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device
        self.scaler = scaler
        self.teacher_latent_fn = teacher_latent_fn
        self.save_dir = Path(save_dir)
        self.rank = rank
        self.world_size = world_size
        self.amp = amp
        self.grad_clip = grad_clip
        self.log_interval = log_interval
        self.save_every = save_every
        self.save_best = save_best
        self.best_loss = best_loss

    def run_epoch(self, loader: torch.utils.data.DataLoader, epoch: int, is_train: bool = True):
        self.model.train(mode=is_train)
        total_loss = 0.0
        total_samples = 0
        loss_parts: Dict[str, float] = {"cos": 0.0, "rnc": 0.0, "mse": 0.0}
        prefix = "Train" if is_train else "Val"

        for step, batch in enumerate(loader):
            chunk = batch["chunk"].to(self.device, non_blocking=True)
            pad_mask = batch["pad_mask"].to(self.device, non_blocking=True)
            teacher = self.teacher_latent_fn(batch).to(self.device, non_blocking=True)

            if is_train:
                self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.amp and self.device.type == "cuda"):
                with torch.set_grad_enabled(is_train):
                    preds = self.model(chunk, mask=pad_mask)
                    loss, sub = self.criterion(preds, teacher)

            if is_train:
                self.scaler.scale(loss).backward()
                if self.grad_clip and self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()

            batch_size = chunk.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            for k in loss_parts:
                loss_parts[k] += sub.get(k, 0.0) * batch_size

            if self.rank == 0 and (step + 1) % self.log_interval == 0:
                avg_loss = total_loss / max(total_samples, 1)
                cos = loss_parts["cos"] / max(total_samples, 1)
                rnc = loss_parts["rnc"] / max(total_samples, 1)
                print(f"  [Epoch {epoch}] step {step+1:05d} | {prefix} loss {avg_loss:.4f} | cos {cos:.3f} | rnc {rnc:.3f}")

        loss_tensor = torch.tensor(total_loss, device=self.device)
        count_tensor = torch.tensor(total_samples, device=self.device, dtype=torch.long)
        loss_tensor = _reduce_mean(loss_tensor, self.world_size)
        count_tensor = _reduce_mean(count_tensor.float(), self.world_size)
        part_avgs: Dict[str, float] = {}
        for k, v in loss_parts.items():
            t = torch.tensor(v, device=self.device)
            t = _reduce_mean(t, self.world_size)
            part_avgs[k] = (t / count_tensor).item()

        return (loss_tensor / count_tensor).item(), part_avgs

    def fit(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader],
        epochs: int,
        start_epoch: int = 0,
    ) -> None:
        if self.rank == 0:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(start_epoch, epochs):
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            start = time.time()
            if self.rank == 0:
                print(f"\n[Epoch {epoch+1}] start")
            train_loss, train_parts = self.run_epoch(train_loader, epoch + 1, is_train=True)
            val_loss, val_parts = (
                self.run_epoch(val_loader, epoch + 1, is_train=False) if val_loader is not None else (None, None)
            )
            elapsed = time.time() - start

            if self.scheduler is not None:
                self.scheduler.step()

            if self.rank == 0:
                msg = f"Epoch {epoch+1} done in {elapsed:.1f}s | train {train_loss:.4f}"
                msg += f" (cos {train_parts['cos']:.3f}, rnc {train_parts['rnc']:.3f}, mse {train_parts['mse']:.3f})"
                if val_loss is not None:
                    msg += (
                        f" | val {val_loss:.4f}"
                        f" (cos {val_parts['cos']:.3f}, rnc {val_parts['rnc']:.3f}, mse {val_parts['mse']:.3f})"
                    )
                print(msg)
                metric = val_loss if val_loss is not None else train_loss
                self._save_checkpoint(epoch + 1, metric)

    def _save_checkpoint(self, epoch: int, metric: float) -> None:
        state = {
            "model": self.model.module.state_dict() if hasattr(self.model, "module") else self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": epoch,
            "best_loss": self.best_loss,
        }

        if metric < self.best_loss and self.save_best:
            self.best_loss = metric
            torch.save(state, self.save_dir / "best.pt")
            print(f"New best saved: {metric:.4f}")

        if epoch % self.save_every == 0:
            torch.save(state, self.save_dir / f"epoch_{epoch:04d}.pt")
        torch.save(state, self.save_dir / "last.pt")
