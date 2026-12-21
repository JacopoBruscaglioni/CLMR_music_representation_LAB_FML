"""
train_clmr.py

Script principale per il pre-training Contrastive Self-Supervised (CLMR).
Addestra la ResNet-18 senza usare le etichette di genere musicale.
"""

import argparse
import os
import sys
import time

import torch
import torch.optim as optim
import torch.nn as nn
import torchaudio
from tqdm import tqdm

import csv 
import matplotlib.pyplot as plt

from src import (
    CLMRModel,
    NTXentLoss,
    get_clmr_dataloaders,
    get_device,
    save_checkpoint,
    AverageMeter,
)

class GPUAudioPipeline(nn.Module):
    """Esegue estrazione Mel ed aumentazioni batch direttamente sulla GPU."""
    def __init__(self, sample_rate=22050, n_fft=1024, hop_length=512, n_mels=64):
        super().__init__()
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(top_db=80.0)
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=12, iid_masks=True)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=20, iid_masks=True)

    def augment_batch(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
                    return x
        # 1. Random Gain (variazione ampiezza) sul batch in parallelo
        gains = (torch.rand(x.size(0), 1, 1, device=x.device) * 0.4) + 0.8  # [0.8, 1.2]
        x = x * gains

        # 2. Rumore Gaussiano leggero
        if self.training and torch.rand(1).item() > 0.5:
            noise = torch.randn_like(x) * 0.005
            x = x + noise

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [Batch, 1, Samples]
        x = self.augment_batch(x)
        mel = self.mel_transform(x)
        mel_db = self.amplitude_to_db(mel)

        # Standardizzazione Z-score per singolo campione (identica a spec_from_audio)
        mean = mel_db.mean(dim=(-2, -1), keepdim=True)
        std = mel_db.std(dim=(-2, -1), keepdim=True).clamp(min=1e-3)
        norm_mel = (mel_db - mean) / std

        if self.training:
            norm_mel = self.freq_mask(norm_mel)
            norm_mel = self.time_mask(norm_mel)

        return norm_mel

def parse_args():
    parser = argparse.ArgumentParser(
        description="Pre-training CLMR (Contrastive Learning of Musical Representations)"
    )
    # Percorsi

    parser.add_argument(
        "--samples_per_genre",
        type=int,
        default=None,
        help="Numero di tracce per genere per la stratificazione di FMA (es. 300). Se omesso, usa l'intero dataset.",
    )
    parser.add_argument(
        "--metadata_path",
        type=str,
        default="data/fma_metadata/tracks.csv",
        help="Percorso al file tracks.csv dei metadati di FMA.",
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/genres_original",
        help="Percorso della cartella contenente i file audio di GTZAN suddivisi per generi",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Cartella dove salvare i pesi del modello",
    )

    # Parametri di addestramento
    parser.add_argument("--val_split", type=float, default=0.2, help="Percentuale di dati per la validazione")
    parser.add_argument("--epochs", type=int, default=50, help="Numero di epoche di pre-training")
    parser.add_argument("--batch_size", type=int, default=32, help="Dimensione del batch")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate iniziale")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Regolarizzazione L2")
    parser.add_argument("--temperature", type=float, default=0.1, help="Parametro tau per NT-Xent")
    parser.add_argument("--pretrained", action="store_true", help="Inizializza con pesi ResNet-18 ImageNet")

    # Sistema
    parser.add_argument("--num_workers", type=int, default=0, help="Worker DataLoader (0 su Windows)")
    parser.add_argument("--seed", type=int, default=42, help="Seed di riproducibilità")

    return parser.parse_args()


def train_one_epoch(model, dataloader, criterion, optimizer, gpu_pipeline, device, epoch):
    model.train()
    gpu_pipeline.train()
    total_loss = 0.0
    for batch_idx, (view_1, view_2) in enumerate(dataloader):
        # 1. Spostamento asincrono non bloccante in VRAM
        view_1 = view_1.to(device, non_blocking=True)
        view_2 = view_2.to(device, non_blocking=True)

        # 2. Aumentazione ed estrazione Mel su GPU
        with torch.no_grad():
            feat_1 = gpu_pipeline(view_1)
            feat_2 = gpu_pipeline(view_2)


        # 3. Forward pass ResNet e calcolo loss
        optimizer.zero_grad()
        _, z_1 = model(feat_1)
        _, z_2 = model(feat_2)
        loss = criterion(z_1, z_2)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, gpu_pipeline, device):
    model.eval()
    gpu_pipeline.eval()
    total_loss = 0.0
    with torch.no_grad():
        for view_1, view_2 in dataloader:
            view_1 = view_1.to(device, non_blocking=True)
            view_2 = view_2.to(device, non_blocking=True)

            feat_1 = gpu_pipeline(view_1)
            feat_2 = gpu_pipeline(view_2)

            _, z_1 = model(feat_1)
            _, z_2 = model(feat_2)

            loss = criterion(z_1, z_2)
            total_loss += loss.item()

    return total_loss / len(dataloader)

def main():
    args = parse_args()
    device = get_device()

    print("\n" + "=" * 60)
    print(" AVVIO PRE-TRAINING CLMR (SELF-SUPERVISED)")
    print(f" Dataset:       {args.data_dir}")
    print(f" Epoche:        {args.epochs}")
    print(f" Batch size:    {args.batch_size}")
    print(f" Val split:     {args.val_split}")
    print(f" Temperatura:   {args.temperature}")
    print(f" Learning rate: {args.lr}")
    print(f" Pretrained:    {args.pretrained}")
    print("=" * 60 + "\n")

    # Carica DataLoader
    try:
        train_loader, val_loader = get_clmr_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            val_split=args.val_split,
            samples_per_genre=args.samples_per_genre,
            metadata_path=args.metadata_path,
        )
        print(f"[Dataset] Batch train/epoca: {len(train_loader)} | Batch val: {len(val_loader)}")
    except FileNotFoundError as e:
        print(f"\n[ERRORE] {e}")
        print("I file audio non sono ancora presenti nella cartella data/.")
        sys.exit(1)

    gpu_pipeline = GPUAudioPipeline().to(device)
    # Inizializza modello, loss e ottimizzatore
    model = CLMRModel(pretrained_backbone=args.pretrained).to(device)
    criterion = NTXentLoss(temperature=args.temperature).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_loss = float("inf")
    start_time = time.time()

    train_losses = []
    val_losses = []
    best_epoch = 0
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)




    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, gpu_pipeline, device, epoch)
        val_loss = validate(model, val_loader, criterion, gpu_pipeline, device)
        scheduler.step()

        elapsed = time.time() - epoch_start
        print(
            f"Epoca [{epoch:03d}/{args.epochs:03d}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f} | "
            f"Tempo: {elapsed:.1f}s"
        )


        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Salva se la validation loss migliora
        if val_loss < best_val_loss:
            best_epoch = epoch
            best_val_loss = val_loss
            save_checkpoint(
                state_dict={
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                },
                checkpoint_dir=args.checkpoint_dir,
                filename="clmr_best_backbone.pt",
            )
############################################################ save plot
    epochs_range = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, train_losses, label="Train Loss (NT-Xent)", linewidth=2, color="#1f77b4")
    plt.plot(epochs_range, val_losses, label="Validation Loss (NT-Xent)", linewidth=2, color="#ff7f0e")
    plt.axvline(best_epoch, color="green", linestyle="--", alpha=0.7, label=f"Best Checkpoint (Epoca {best_epoch})")
    plt.scatter([best_epoch], [best_val_loss], color="green", zorder=5)

    plt.title("Pre-training CLMR: Train Loss vs Validation Loss", fontsize=14, fontweight="bold")
    plt.xlabel("Epoca", fontsize=12)
    plt.ylabel("NT-Xent Loss", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=10)

    plot_path = os.path.join(reports_dir, "clmr_pretrain_loss_curve.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[Report] Grafico salvato in: {plot_path}")
##################################################################################### save csv
    csv_path = os.path.join("reports", "clmr_pretrain_history.csv")
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss"])
        for ep, (tr_l, va_l) in enumerate(zip(train_losses, val_losses), start=1):
            writer.writerow([ep, tr_l, va_l])
    print(f"[CSV] Storico delle loss salvato in: {csv_path}")

    tot_min = (time.time() - start_time) / 60
    print("\n" + "=" * 60)
    print(f" Pre-training completato in {tot_min:.2f} minuti!")
    print(f" Miglior Val Loss: {best_val_loss:.4f}")
    print(" Pesi salvati in: checkpoints/clmr_best_backbone.pt")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()