# -*- coding: utf-8 -*-
"""
Created on Wed May 21 13:08:41 2025

@author: Fur
"""

# model.py
import torch
from physicsnemo.models.afno import AFNO
import hyperparameters as hp

def make_model(C, H, W):
    return AFNO(
        inp_shape=(H, W),
        in_channels=C,
        out_channels=C,
        patch_size=list(hp.PAD_PATCH),
        embed_dim=hp.EMBED_DIM,
        depth=hp.DEPTH,
        mlp_ratio=hp.MLP_RATIO,
        drop_rate=0.2,
        num_blocks=4,
        sparsity_threshold=0.01,
        hard_thresholding_fraction=1.0
    )

def train_loop(model, tr_loader, va_loader, device, save_path):
    crit = torch.nn.SmoothL1Loss()
    opt = torch.optim.AdamW(model.parameters(), lr=hp.LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5, patience=  20)
    best_val = float("inf")
    #patience_counter = 0

    print(f"\n🔹 Training up to {hp.EPOCHS} epochs …")

    for epoch in range(1, hp.EPOCHS + 1):
        model.train()
        tr_loss = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            preds = model(xb)
            loss = crit(preds, yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item()
        tr_loss /= len(tr_loader)

        model.eval()
        va_loss = 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                va_loss += crit(preds, yb).item()
        va_loss /= len(va_loader)
        sched.step(va_loss)

        print(f"Epoch {epoch:02d} | Train {tr_loss:.4f} | Val {va_loss:.4f}")

        #if va_loss < best_val:
           # best_val = va_loss
            #patience_counter = 0
           # torch.save(model.state_dict(), save_path)
       # else:
            #patience_counter += 1
            #if patience_counter >= hp.PATIENCE:
               # print("⏹️ Early stopping triggered.")
              #  break
