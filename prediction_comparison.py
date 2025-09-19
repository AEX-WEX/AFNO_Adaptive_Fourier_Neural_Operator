# single_step_forecast_visualization.py
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
from main_withoutdataleakage import open_cube, build_tensor
import hyperparameters as hp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def create_forecast_plot(pred: np.ndarray, true: np.ndarray, save_path: str = None):
    var_info = {
        'shum': {'name': 'SHUM', 'cmap': 'viridis', 'unit': 'kg/kg'},
        'temp': {'name': 'TEMP', 'cmap': 'RdYlBu_r', 'unit': 'K'},
        'uwind': {'name': 'UWIND', 'cmap': 'RdBu_r', 'unit': 'm/s'},
        'vwind': {'name': 'VWIND', 'cmap': 'RdBu_r', 'unit': 'm/s'},
        'geo': {'name': 'GEO', 'cmap': 'terrain', 'unit': 'm²/s²'},
    }
    
    var_names = list(hp.VAR_MAP.keys())
    n_levels = len(hp.LEVELS)
    
    fig, axs = plt.subplots(len(var_names), n_levels * 2, figsize=(36, 15))
    fig.suptitle("Forecast vs Ground Truth (t=0)", fontsize=24, y=0.98)
    
    for var_idx, var_name in enumerate(var_names):
        config = var_info[var_name]
        for level_idx, level in enumerate(hp.LEVELS):
            ch = var_idx * n_levels + level_idx
            pred_data = pred[ch]
            true_data = true[ch]
            
            vmin, vmax = np.percentile(np.concatenate([pred_data.flatten(), true_data.flatten()]), [2, 98])
            
            col_pred = level_idx * 2
            col_true = level_idx * 2 + 1
            
            axs[var_idx, col_pred].imshow(pred_data, cmap=config['cmap'], vmin=vmin, vmax=vmax)
            axs[var_idx, col_pred].set_title(f"{config['name']} {level} Pred", fontsize=10)
            axs[var_idx, col_pred].axis('off')
            
            axs[var_idx, col_true].imshow(true_data, cmap=config['cmap'], vmin=vmin, vmax=vmax)
            axs[var_idx, col_true].set_title(f"{config['name']} {level} True", fontsize=10)
            axs[var_idx, col_true].axis('off')
    
    plt.tight_layout(rect=[0, 0.02, 0.98, 0.96])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved to {save_path}")
    
    plt.show()

def main():
    print("🔹 Loading data...")
    raw_data = {var: open_cube(var) for var in hp.VAR_MAP}
    input_cube = build_tensor(raw_data)  # Shape: (T, C, H, W)
    T, C, H, W = input_cube.shape
    
    # Prepare current frame (t=0) for input and prediction
    x_input = input_cube[-1]        # Current time step (t=0)
    y_true = input_cube[-1]         # Same frame for comparison (t=0)
    
    x_input = np.expand_dims(x_input, axis=0)  # Shape: (1, C, H, W)
    
    # Load model
    print("🔹 Loading trained model...")
    model_path = Path(hp.BASE_DIR) / "best_afno.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    from model import make_model
    model = make_model(C, H, W).to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint)
    model.eval()
    
    # Predict current frame (t=0) - this shows how well the model reconstructs the input
    print("🔁 Predicting t=0 (reconstruction)...")
    with torch.no_grad():
        x_tensor = torch.tensor(x_input).float().to(DEVICE)
        pred_tensor = model(x_tensor)
        pred_frame = pred_tensor[0].cpu().numpy()
    
    # Plot prediction vs actual
    print("🎨 Plotting...")
    save_path = Path(hp.BASE_DIR) / "forecast_t_zero.png"
    create_forecast_plot(pred_frame, y_true, save_path=str(save_path))
    
    print("✅ Done.")

if __name__ == "__main__":
    main()