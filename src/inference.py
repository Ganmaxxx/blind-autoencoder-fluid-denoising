import torch
import numpy as np
from torch.utils.data import DataLoader
from data_set import AirRamDataset
import os
import tkinter as tk
from tkinter import filedialog

def generate_processed_data(npy_input_path, model_path, npy_output_path, batch_size=64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    dataset = AirRamDataset(npy_input_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    model = torch.load(model_path, map_location=device, weights_only=False)
    model = model.to(device)
    model.eval()
    
    processed_batches = []
    
    with torch.no_grad():
        for inputs, _ in dataloader:
            inputs = inputs.float().to(device)
            
            _, outputs = model(inputs)
            
            outputs_np = outputs.cpu().numpy()
            outputs_np = outputs_np * dataset.max_val
            outputs_np = np.squeeze(outputs_np, axis=1)
            
            processed_batches.append(outputs_np)
            
    final_processed_array = np.concatenate(processed_batches, axis=0)
    
    output_dir = os.path.dirname(npy_output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    np.save(npy_output_path, final_processed_array)

if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()

    NPY_BRUT_PATH = filedialog.askopenfilename(
        title="Select raw data (.npy)",
        filetypes=[("NumPy Files", "*.npy")]
    )
    
    if not NPY_BRUT_PATH:
        exit()

    MODEL_PTH_PATH = filedialog.askopenfilename(
        title="Select trained model (.pth)",
        filetypes=[("PyTorch Model", "*.pth")]
    )
    
    if not MODEL_PTH_PATH:
        exit()

    NPY_TRAITE_PATH = filedialog.asksaveasfilename(
        title="Save processed data",
        defaultextension=".npy",
        filetypes=[("NumPy Files", "*.npy")]
    )
    
    if not NPY_TRAITE_PATH:
        exit()
        
    generate_processed_data(NPY_BRUT_PATH, MODEL_PTH_PATH, NPY_TRAITE_PATH)