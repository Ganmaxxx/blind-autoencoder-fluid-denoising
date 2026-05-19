import os
import random
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from matplotlib import pyplot as plt

from dataset import FluidDataset
from models.attention_ae import autoencoder_attention_n

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

def train_model(config):

    vector_number = config['vector_number']
    
    save_path = os.path.join(config['output_dir'], f"{config['model_type']}_vec{vector_number}")
    model_save_path = os.path.join(save_path, 'models')
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(model_save_path, exist_ok=True)

    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config['seed'])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    try:
        dataset = FluidDataset(config['npy_path'])
    except Exception as e:
        print(f"ERREUR lors du chargement des données ({config['npy_path']}) : {e}")
        return

    train_loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)

    fixed_img_tensor, _ = dataset[0]
    fixed_show_data = fixed_img_tensor.unsqueeze(0).to(device)
    max_val = getattr(dataset, 'max_val', 1.0) 

    model = autoencoder_attention_n(config['h_img'], config['w_img'], vector_number).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
    criterion = nn.L1Loss() 

    train_loss_list = []

    for epoch in range(config['n_epochs']):
        model.train()
        epoch_loss = 0.0

        for inputs, targets in train_loader:
            inputs, targets = inputs.float().to(device), targets.float().to(device)

            optimizer.zero_grad()
            _, outputs = model(inputs)

            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)
        train_loss_list.append(epoch_loss)

        if (epoch + 1) % config['print_interval'] == 0:
            print(f"Epoch [{epoch+1:03d}/{config['n_epochs']}] | Loss L1: {epoch_loss:.6f}")

        if (epoch + 1) % config['plot_interval'] == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                _, reconstruction = model(fixed_show_data)

                img_in = fixed_show_data[0][0].cpu().numpy() * max_val
                img_out = reconstruction[0][0].cpu().numpy() * max_val

                plt.figure(figsize=(8, 4))
                
                plt.subplot(1, 2, 1)
                plt.title("Originale")
                plt.imshow(img_in, cmap='jet')
                plt.colorbar()
                plt.axis('off')

                plt.subplot(1, 2, 2)
                plt.title(f"Reconstruction (Ep {epoch+1})")
                plt.imshow(img_out, cmap='jet')
                plt.colorbar()
                plt.axis('off')

                plt.suptitle(f"Modèle: {config['model_type']} | Vecteur: {vector_number}")
                plt.tight_layout()
                plt.savefig(os.path.join(save_path, f'epoch_{epoch+1}.png'), dpi=150)
                plt.close()
            model.train()

        if (epoch + 1) % config['save_interval'] == 0:
            filename = f"{config['model_type']}_vec{vector_number}_ep{epoch+1}.pth"
            torch.save(model, os.path.join(model_save_path, filename))
            np.save(os.path.join(save_path, 'train_loss.npy'), np.array(train_loss_list))

    plt.figure()
    plt.plot(train_loss_list, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (L1)')
    plt.yscale('log')
    plt.legend()
    plt.title(f"Convergence - Vector {vector_number}")
    plt.savefig(os.path.join(save_path, 'loss_curve.png'), dpi=300)
    plt.close()


if __name__ == "__main__":
    
    global_config = {
        'npy_path': "data/data.npy",
        'output_dir': "output_data",
        'model_type': "autoencoder_attention",
        
        'h_img': 256,
        'w_img': 256,
        
        'n_epochs': 50,
        'batch_size': 64,
        'seed': 2034,
        
        'print_interval': 1,
        'plot_interval': 5,
        'save_interval': 50
    }

    vector_sizes = [128, 256, 512]
    
    for v_size in vector_sizes:
        current_config = global_config.copy()
        current_config['vector_number'] = v_size
        
        train_model(current_config)