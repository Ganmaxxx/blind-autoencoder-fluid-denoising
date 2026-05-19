import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()

data = filedialog.askopenfilename(title="Fichier NPY", filetypes=[("NumPy", "*.npy")])
loss = np.load(data)

window_size = 30
smoothed_loss = pd.Series(loss).rolling(window=window_size, min_periods=1).mean().values

diff_loss = np.diff(smoothed_loss)
diff_loss = np.insert(diff_loss, 0, 0)

neg_peak_idx = np.argmin(diff_loss)
after_peak = diff_loss[neg_peak_idx:]
stop_idx_relative = np.argmax(after_peak > 0)
stop_epoch = neg_peak_idx + stop_idx_relative + 1

print(f"Stop point epoch {stop_epoch}")

epochs = np.arange(1, len(loss) + 1)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)


ax1.plot(epochs, loss, color='black')
ax1.set_ylabel('Training loss')
ax1.axvline(x=stop_epoch, color='black', linestyle='--')
ax1.set_xscale('log')


ax1.text(stop_epoch, ax1.get_ylim()[1], f' Epoch: {stop_epoch}', 
         verticalalignment='bottom', horizontalalignment='left', 
         color='red', fontweight='bold')

# Graphique 2
ax2.plot(epochs, diff_loss, color='darkblue')
ax2.set_ylabel('The 1st order diff of train loss')
ax2.set_xlabel('Epoch')
ax2.axvline(x=stop_epoch, color='black', linestyle='--')
ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
ax2.set_xscale('log')

fig.text(0.5, 0.95, 'Stop point', ha='center', va='top', fontsize=12, fontweight='bold', color='black')
fig.patches.append(plt.arrow(0.5, 0.91, 0, -0.04, transform=fig.transFigure, color='red', width=0.01, head_width=0.03))

plt.tight_layout(rect=[0, 0, 1, 0.9])
plt.show()