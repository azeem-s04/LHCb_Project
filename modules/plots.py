#%% Preamble
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, FixedLocator, AutoMinorLocator

#%% Measurement comparison

def measurement_comparison(data, data_errors, labels, expected, expected_error,
                           expected_label, x_label, y_label, values=False,
                           major_ticks=None, minor_ticks=None, save_plot=None,
                           label_position=0.98):
    
    fig, ax = plt.subplots(figsize=(9, 4))
    
    y_positions = np.arange(len(data), 0, -1) # vertical position of value
    
    # Measurements
    ax.errorbar(data, y_positions, xerr=data_errors, fmt='o', capsize=4,
                markersize=6, color='black')
    
    if expected is not None:
        # Expected value
        ax.axvline(expected, color='red', ls='--', label=expected_label)
    
    if expected_label is not None:
        ax.text(expected, label_position, expected_label, rotation=-90, color='red',
                ha='left', va='top', transform=ax.get_xaxis_transform())
    
    if expected_error is not None:
        ax.axvspan(expected - expected_error, expected + expected_error,
                 color='gray', alpha=0.15)
    
    # Axis formatting
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    
    if major_ticks is not None: # places user-defined major ticks
        ax.xaxis.set_major_locator(FixedLocator(major_ticks))
        ax.set_xlim(min(major_ticks) - 0.05, max(major_ticks) + 0.05)
        
    if minor_ticks is not None: # places X-many minor ticks between major ticks
        ax.xaxis.set_minor_locator(AutoMinorLocator(minor_ticks + 1))
    
    # Numerical values (on right if values=True)
    if values:
        for y, data, data_errors in zip(y_positions, data, data_errors):
            
            ax.annotate(
               f'{data:.3f} ± {data_errors:.3f}',
               xy=(1.02, y),
               xycoords=('axes fraction', 'data'),
               va='center',
               ha='left'
               )
            
        fig.subplots_adjust(right=0.75)
    
    #ax.legend()
    plt.tight_layout()
    
    if save_plot is not None: # save plot
        fig.savefig(save_plot, bbox_inches='tight', format='svg')
    
    plt.show()
    
