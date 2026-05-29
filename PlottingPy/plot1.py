import numpy as np
import matplotlib.pyplot as plt

def plot_sine_wave():
    """Plot a sine wave."""
    x = np.linspace(0, 2 * np.pi, 100)
    y = np.sin(x)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, label='sin(x)', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('sin(x)')
    plt.title('Sine Wave')
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == '__main__':
    plot_sine_wave()
