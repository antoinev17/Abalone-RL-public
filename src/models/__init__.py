# Comment out or remove the problematic import
# from .neural_net import AbaloneNet

# Import what's actually available instead
from .neural_net import PolicyNetwork, ValueNetwork

__all__ = ['PolicyNetwork', 'ValueNetwork']
