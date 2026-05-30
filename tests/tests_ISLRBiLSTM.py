import unittest
from models.iSLRBiLSTM import ISLRBiLSTM
import torch

class TestISLRBiLSTM(unittest.TestCase):
    def test_instanciation(self):
        """Test model instantiation and forward pass output shape."""
        """
        batch_size = 4
        max_seq_len = 30
        nb_points = 535
        nb_coords = 2
        """
        
        input_data = torch.randn(4, 30, 535, 2)
        input_lengths = torch.tensor([30,20,25,10])

        model = ISLRBiLSTM()

        output = model.forward(input_data, input_lengths)

        assert output.shape == torch.Size([4, 2731])