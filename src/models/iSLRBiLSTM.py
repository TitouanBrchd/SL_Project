from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class ISLRBiLSTM(nn.Module):

    def __init__(self, dropout_prob:float, input_size=1070, hidden_size=256, num_classes=2731):
        """Initialize BiLSTM model: linear projection -> BiLSTM -> classification."""
        super(ISLRBiLSTM, self).__init__()

        # Linear projection : [1070] -> [256]
        self.linear_projection = nn.Linear(in_features=input_size, out_features=hidden_size)
        
        # Bi-LSTM : [256] -> [512]
        self.lstm = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True, bidirectional=True)
        
        # Final classification : [512] -> [2731]
        self.classification = nn.Linear(in_features=hidden_size*2, out_features=num_classes)

        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, x, lengths):
        """Forward pass with mean pooling over sequence length."""
        # Flatten x
        # [batch_size, max_seq_len, 535, 2] -> [batch_size, max_seq_len, 1070]  shape
        batch_size, max_seq_len = x.shape[:2]
        x = x.view(batch_size, max_seq_len, -1)

        # [batch_size, max_seq_len, 1070] -> [batch_size, max_seq_len, 256] 
        x = self.linear_projection(x)
        
        # packing (because the data have been padded)
        #  .cpu() is needed because the lengths need to be on the RAM
        packed_x = pack_padded_sequence(input=x, lengths=lengths.cpu(), batch_first=True, enforce_sorted=False)

        # Don't care about hidden states
        x_packed_out, _ = self.lstm(packed_x)

        # Unpacking : -> [batch_size, max_seq_len, 512] 
        out, _ = pad_packed_sequence(x_packed_out, batch_first=True)
        
        # Mean pooling : [batch_size, 512] (but not taking into account the 0.0 padding)
        out_sum = out.sum(dim=1)
        out_mean = out_sum / lengths.unsqueeze(1).float()

        out_mean = self.dropout(out_mean)
        
        # Final classification
        return self.classification(out_mean)
