import torch
import torch.nn as nn

# ---------------- Encoder ----------------
class Encoder(nn.Module):
    def __init__(self, input_dim, embed_dim, hidden_dim, num_layers=1, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(input_dim, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.lstm(embedded)
        return outputs, hidden, cell


# ---------------- General Attention ----------------
class GeneralAttention(nn.Module):
    def forward(self, s, H, mask=None):
        scores = torch.bmm(s.unsqueeze(1), H.transpose(1, 2)).squeeze(1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        alpha = torch.softmax(scores, dim=1)
        context = torch.bmm(alpha.unsqueeze(1), H).squeeze(1)
        return context, alpha


# ---------------- Decoder ----------------
class Decoder(nn.Module):
    def __init__(self, output_dim, embed_dim, hidden_dim, num_layers=1, dropout=0.3):
        super().__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(output_dim, embed_dim, padding_idx=0)
        self.attention = GeneralAttention()

        self.lstm = nn.LSTM(
            embed_dim + hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, cell, encoder_outputs, mask):
        embedded = self.dropout(self.embedding(input_token)).unsqueeze(1)
        s = hidden[-1]
        context, alpha = self.attention(s, encoder_outputs, mask)
        lstm_input = torch.cat((embedded, context.unsqueeze(1)), dim=2)
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        output = output.squeeze(1)
        prediction = self.fc(torch.cat((output, context), dim=1))
        return prediction, hidden, cell, alpha


# ---------------- Seq2Seq ----------------
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, enc_out_dim, dec_hidden_dim, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.enc2dec = nn.Linear(enc_out_dim, dec_hidden_dim)

    def create_mask(self, src):
        return (src != 0)

    def forward(self, src, tgt, teacher_forcing_ratio=0.0):
        batch_size, tgt_len = tgt.shape
        vocab_size = self.decoder.output_dim
        outputs = torch.zeros(batch_size, tgt_len, vocab_size).to(self.device)

        enc_out, hidden, cell = self.encoder(src)
        enc_out = self.enc2dec(enc_out)

        L = self.encoder.num_layers
        h = hidden.view(L, 2, batch_size, self.encoder.hidden_dim)
        c = cell.view(L, 2, batch_size, self.encoder.hidden_dim)
        hidden = self.enc2dec(torch.cat((h[:, 0], h[:, 1]), dim=2))
        cell = self.enc2dec(torch.cat((c[:, 0], c[:, 1]), dim=2))

        mask = self.create_mask(src)
        input_token = tgt[:, 0]

        for t in range(1, tgt_len):
            output, hidden, cell, _ = self.decoder(input_token, hidden, cell, enc_out, mask)
            outputs[:, t] = output
            input_token = output.argmax(1)

        return outputs
