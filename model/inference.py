import torch

def translate_sentence(model, sentence, src_vocab, tgt_vocab, tokenizer, max_len=50, device=None):
    model.eval()

    tokens = ["<sos>"] + tokenizer(sentence) + ["<eos>"]
    src_ids = torch.tensor(
        [src_vocab.word2idx.get(t, src_vocab.word2idx["<unk>"]) for t in tokens],
        dtype=torch.long
    ).unsqueeze(0)

    if device:
        src_ids = src_ids.to(device)

    with torch.no_grad():
        enc_out, hidden, cell = model.encoder(src_ids)
        enc_out = model.enc2dec(enc_out)

        L = model.encoder.num_layers
        h = hidden.view(L, 2, 1, model.encoder.hidden_dim)
        c = cell.view(L, 2, 1, model.encoder.hidden_dim)
        hidden = model.enc2dec(torch.cat((h[:, 0], h[:, 1]), dim=2))
        cell = model.enc2dec(torch.cat((c[:, 0], c[:, 1]), dim=2))

        mask = model.create_mask(src_ids)

        tgt_ids = [tgt_vocab.word2idx["<sos>"]]

        for _ in range(max_len):
            inp = torch.tensor([tgt_ids[-1]]).to(src_ids.device)
            output, hidden, cell, _ = model.decoder(inp, hidden, cell, enc_out, mask)
            pred = output.argmax(1).item()
            tgt_ids.append(pred)
            if pred == tgt_vocab.word2idx["<eos>"]:
                break

    words = [tgt_vocab.idx2word[i] for i in tgt_ids[1:] if i != tgt_vocab.word2idx["<eos>"]]
    return " ".join(words), None, None
