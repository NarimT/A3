from flask import Flask, render_template, request
import torch

from model.model import Encoder, Decoder, Seq2Seq
from model.inference import translate_sentence
from preprocess.text import tokenize_kyrgyz

# ----------------------
# App setup
# ----------------------
app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------
# Load model ONCE
# ----------------------
CHECKPOINT_PATH = "best_model_general.pth"   # relative path

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

# rebuild vocab
class Vocab:
    pass

ky_vocab = Vocab()
en_vocab = Vocab()
ky_vocab.word2idx = checkpoint["ky_word2idx"]
ky_vocab.idx2word = checkpoint["ky_idx2word"]
en_vocab.word2idx = checkpoint["en_word2idx"]
en_vocab.idx2word = checkpoint["en_idx2word"]

cfg = checkpoint["config"]

encoder = Encoder(
    cfg["INPUT_DIM"],
    cfg["EMBED_DIM"],
    cfg["ENC_HIDDEN"],
    num_layers=cfg["NUM_LAYERS"],
    dropout=cfg["DROPOUT"]
)

decoder = Decoder(
    cfg["OUTPUT_DIM"],
    cfg["EMBED_DIM"],
    cfg["DEC_HIDDEN"],
    num_layers=cfg["NUM_LAYERS"],
    dropout=cfg["DROPOUT"]
)

model = Seq2Seq(
    encoder,
    decoder,
    enc_out_dim=2 * cfg["ENC_HIDDEN"],
    dec_hidden_dim=cfg["DEC_HIDDEN"],
    device=device
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully")

# ----------------------
# Routes
# ----------------------
@app.route("/", methods=["GET", "POST"])
def index():
    translation = ""
    source = ""

    if request.method == "POST":
        source = request.form["sentence"]
        translation, _, _ = translate_sentence(
            model,
            source,
            ky_vocab,
            en_vocab,
            tokenize_kyrgyz
        )

    return render_template("index.html", source=source, translation=translation)

# ----------------------
if __name__ == "__main__":
    app.run(debug=True)
