from collections.abc import Sequence

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torchmetrics import MetricCollection

from emg2qwerty.charset import charset
from emg2qwerty.lightning import TDSConvCTCModule
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import MultiBandRotationInvariantMLP, SpectrogramNorm


class RNNEncoder(nn.Module):
    """LSTM or GRU over time. Input and output are (T, N, features)."""

    def __init__(self, num_features, hidden_size=256, num_layers=2,
                 bidirectional=True, dropout=0.2, cell="lstm"):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell.lower()]
        self.rnn = rnn_cls(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.out_features = hidden_size * (2 if bidirectional else 1)

    def forward(self, x):
        x = x.contiguous()
        try:
            out, _ = self.rnn(x)
        except RuntimeError as e:
            # cuDNN can reject very long sequences (test runs on a whole
            # session at once); fall back to PyTorch's own RNN kernel.
            if "cuDNN" not in str(e) and "CUDNN" not in str(e):
                raise
            with torch.backends.cudnn.flags(enabled=False):
                out, _ = self.rnn(x)
        return out


class RNNCTCModule(TDSConvCTCModule):
    """Same training/eval logic as the baseline; only the model differs."""

    def __init__(self, in_features: int, mlp_features: Sequence[int],
                 hidden_size: int, num_layers: int, bidirectional: bool,
                 dropout: float, cell: str, optimizer: DictConfig,
                 lr_scheduler: DictConfig, decoder: DictConfig) -> None:
        pl.LightningModule.__init__(self)  # skip the TDS model's init
        self.save_hyperparameters(dict(
            in_features=in_features, mlp_features=mlp_features,
            hidden_size=hidden_size, num_layers=num_layers,
            bidirectional=bidirectional, dropout=dropout, cell=cell,
            optimizer=optimizer, lr_scheduler=lr_scheduler, decoder=decoder,
        ))

        num_features = self.NUM_BANDS * mlp_features[-1]
        encoder = RNNEncoder(num_features, hidden_size, num_layers,
                             bidirectional, dropout, cell)

        self.model = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),
            encoder,
            nn.Linear(encoder.out_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict({
            f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
            for phase in ["train", "val", "test"]
        })
