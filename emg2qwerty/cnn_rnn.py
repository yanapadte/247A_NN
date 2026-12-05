from collections.abc import Sequence

import pytorch_lightning as pl
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torchmetrics import MetricCollection

from emg2qwerty.charset import charset
from emg2qwerty.lightning import TDSConvCTCModule
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    TDSConvEncoder,
)
from emg2qwerty.rnn import RNNEncoder


class CNNRNNCTCModule(TDSConvCTCModule):
    """TDS conv blocks for local features, then an LSTM/GRU for longer context."""

    def __init__(self, in_features: int, mlp_features: Sequence[int],
                 block_channels: Sequence[int], kernel_width: int,
                 hidden_size: int, num_layers: int, bidirectional: bool,
                 dropout: float, cell: str, optimizer: DictConfig,
                 lr_scheduler: DictConfig, decoder: DictConfig) -> None:
        pl.LightningModule.__init__(self)
        self.save_hyperparameters(dict(
            in_features=in_features, mlp_features=mlp_features,
            block_channels=block_channels, kernel_width=kernel_width,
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
            TDSConvEncoder(num_features=num_features,
                           block_channels=block_channels,
                           kernel_width=kernel_width),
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
