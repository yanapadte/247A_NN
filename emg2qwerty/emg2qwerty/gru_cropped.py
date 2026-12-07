from torch import nn

from emg2qwerty.charset import charset
from emg2qwerty.lightning import TDSConvCTCModule
from emg2qwerty.modules import (
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
)


class GRUEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
            bidirectional=False,
        )

    def forward(self, inputs):
        outputs, _ = self.gru(inputs)
        return outputs[112:-12]


class GRUCroppedCTCModule(TDSConvCTCModule):
    def __init__(
        self,
        in_features,
        mlp_features,
        optimizer,
        lr_scheduler,
        decoder,
        hidden_size=384,
        num_layers=2,
        block_channels=(24, 24, 24, 24),
        kernel_width=32,
    ):
        super().__init__(
            in_features=in_features,
            mlp_features=mlp_features,
            block_channels=block_channels,
            kernel_width=kernel_width,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            decoder=decoder,
        )
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        self.model = nn.Sequential(
            SpectrogramNorm(
                channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS
            ),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),
            GRUEncoder(
                input_size=num_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
            ),
            nn.Linear(hidden_size, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )
