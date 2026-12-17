import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from nnsvs.util import run_packed_rnn


def test_run_packed_rnn_matches_packed() -> None:
    torch.manual_seed(0)
    lstm = torch.nn.LSTM(3, 4, 2, batch_first=True, bidirectional=True)
    x = torch.randn(3, 7, 3)
    lengths = torch.tensor([7, 5, 2])
    ref, _ = lstm(pack_padded_sequence(x, lengths, batch_first=True))
    ref, _ = pad_packed_sequence(ref, batch_first=True, total_length=9)
    out = run_packed_rnn(lstm, x, lengths, total_length=9)
    assert out.shape == ref.shape == (3, 9, 8)
    assert torch.allclose(out, ref, atol=1e-6)
    # equal lengths take the packed path
    out = run_packed_rnn(lstm, x, [7, 7, 7])
    assert out.shape == (3, 7, 8)
