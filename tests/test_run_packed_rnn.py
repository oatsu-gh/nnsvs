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


def test_run_unpacked_lstm_matches_packed() -> None:
    from nnsvs.util import run_unpacked_lstm

    torch.manual_seed(0)
    for bidirectional, num_layers in [(True, 2), (False, 2), (True, 1)]:
        lstm = torch.nn.LSTM(
            5, 6, num_layers, batch_first=True, bidirectional=bidirectional
        )
        x = torch.randn(4, 8, 5, requires_grad=True)
        inputs = [*lstm.parameters(), x]
        for lengths in [[8, 6, 3, 1], [5, 7, 2, 7], [8, 8, 8, 8]]:
            sort = lengths == sorted(lengths, reverse=True)
            packed = pack_padded_sequence(
                x, torch.tensor(lengths), batch_first=True, enforce_sorted=sort
            )
            ref, _ = pad_packed_sequence(lstm(packed)[0], True, total_length=10)
            out = run_unpacked_lstm(lstm, x, lengths, total_length=10)
            assert out.shape == ref.shape
            assert torch.allclose(out, ref, atol=1e-6)
            w = torch.randn_like(ref)
            g_ref = torch.autograd.grad((ref * w).sum(), inputs)
            g_out = torch.autograd.grad((out * w).sum(), inputs)
            for a, b in zip(g_out, g_ref, strict=True):
                assert torch.allclose(a, b, atol=1e-5)
