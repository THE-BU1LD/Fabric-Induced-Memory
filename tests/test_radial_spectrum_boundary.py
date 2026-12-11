"""Synthetic radial-spectrum regressions; no scientific evidence is generated."""
import pytest
import torch

from fim.analysis.spectral import radial_spectrum


def test_nyquist_corner_is_included_in_final_shell() -> None:
    # A 2x2 checkerboard has all its Fourier energy at the Nyquist corner.
    field = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32)
    result = radial_spectrum(field)
    assert result.shape == (1,)
    assert torch.allclose(result, torch.tensor([4.0]))


def test_single_pixel_is_a_nonempty_dc_shell() -> None:
    field = torch.tensor([[2.0]], dtype=torch.float32)
    assert torch.allclose(radial_spectrum(field), torch.tensor([4.0]))


def test_empty_spatial_shape_is_rejected() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        radial_spectrum(torch.empty((0, 2)))
