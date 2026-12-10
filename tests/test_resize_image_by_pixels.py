import pytest
import torch

from .test_plugin_imports import load_plugin_module


@pytest.fixture(scope="module")
def resize_node():
    plugin = load_plugin_module()
    node_id = "ResizeImageByPixels|Mie"
    assert "Resize Image by Pixels" in plugin.NODE_DISPLAY_NAME_MAPPINGS[node_id]
    node = plugin.NODE_CLASS_MAPPINGS[node_id]()
    schema = node.INPUT_TYPES()
    inputs = schema["required"]
    assert inputs["max_megapixels"][0] == "FLOAT"
    assert inputs["max_megapixels"][1]["default"] == 1.0
    modes, settings = schema["optional"]["resize_mode"]
    assert modes == ["crop", "stretch", "pad"]
    assert settings["default"] == "crop"
    return getattr(node, node.FUNCTION)


@pytest.mark.parametrize(
    ("source_size", "max_megapixels", "multiple", "target_size"),
    [
        ((1920, 1080), 1, 64, (1280, 704)),
        ((320, 180), 0.03, 32, (224, 128)),
        ((180, 320), 0.03, 32, (128, 224)),
        ((120, 80), 0.0024, 1, (60, 40)),
        ((150, 90), 0, 32, (128, 64)),
        ((128, 64), 0.008192, 64, (128, 64)),
        ((512, 1), 0.016384, 64, (256, 64)),
        ((1, 512), 0.016384, 64, (64, 256)),
        ((16, 24), 0.004096, 64, (64, 64)),
    ],
)
def test_resize_outputs_aligned_batch_within_budget(
    resize_node, source_size, max_megapixels, multiple, target_size
):
    source_width, source_height = source_size
    image = torch.zeros((2, source_height, source_width, 3), dtype=torch.float16)
    image[1].fill_(1)

    result, width, height = resize_node(image, max_megapixels=max_megapixels, multiple=multiple)

    assert (width, height) == target_size
    assert result.shape == (2, height, width, 3)
    assert width % multiple == height % multiple == 0
    assert max_megapixels == 0 or width * height <= max_megapixels * 1_000_000
    assert result.dtype == image.dtype
    assert result.device == image.device
    torch.testing.assert_close(result[0], torch.zeros_like(result[0]))
    torch.testing.assert_close(result[1], torch.ones_like(result[1]))
    if target_size == source_size:
        assert result is image


@pytest.mark.parametrize(("max_megapixels", "multiple", "minimum"), [
    (0.004095, 64, "0.004096"),
    (0.0000001, 1, "0.000001"),
])
def test_resize_reports_impossible_pixel_budget(resize_node, max_megapixels, multiple, minimum):
    with pytest.raises(ValueError, match=minimum):
        resize_node(torch.zeros((1, 64, 64, 3)), max_megapixels, multiple)


@pytest.mark.parametrize("portrait", [False, True])
def test_resize_modes_handle_the_same_alignment_differently(resize_node, portrait):
    image = torch.ones((1, 64, 96, 3), dtype=torch.float32)
    image[:, :, :16] = 0.25
    image[:, :, -16:] = 0.75
    if portrait:
        image = image.transpose(1, 2)

    cropped, crop_width, crop_height = resize_node(image, 0.005, 64)
    stretched, stretch_width, stretch_height = resize_node(image, 0.005, 64, "stretch")
    padded, pad_width, pad_height = resize_node(image, 0.005, 64, "pad")

    assert (crop_width, crop_height) == (stretch_width, stretch_height) == (pad_width, pad_height) == (64, 64)
    assert cropped.shape == stretched.shape == padded.shape == (1, 64, 64, 3)
    torch.testing.assert_close(cropped, torch.ones_like(cropped))
    if portrait:
        stretched = stretched.transpose(1, 2)
        padded = padded.transpose(1, 2)

    assert stretched[0, 0, 0, 0] == 0.25
    assert stretched[0, 0, -1, 0] == 0.75
    assert torch.count_nonzero(padded[:, :10]) == 0
    assert torch.count_nonzero(padded[:, 53:]) == 0
    assert torch.all(padded[:, 10:53] > 0)
