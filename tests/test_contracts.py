import numpy as np
import pytest

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.validation import ImageContractError, validate_image_array


def test_valid_rgb_image_and_stage_result() -> None:
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    validate_image_array(image)
    result = StageResult(
        image=image,
        status=StageStatus.SUCCESS,
        method=StageMethod.CLASSICAL,
    )
    assert result.image is image


def test_wrong_dtype_is_rejected() -> None:
    with pytest.raises(ImageContractError, match="uint8"):
        validate_image_array(np.zeros((4, 5), dtype=np.float32))


def test_success_without_image_is_rejected() -> None:
    with pytest.raises(ValueError, match="must contain an image"):
        StageResult(
            image=None,
            status=StageStatus.SUCCESS,
            method=StageMethod.CLASSICAL,
        )


def test_failed_result_can_omit_image() -> None:
    result = StageResult(
        image=None,
        status=StageStatus.FAILED,
        method=StageMethod.CLASSICAL,
        warnings=["synthetic test failure"],
    )
    assert result.image is None

