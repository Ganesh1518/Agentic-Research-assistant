import pytest

from src.mcp_server import safe_resolve


def test_valid_file_path():

    path = safe_resolve(
        "sample_paper.pdf"
    )

    assert path.name == (
        "sample_paper.pdf"
    )


def test_parent_directory_traversal_is_blocked():

    with pytest.raises(
        PermissionError
    ):
        safe_resolve(
            "../../.env"
        )


def test_absolute_path_is_blocked():

    with pytest.raises(
        PermissionError
    ):
        safe_resolve(
            "/etc/passwd"
        )


def test_nested_valid_path():

    path = safe_resolve(
        "subdir/example.pdf"
    )

    assert "local_papers" in str(path)
