from __future__ import annotations

import os
from pathlib import Path

import pymupdf
from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    "AcademicResearchTools"
)


BASE_DIR = (
    Path(
        os.environ.get(
            "LOCAL_PAPERS_DIR",
            "./local_papers",
        )
    )
    .resolve()
)


ALLOWED_EXTENSIONS = {
    ".pdf",
    ".txt",
}


MAX_RETURN_CHARS = 100_000


def safe_resolve(
    file_name: str,
) -> Path:

    if not file_name:
        raise ValueError(
            "file_name cannot be empty."
        )

    # Prevent absolute path input.
    candidate_input = Path(
        file_name
    )

    if candidate_input.is_absolute():
        raise PermissionError(
            "Absolute paths are not allowed."
        )

    candidate = (
        BASE_DIR / candidate_input
    ).resolve()

    # Correct containment check.
    try:
        candidate.relative_to(
            BASE_DIR
        )
    except ValueError as exc:
        raise PermissionError(
            "Access outside local paper "
            "directory is not allowed."
        ) from exc

    return candidate


def read_pdf(
    path: Path,
) -> str:

    document = pymupdf.open(
        str(path)
    )

    pages = []

    try:

        for page_number in range(
            document.page_count
        ):

            page = document.load_page(
                page_number
            )

            text = page.get_text(
                "text",
                sort=True,
            )

            if text.strip():

                pages.append(
                    (
                        f"[Page "
                        f"{page_number + 1}]\n"
                        f"{text.strip()}"
                    )
                )

    finally:
        document.close()

    return "\n\n".join(
        pages
    )


def read_text(
    path: Path,
) -> str:

    return path.read_text(
        encoding="utf-8"
    )


@mcp.tool()
def read_local_paper(
    file_name: str,
) -> str:
    """
    Read an authorized local .pdf or .txt
    research document.

    The model supplies only a relative
    filename, never an arbitrary path.
    """

    try:
        path = safe_resolve(
            file_name
        )
    except (
        ValueError,
        PermissionError,
    ) as exc:

        return (
            f"Security error: {exc}"
        )

    if not path.exists():
        return (
            f"File '{file_name}' "
            "was not found."
        )

    if not path.is_file():
        return (
            "Requested path is not a file."
        )

    if (
        path.suffix.lower()
        not in ALLOWED_EXTENSIONS
    ):
        return (
            "Unsupported file format. "
            "Only PDF and TXT are allowed."
        )

    # File size limit.
    max_bytes = (
        30 * 1024 * 1024
    )

    if path.stat().st_size > max_bytes:
        return (
            "File exceeds the maximum "
            "allowed size."
        )

    try:

        if path.suffix.lower() == ".pdf":
            text = read_pdf(path)
        else:
            text = read_text(path)

    except Exception as exc:

        return (
            f"Unable to read document: "
            f"{exc}"
        )

    if len(text) > MAX_RETURN_CHARS:

        text = (
            text[:MAX_RETURN_CHARS]
            + "\n\n[OUTPUT TRUNCATED]"
        )

    return text


if __name__ == "__main__":
    mcp.run()
