from collections import OrderedDict


def build_citation(
    document: dict,
) -> str:

    metadata = document["metadata"]

    title = metadata.get(
        "title",
        "Unknown source",
    )

    source_type = (
        metadata.get("source_type")
        or metadata.get("source")
        or "Unknown"
    )

    details = [source_type]

    year = metadata.get("year")

    if year and year > 0:
        details.append(str(year))

    page = metadata.get("page")

    if page and page > 0:
        details.append(f"p. {page}")

    citation = f"{title} ({', '.join(details)})"

    url = metadata.get("url")

    if url:
        citation += f" — {url}"

    return citation


def build_reference_list(
    documents: list[dict],
) -> list[str]:

    unique = OrderedDict()

    for document in documents:

        document_id = document[
            "metadata"
        ].get("document_id")

        if document_id not in unique:
            unique[document_id] = build_citation(
                document
            )

    return list(unique.values())
