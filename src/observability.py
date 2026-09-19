import logging
import time
import uuid

logger = logging.getLogger(
    "research_assistant"
)


def new_request_id() -> str:
    return str(uuid.uuid4())


class Timer:

    def __init__(
        self,
        operation: str,
    ):
        self.operation = operation

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        duration = (
            time.perf_counter()
            - self.start
        )

        logger.info(
            "%s completed in %.3fs",
            self.operation,
            duration,
        )
