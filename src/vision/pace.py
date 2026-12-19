"""The fixed pace of a conveyor. The live view and the dashboard share this."""

import time
from collections.abc import Callable, Iterator


def arrivals(
    count: int,
    rate: float,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[tuple[int, int]]:
    """Yield the number of each part when it is due, and how many were missed since the last one.

    Part i arrives i / rate seconds after the start, whether the model is ready or not. Parts that
    came and went while the model was busy can no longer be inspected. Tests replace the clock.
    """
    started = clock()
    following = 0
    while True:
        passed = int((clock() - started) * rate)
        current = max(following, passed)
        if current >= count:
            return
        wait = started + current / rate - clock()
        if wait > 0:
            sleep(wait)
        yield current, current - following
        following = current + 1
