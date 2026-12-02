"""Bounded ROS callback batches before cross-channel recorder health checks."""
import time


def receive_batch(spin_once, progress, stopped, *, clock=time.monotonic,
                  max_callbacks=256, drain_budget_s=.05, wait_timeout_s=.05):
    """Give ready subscriptions a turn after a scheduling pause, without dropping data.

    A check after just one callback compares its fresh receipt with other ready
    subscriptions' pre-pause receipts. Drain ready work first. Both the callback
    count and elapsed drain time are bounded so a busy topic cannot starve stop
    requests or health checks. The sensor freshness thresholds remain separate.
    """
    started = clock()
    before = progress()
    drained = False
    if not stopped():
        spin_once(wait_timeout_s)
        deadline = clock()+drain_budget_s
        while not stopped() and progress()-before < max_callbacks and clock() < deadline:
            previous = progress()
            spin_once(0.)
            if progress() == previous:
                drained = True
                break
    return dict(callbacks=progress()-before, drained=drained,
                elapsed_ms=(clock()-started)*1000)
