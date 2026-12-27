"""Decision rule of the memory-aware phase queue."""

import pytest

from testbed import memory_queue as mq

VM = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     65536.
Pages active:                                 284663.
Pages inactive:                               131072.
Pages speculative:                             32768.
Pages purgeable:                               32768.
"""
BIG = {"name": "big", "worker": "qwen3.5:9b-q4_K_M", "router_models": {"x": "gemma4:12b-it-q4_K_M"}}
SMALL = {"name": "small", "worker": "qwen3.5:2b-q4_K_M"}


def test_parsers():
    assert mq.parse_available_gb(VM) == pytest.approx(4.0)
    assert mq.parse_swap_mb("total = 10240.00M  used = 8904.69M  free = 1335.31M  (encrypted)") == 8904.69


def test_first_fitting_phase_is_chosen_and_order_is_kept():
    assert mq.pick([BIG, SMALL], 20, 0) is BIG
    assert mq.pick([BIG, SMALL], 10, 0) is SMALL
    assert mq.pick([BIG, SMALL], 2, 0) is None
    assert mq.pick([BIG, SMALL], 20, 500) is None  # swap is growing
    assert mq.need_gb(BIG) > 15 > mq.need_gb(SMALL)
