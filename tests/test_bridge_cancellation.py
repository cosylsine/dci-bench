"""A timed-out query must not prevent later queries from reaching the model."""

from contextlib import AsyncExitStack
import unittest

import anyio

from dci_bench.tasks.mteb_llm_retrieval import BridgePortPool


class BridgeCancellationTest(unittest.TestCase):
    def test_all_bridge_slots_remain_available_after_sample_timeouts(self):
        async def exercise():
            pool = BridgePortPool(base_port=29331, max_concurrency=4)
            for _ in range(4):
                with anyio.CancelScope() as sample:
                    async with pool.lease():
                        sample.cancel()
                        await anyio.lowlevel.checkpoint()

            # The next four samples must start together, including the slots
            # previously held by canceled samples.
            with anyio.fail_after(1):
                async with AsyncExitStack() as leases:
                    ports = [await leases.enter_async_context(pool.lease()) for _ in range(4)]
                    self.assertEqual(set(ports), set(pool.ports))

        anyio.run(exercise)

    def test_canceling_a_waiting_sample_does_not_consume_the_released_slot(self):
        async def exercise():
            pool = BridgePortPool(base_port=29331, max_concurrency=1)
            waiting = anyio.Event()
            stopped = anyio.Event()

            async def waiter(*, task_status=anyio.TASK_STATUS_IGNORED):
                with anyio.CancelScope() as sample:
                    task_status.started(sample)
                    waiting.set()
                    async with pool.lease():
                        self.fail("the first sample still owns the only slot")
                stopped.set()

            async with pool.lease() as first_port:
                async with anyio.create_task_group() as samples:
                    sample = await samples.start(waiter)
                    await waiting.wait()
                    sample.cancel()
                    await stopped.wait()

            with anyio.fail_after(1):
                async with pool.lease() as next_port:
                    self.assertEqual(next_port, first_port)

        anyio.run(exercise)
