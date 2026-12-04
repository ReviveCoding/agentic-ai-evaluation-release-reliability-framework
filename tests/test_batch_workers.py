import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from agentic_eval_framework.engine.execution_engine import AgenticExecutionEngine


def test_bounded_workers_preserve_input_order():
    count = 1200

    async def scenario(item, **options):
        await asyncio.sleep(0)
        return {"index": item["index"], "route": options["policy_route"]}

    async def run():
        items = [{"index": i} for i in range(count)]
        routes = [str(i) for i in range(count)]
        with patch.object(asyncio, "create_task", wraps=asyncio.create_task) as create:
            result = await AgenticExecutionEngine.run_batch(
                SimpleNamespace(run_scenario=scenario), items, 3, ["tool"] * count, policy_routes=routes,
            )
        assert create.call_count == 3
        assert result == [{"index": i, "route": str(i)} for i in range(count)]

    asyncio.run(run())


def test_worker_failures_and_parent_cancellation_drain_siblings():
    async def run(fail):
        active = 0
        started = asyncio.Event()
        async def scenario(item, **options):
            nonlocal active
            active += 1
            if active == 2:
                started.set()
            try:
                await started.wait()
                if item["index"] == 0 and fail:
                    raise ValueError("test failure")
                await asyncio.Future()
            finally:
                active -= 1
        engine = SimpleNamespace(run_scenario=scenario)
        batch = asyncio.create_task(AgenticExecutionEngine.run_batch(
            engine, [{"index": i} for i in range(3)], 2, ["tool"] * 3
        ))
        await started.wait()
        if not fail:
            batch.cancel()
        with pytest.raises(ValueError if fail else asyncio.CancelledError):
            await batch
        assert active == 0

    asyncio.run(run(True))
    asyncio.run(run(False))
